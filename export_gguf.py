#!/usr/bin/env python3
# export_gguf.py — ствол Т-3 -> GGUF (arch=llama, llama.cpp 1.x) для ВСЕХ бэкендов (Metal/CUDA/ROCm/CPU).
# Луп ×3 разворачивается ФИЗИЧЕСКИ: 8 + 23*3 + 7 = 84 блока (те же веса, копии слоёв 8-30).
# Веса из ternary_export.npz (уже {-α,0,+α} fp16). Токенизатор bpe_117k -> GGUF vocab.
import json, os, sys
import numpy as np
import mlx.core as mx
from gguf import GGUFWriter, GGMLQuantizationType, TokenType

BASE = os.path.dirname(os.path.abspath(__file__))
EXP = f"{BASE}/checkpoints/t3_v2/ternary_export.npz"
TOKJ = f"{BASE}/tokenizers/bpe_117k/tokenizer.json"
OUT = sys.argv[1] if len(sys.argv) > 1 else f"{BASE}/checkpoints/t3_v2/t3.gguf"
PASSES = int(sys.argv[2]) if len(sys.argv) > 2 else 3   # 1 = однопроходный GGUF для диагностики паритета
# глубина для бисекта (env): T3_NL физических блоков, T3_Z0/T3_Z1 границы луп-зоны
NL_ENV = int(os.environ.get("T3_NL", "38"))

D, H, KV, HD, FF, L, V = 2560, 20, 4, 128, 7168, 38, 120000
assert D == H * HD

def unroll(b):
    # БЛОК-МАЖОРНО, как в train_t3.py (z0=8, з1=30, 22 слоя ×3 подряд)
    if b < 8: return b
    if b < 8 + 66: return 8 + (b - 8) // 3
    return 30 + (b - 74)

def main():
    z = dict(mx.load(EXP).items())
    meta = json.load(open(EXP + ".meta.json"))
    print(f"экспорт step {meta['step']} -> {OUT}")

    def get(k):
        cand = [k]
        if k.startswith("blocks."):
            parts = k.split(".")
            cand.append(".".join([parts[0], parts[1], "b"] + parts[2:]))
        for c in cand:
            if "w|" + c in z:
                return np.asarray(z["w|" + c])
        raise KeyError(k)

    w = GGUFWriter(OUT, arch=os.environ.get("T3_ARCH", "t3"))
    w.add_context_length(4096)
    w.add_embedding_length(D)
    w.add_block_count(NL_ENV)
    w.add_uint32("t3.loop.z0", 8); w.add_uint32("t3.loop.z1", 30); w.add_uint32("t3.loop.passes", PASSES)
    w.add_uint32("t3.capsule.z0",  int(os.environ.get("T3_CAPZ0", "15")))
    w.add_uint32("t3.capsule.z1",  int(os.environ.get("T3_CAPZ1", "29")))
    w.add_uint32("t3.capsule.rank", 16)
    w.add_feed_forward_length(FF)
    w.add_head_count(H)
    w.add_head_count_kv(KV)
    w.add_rope_freq_base(10000.0)
    w.add_layer_norm_rms_eps(1e-5)
    w.add_rope_dimension_count(HD)

    def add_f16(name, arr):
        a = np.ascontiguousarray(arr.T).astype(np.float16)   # npz (in,out) -> gguf (out,in)
        w.add_tensor(name, a, raw_shape=a.shape, raw_dtype=GGMLQuantizationType.F16)

    def add_f32(name, arr):
        a = np.ascontiguousarray(arr.T).astype(np.float32)
        w.add_tensor(name, a, raw_shape=a.shape, raw_dtype=GGMLQuantizationType.F32)

    NL = NL_ENV
    for b in range(NL):
        # анролл-маппинг ТОЛЬКО для физически развёрнутого файла (T3_NL>38);
        # компактный луп-файл (38 блоков) кладёт blk.b <- npz.b 1:1 — иначе веса съезжают
        pb = unroll(b) if NL > 38 else b
        pre = f"blocks.{b}"
        psrc = f"blocks.{pb}"
        qkv = get(f"{psrc}.qkv.latent")            # npz [in=2560, out=3584]
        add_f16(f"blk.{b}.attn_q.weight", qkv[:, 0:2560])      # срез по out -> [2560,2560]
        add_f16(f"blk.{b}.attn_k.weight", qkv[:, 2560:3072])
        add_f16(f"blk.{b}.attn_v.weight", qkv[:, 3072:3584])
        add_f16(f"blk.{b}.attn_output.weight", get(f"{psrc}.proj.latent"))
        add_f16(f"blk.{b}.ffn_gate.weight", get(f"{psrc}.gate.latent"))
        add_f16(f"blk.{b}.ffn_up.weight", get(f"{psrc}.up.latent"))
        add_f16(f"blk.{b}.ffn_down.weight", get(f"{psrc}.down.latent"))
        add_f32(f"blk.{b}.attn_norm.weight", get(f"{psrc}.ln1.weight"))
        add_f32(f"blk.{b}.ffn_norm.weight", get(f"{psrc}.ln2.weight"))
        if b % 10 == 0: print(f"  блок {b}/{NL}", flush=True)

    emb = get("embed.weight")                      # npz уже [vocab=120000, 2560] — без транспонирования
    a = np.ascontiguousarray(emb).astype(np.float16)
    w.add_tensor("token_embd.weight", a, raw_shape=a.shape, raw_dtype=GGMLQuantizationType.F16)
    add_f32("output_norm.weight", get("lnf.weight"))
    # ГОЛОВА НЕ TIED: при обучении head_w (свободная матрица) разошлась с embed на первом
    # же шаге оптимизатора (алиас в __init__ + load_weights по двум ключам = два объекта).
    # Экспорт обязан писать output.weight, иначе ggml считает tied-модель — другую модель.
    head = get("head_w")
    # ориентация как у token_embd: (vocab, dim); загрузчик сам развернёт в {dim, vocab}
    ah = np.ascontiguousarray(head).astype(np.float16)
    w.add_tensor("output.weight", ah, raw_shape=ah.shape, raw_dtype=GGMLQuantizationType.F16)

    # ---- токенизатор ----
    tj = json.load(open(TOKJ))
    vocab = tj["model"]["vocab"]                   # token -> id
    merges = tj["model"].get("merges", [])
    id2tok = [None] * len(vocab)
    for t, i in vocab.items():
        id2tok[i] = t
    assert all(t is not None for t in id2tok), "дырки в словаре"
    w.add_tokenizer_model("gpt2")
    w.add_tokenizer_pre("llama-bpe")
    toks_b = [t.encode("utf-8", errors="ignore") for t in id2tok]
    types = [TokenType.USER_DEFINED if t.startswith("<|") else TokenType.NORMAL for t in id2tok]
    w.add_token_list(toks_b)
    w.add_token_types(types)
    w.add_unk_token_id(0)
    w.add_bos_token_id(0)   # <|bos|>=0 по словарю bpe_117k (было 1 — конфликт с eos)
    w.add_add_bos_token(True)   # сервер/llama.cpp: подставлять BOS в начало (модель обучена с BOS в окне)
    w.add_eos_token_id(1)   # <|eos|>=1
    pairs = []
    for m in merges:
        if isinstance(m, str):
            a, _, c = m.partition(" ")
        else:
            a, c = m[0], m[1]
        if a in vocab and c in vocab:
            pairs.append(f"{a} {c}")   # llama.cpp ждёт merges строками токенов, не id
    w.add_token_merges(pairs)
    print(f"  токенов {len(toks_b)}, мержей {len(pairs)}")

    w.open_output_file()
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file(progress=True)
    w.close()
    print(f"готово: {OUT} ({os.path.getsize(OUT)/1e9:.2f} ГБ)")

if __name__ == "__main__":
    main()
