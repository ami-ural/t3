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

D, H, KV, HD, FF, L, V = 2560, 20, 4, 128, 7168, 38, 120000
assert D == H * HD

def unroll(b):
    if b < 8: return b
    if b < 8 + 69: return 8 + (b - 8) % 23
    return 31 + (b - 77)

def main():
    z = dict(mx.load(EXP).items())
    meta = json.load(open(EXP + ".meta.json"))
    print(f"экспорт step {meta['step']} -> {OUT}")

    def get(k):
        for c in (k, k.replace("blocks.", "blocks.", 1)):
            if "w|" + c in z:
                return np.asarray(z["w|" + c])
        raise KeyError(k)

    w = GGUFWriter(OUT, arch="llama")
    w.add_uint32("llama.context_length", 4096)
    w.add_uint32("llama.embedding_length", D)
    w.add_uint32("llama.block_count", 84)
    w.add_uint32("llama.feed_forward_length", FF)
    w.add_uint32("llama.head_count", H)
    w.add_uint32("llama.head_count_kv", KV)
    w.add_float32("llama.rope_freq_base", 10000.0)
    w.add_float32("llama.attention_layer_norm_rms_epsilon", 1e-5)
    w.add_uint32("llama.rope_dimension_count", HD)

    def add_f16(name, arr):
        w.add_tensor(name, np.ascontiguousarray(arr).astype(np.float16), GGMLQuantizationType.F16)

    def add_f32(name, arr):
        w.add_tensor(name, np.ascontiguousarray(arr).astype(np.float32), GGMLQuantizationType.F32)

    NL = 84
    for b in range(NL):
        src = unroll(b)
        pre = f"blocks.{src}"
        qkv = get(f"{pre}.qkv.latent")            # [3584, 2560] [out,in]
        add_f16(f"blk.{b}.attn_q.weight", qkv[0:2560])
        add_f16(f"blk.{b}.attn_k.weight", qkv[2560:3072])
        add_f16(f"blk.{b}.attn_v.weight", qkv[3072:3584])
        add_f16(f"blk.{b}.attn_output.weight", get(f"{pre}.proj.latent"))
        add_f16(f"blk.{b}.ffn_gate.weight", get(f"{pre}.gate.latent"))
        add_f16(f"blk.{b}.ffn_up.weight", get(f"{pre}.up.latent"))
        add_f16(f"blk.{b}.ffn_down.weight", get(f"{pre}.down.latent"))
        add_f32(f"blk.{b}.attn_norm.weight", get(f"{pre}.ln1.weight"))
        add_f32(f"blk.{b}.ffn_norm.weight", get(f"{pre}.ln2.weight"))
        if b % 20 == 0: print(f"  блок {b}/84", flush=True)

    emb = get("embed.weight")                      # [120000, 2560]
    add_f16("token_embd.weight", emb)
    add_f32("output_norm.weight", get("lnf.weight"))
    # output.weight не пишем — llama.cpp тайпит к token_embd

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
    types = [TokenType.USER if t.startswith("<|") else TokenType.NORMAL for t in id2tok]
    w.add_token_list(toks_b)
    w.add_token_types(types)
    w.add_unk_token_id(0)
    w.add_bos_token_id(1)
    w.add_eos_token_id(1)
    pairs = []
    for m in merges:
        a, _, c = m.partition(" ")
        if a in vocab and c in vocab:
            pairs.append(f"{vocab[a]} {vocab[c]}")
    w.add_token_merges(pairs)
    print(f"  токенов {len(toks_b)}, мержей {len(pairs)}")

    w.write()
    print(f"готово: {OUT} ({os.path.getsize(OUT)/1e9:.2f} ГБ)")

if __name__ == "__main__":
    main()
