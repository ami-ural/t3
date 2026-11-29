#!/usr/bin/env python3
# export_capsule_lora.py — капсула домена (deltas/*.npz) -> GGUF-LoRA для тритон-сервера.
# Капсула = A[16,K] B[N,16] на gate/up/down слоёв 15-28; LoRA-форма: lora_a [16,in], lora_b [out,16].
# Имена тензоров: blk.N.ffn_gate.weight -> lora-версия: оригинал.ffn_gate.weight.lora_a / .lora_b
# llama.cpp матчит по имени base-тензора (llama_adapter_lora_weight::get_weight).
import json, os, sys
import numpy as np
import mlx.core as mx
from gguf import GGUFWriter, GGMLQuantizationType

BASE = os.path.dirname(os.path.abspath(__file__))

def main(delta_path, out_path):
    arrays = dict(mx.load(delta_path).items())
    meta = json.load(open(delta_path + ".meta.json"))
    rank = meta["rank"]
    layers = meta.get("layers") or list(range(15, 29))
    D, FF = 2560, 7168

    def unpack(alpha_key, pk_key, shape_key):
        alpha = np.asarray(arrays[alpha_key], dtype=np.float32)
        pk = np.asarray(arrays[pk_key], dtype=np.uint8)
        shape = [int(v) for v in np.asarray(arrays[shape_key])]
        q = np.empty((pk.size, 4), dtype=np.int8)
        for i in range(4):
            q[:, i] = (pk >> (2 * i)) & 3
        q = q.reshape(-1)[: int(np.prod(shape))].reshape(shape).astype(np.float32) - 1
        return q * alpha  # fp32 [shape]

    w = GGUFWriter(out_path, arch="triton-lora")
    w.add_name(os.path.basename(out_path))
    w.add_description(f"Т-3 доменная капсула rank={rank}, слои {layers[0]}-{layers[-1]}")
    w.add_uint32("capsule.rank", rank)
    w.add_array("capsule.layers", layers)

    for z in layers:
        for mat, d_in, d_out in (("gate", D, FF), ("up", D, FF), ("down", FF, D)):
            # ключи в npz дельты: "{z}.{mat}.{i}.A" / ".B" (i — индекс, обычно 0)
            i = 0
            p = f"{z}.{mat}.{i}"
            A = unpack(f"{p}.A.alpha", f"{p}.A.pk", f"{p}.A.shape")  # [d_in, 16]
            B = unpack(f"{p}.B.alpha", f"{p}.B.pk", f"{p}.B.shape")  # [16, d_out]
            # LoRA конвенция llama.cpp: lora_a [in, rank] (как у нас), lora_b [rank, out]... но
            # build_lora_mm делает: mul_mat(lw->b, mul_mat(lw->a, x)) — a: [rank,in]? смотрим:
            # ggml_mul_mat(a, b): a [n,k] x b [k,m] -> [n,m]. x: [in,1]. mul_mat(lw->a, x) -> [rank,1]
            #   => lw->a: [rank, in]. mul_mat(lw->b, that) -> [out,1] => lw->b: [out, rank].
            # Наша A: [in, rank] (x @ A -> [rank]); наша B: [rank, out] (z @ B -> [out]).
            # Значит lora_a = A.T [rank,in], lora_b = B.T [out,rank].
            lora_a = np.ascontiguousarray(A.T).astype(np.float16)
            lora_b = np.ascontiguousarray(B.T).astype(np.float16)
            w.add_tensor(f"blk.{z}.ffn_{mat}.weight.lora_a", lora_a, raw_shape=lora_a.shape, raw_dtype=GGMLQuantizationType.F16)
            w.add_tensor(f"blk.{z}.ffn_{mat}.weight.lora_b", lora_b, raw_shape=lora_b.shape, raw_dtype=GGMLQuantizationType.F16)

    w.open_output_file()
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"капсула-LoRA: {out_path} ({os.path.getsize(out_path)/1e6:.1f} МБ)")

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
