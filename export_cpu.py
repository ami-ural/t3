#!/usr/bin/env python3
# export_cpu.py — выгрузка ствола в бинарный C-формат (ternary codes int8 + alpha, ln/embed fp16, rope).
# Формат: заголовок + массивы. Декодер: t3_cpu_infer.c
import json, os, struct
import numpy as np
import mlx.core as mx

BASE = os.path.dirname(os.path.abspath(__file__))
EXP = f"{BASE}/checkpoints/t3_v2/ternary_export.npz"
OUT = f"{BASE}/checkpoints/t3_v2/t3_cpu.bin"

def main():
    z = dict(mx.load(EXP).items())
    meta = json.load(open(EXP + ".meta.json"))
    print(f"экспорт step {meta['step']}")
    # конфиг из манифеста
    cfg = json.load(open(f"{BASE}/manifest/t3_v2.json"))
    DIM, H, KV, L, DFF, V = cfg["dim"], cfg["heads"], cfg["kv_heads"], cfg["layers"], cfg["d_ff"], cfg["vocab"]
    HD = DIM // H
    MAXC = cfg["ctx"]
    hdr = struct.pack("<8sI7I", b"T3CPUB01", 1, DIM, H, KV, L, DFF, V, MAXC)
    with open(OUT, "wb") as f:
        f.write(hdr)
        stats = {"tern": 0}
        def get(k):
            cand = [k]
            if k.startswith("blocks."):
                parts = k.split(".")
                cand.append(".".join([parts[0], parts[1], "b"] + parts[2:]))
            for c in cand:
                if "w|" + c in z:
                    return z["w|" + c]
            raise KeyError(k)
        def tern(k):
            w = np.asarray(get(k), dtype=np.float32)   # w_q fp16 {-a,0,a}
            alpha = np.abs(w).max(axis=0, keepdims=True)     # per-output-channel
            alpha = np.maximum(alpha, 1e-8).astype(np.float16)
            codes = np.sign(w).astype(np.int8)
            return codes.T.copy(), alpha[0].copy()           # [N,K], [N]
        def raw(k, dt=np.float16):
            return np.asarray(get(k)).astype(dt)
        for i in range(L):
            pre = f"blocks.{i}"
            # CK-обёртка в ключах экспорта? экспорт сохранял плоские w|blocks.N.<mat>.latent
            for mat in ("qkv", "proj", "gate", "up", "down"):
                c, a = tern(f"{pre}.{mat}.latent")
                f.write(c.tobytes()); f.write(a.tobytes())
            f.write(raw(f"{pre}.ln1.weight").tobytes())
            f.write(raw(f"{pre}.ln2.weight").tobytes())
            stats["tern"] += 1
        # embed (tied head) fp16
        emb = np.asarray(z["w|embed.weight"], dtype=np.float16)
        f.write(emb.tobytes())
        # rope таблицы fp32 [MAXC, 64]
        half = HD // 2
        inv = (1.0 / 10000.0) ** (np.arange(half) / half)
        ang = np.arange(MAXC)[:, None] * inv[None, :]
        f.write(np.cos(ang).astype(np.float32).tobytes())
        f.write(np.sin(ang).astype(np.float32).tobytes())
        # lnf
        f.write(raw("lnf.weight").tobytes())
    mb = os.path.getsize(OUT) / 1e9
    print(f"готово: {OUT} ({mb:.2f} ГБ)")

if __name__ == "__main__":
    main()
