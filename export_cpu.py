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

def export_packed():
    """TL2: тернарные коды -> 2 бита (code+1 in {0,1,2}), 4 веса/байт, [N, K/4] uint8. Файл: t3_cpu_tl2.bin"""
    import numpy as np, struct
    z = dict(mx.load(EXP).items())
    cfg = json.load(open(f"{BASE}/manifest/t3_v2.json"))
    DIM, H, KV, L, DFF, V = cfg["dim"], cfg["heads"], cfg["kv_heads"], cfg["layers"], cfg["d_ff"], cfg["vocab"]
    HD = DIM // H; MAXC = cfg["ctx"]
    OUTP = f"{BASE}/checkpoints/t3_v2/t3_cpu_tl2.bin"
    hdr = struct.pack("<8sI7I", b"T3CPUB02", 2, DIM, H, KV, L, DFF, V, MAXC)
    def get(k):
        cand = [k]
        if k.startswith("blocks."):
            parts = k.split(".")
            cand.append(".".join([parts[0], parts[1], "b"] + parts[2:]))
        for c in cand:
            if "w|" + c in z:
                return z["w|" + c]
        raise KeyError(k)
    def pack_mat(w_np):
        w = np.asarray(w_np, dtype=np.float32)          # [K,N] {-a,0,a}
        alpha = np.maximum(np.abs(w).max(axis=0, keepdims=True), 1e-8).astype(np.float16)
        codes = (np.sign(w).astype(np.int8) + 1).astype(np.uint8)  # {0,1,2}
        K, N = codes.shape
        c4 = codes.reshape(K // 4, 4, N)
        packed = (c4[0::1, 0] | (c4[:, 1] << 2) | (c4[:, 2] << 4) | (c4[:, 3] << 6)).astype(np.uint8)
        # packed: [K/4, N] -> транспонируем в [N, K/4] (строки по выходам)
        return np.ascontiguousarray(packed.T), alpha[0].copy()
    def raw(k, dt=np.float16):
        return np.asarray(get(k)).astype(dt)
    with open(OUTP, "wb") as f:
        f.write(hdr)
        for i in range(L):
            for mat, K in (("qkv", DIM), ("proj", DIM), ("gate", DIM), ("up", DIM), ("down", DFF)):
                pk, al = pack_mat(get(f"blocks.{i}.{mat}.latent"))
                f.write(pk.tobytes()); f.write(al.tobytes())
            f.write(raw(f"blocks.{i}.ln1.weight").tobytes())
            f.write(raw(f"blocks.{i}.ln2.weight").tobytes())
        f.write(raw("embed.weight").tobytes())
        half = HD // 2
        inv = (1.0 / 10000.0) ** (np.arange(half) / half)
        ang = np.arange(MAXC)[:, None] * inv[None, :]
        f.write(np.cos(ang).astype(np.float32).tobytes())
        f.write(np.sin(ang).astype(np.float32).tobytes())
        f.write(raw("lnf.weight").tobytes())
    print(f"TL2 готово: {OUTP} ({os.path.getsize(OUTP)/1e9:.2f} ГБ)")

if __name__ == "__main__":
    import sys
    if "--tl2" in sys.argv:
        export_packed()
    else:
        main()
