#!/usr/bin/env python3
# export_capsule.py — дельта домена -> capsule.bin для C-рантайма.
# Формат: "T3CAP01" + [rank, nlayers] + per (layer, mat): A codes int8 [r,K], A alpha fp16 [r],
#         B codes int8 [N,r], B alpha fp16 [N]  (тернарные распакованные, α per-output-channel)
import json, os, struct, sys
import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))

def unpack(pk, alpha, shape):
    """2-бит packed [K, N/4] (n-fastest: байт = выходы 4j..4j+3 входа k) -> codes [K,N] {-1,0,1}, alpha [N]"""
    K, N = shape
    b = np.asarray(pk, dtype=np.uint8)
    codes = np.empty((K, N), dtype=np.int8)
    for m in range(4):
        codes[:, m::4] = ((b >> (2 * m)) & 3).astype(np.int8) - 1
    return codes, np.asarray(alpha, dtype=np.float32).ravel().astype(np.float16)

def main(delta_path, out_path, layers=range(15, 29)):
    import mlx.core as mx   # лениво: в замороженном бинарнике (CPU-only) не нужен — .bin кэш уже в бандле
    arrays = dict(mx.load(delta_path).items())
    meta = json.load(open(delta_path + ".meta.json"))
    rank = meta["rank"]
    dims = {"gate": (2560, 7168), "up": (2560, 7168), "down": (7168, 2560)}
    with open(out_path, "wb") as f:
        f.write(struct.pack("<8s2I", b"T3CAP01", rank, len(list(layers))))
        for z in layers:
            for mat in ("gate", "up", "down"):
                A_keys = [k for k in arrays if k.startswith(f"{z}.{mat}.") and k.endswith(".A.alpha")]
                if not A_keys:
                    continue
                d_in, d_out = dims[mat]
                al_a = np.asarray(arrays[f"{z}.{mat}.0.A.alpha"], dtype=np.float32).ravel()
                pk_a = np.asarray(arrays[f"{z}.{mat}.0.A.pk"], dtype=np.uint8)
                sh_a = [int(v) for v in np.asarray(arrays[f"{z}.{mat}.0.A.shape"])]  # [d_in=K, r]
                A_codes, A_al = unpack(pk_a.reshape(sh_a[0], sh_a[1] // 4), al_a, (sh_a[0], sh_a[1]))   # [K, r]
                al_b = np.asarray(arrays[f"{z}.{mat}.0.B.alpha"], dtype=np.float32).ravel()
                pk_b = np.asarray(arrays[f"{z}.{mat}.0.B.pk"], dtype=np.uint8)
                sh_b = [int(v) for v in np.asarray(arrays[f"{z}.{mat}.0.B.shape"])]  # [r, N]
                B_codes, B_al = unpack(pk_b.reshape(sh_b[0], sh_b[1] // 4), al_b, (sh_b[0], sh_b[1]))   # [r, N]
                f.write(np.ascontiguousarray(A_codes.T).tobytes())       # [r, K] k-major
                f.write(A_al.astype(np.float16).tobytes())
                f.write(np.ascontiguousarray(B_codes).tobytes())         # [r, N]
                f.write(B_al.astype(np.float16).tobytes())
    print(f"капсула: {out_path} ({os.path.getsize(out_path)/1e6:.2f} МБ)")

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
