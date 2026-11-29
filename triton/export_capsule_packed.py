#!/usr/bin/env python3
# export_capsule_packed.py — капсула домена (deltas/*.npz) -> T3CAP02 (2-бит упаковка, ~2.2 МБ).
# Формат: "T3CAP02" + u32 rank + u32 nlayers + per (layer, mat):
#   A codes 2-бит [r, K/4] u8, A alpha [r] fp16, B codes 2-бит [r, N/4] u8, B alpha [N] fp16
# Коды: 0/1/2 -> -1/0/+1 (как pack-формат ствола). Слой z=15+e, mat 0/1/2 = gate/up/down.
import json, os, struct, sys
import numpy as np
import mlx.core as mx

BASE = os.path.dirname(os.path.abspath(__file__))

def unpack_tern(alpha, pk, shape):
    q = np.empty((pk.size, 4), dtype=np.int8)
    for i in range(4):
        q[:, i] = (pk >> (2 * i)) & 3
    q = q.reshape(-1)[: int(np.prod(shape))].reshape(shape).astype(np.float32) - 1
    return q * np.asarray(alpha, dtype=np.float32)

def pack2(codes):
    # codes [r, n] int8 {-1,0,1} -> 2 бита (code+1), 4/байт, [r, n/4]
    c = (codes.astype(np.uint8) + 1)
    r, n = c.shape
    c4 = c.reshape(r, n // 4, 4)
    return (c4[:, :, 0] | (c4[:, :, 1] << 2) | (c4[:, :, 2] << 4) | (c4[:, :, 3] << 6)).astype(np.uint8)

def main(delta_path, out_path):
    arrays = dict(mx.load(delta_path).items())
    meta = json.load(open(delta_path + ".meta.json"))
    rank = meta["rank"]
    layers = meta.get("layers") or list(range(15, 29))
    D, FF = 2560, 7168

    with open(out_path, "wb") as f:
        f.write(struct.pack("<8s2I", b"T3CAP02", rank, len(layers)))
        for z in layers:
            for mat, d_in, d_out in (("gate", D, FF), ("up", D, FF), ("down", FF, D)):
                p = f"{z}.{mat}.0"
                A = unpack_tern(np.asarray(arrays[f"{p}.A.alpha"], dtype=np.float32),
                                np.asarray(arrays[f"{p}.A.pk"], dtype=np.uint8),
                                [int(v) for v in np.asarray(arrays[f"{p}.A.shape"])])
                B = unpack_tern(np.asarray(arrays[f"{p}.B.alpha"], dtype=np.float32),
                                np.asarray(arrays[f"{p}.B.pk"], dtype=np.uint8),
                                [int(v) for v in np.asarray(arrays[f"{p}.B.shape"])])
                A_codes = np.sign(A).astype(np.int8)          # [d_in, r]
                B_codes = np.sign(B).astype(np.int8)          # [r, d_out]
                A_alpha = np.abs(A).max(axis=0).astype(np.float16)   # [r]
                B_alpha = np.abs(B).max(axis=0).astype(np.float16)  # per-output-channel [d_out]   # [d_out]
                f.write(np.ascontiguousarray(pack2(A_codes.T)).tobytes())  # [r, d_in/4]
                f.write(A_alpha.tobytes())
                f.write(np.ascontiguousarray(pack2(B_codes)).tobytes())    # [r, d_out/4]
                f.write(B_alpha.tobytes())
    mb = os.path.getsize(out_path) / 1e6
    print(f"T3CAP02: {out_path} ({mb:.2f} МБ, rank={rank}, слоёв {len(layers)})")
    assert 1.5 < mb < 4, f"размер вне ожиданий: {mb}"

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
