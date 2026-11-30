#!/usr/bin/env python3
# export_capsule_unrolled.py — капсула (deltas/*.npz) -> T3CAP02 для РАЗВЁРНУТОЙ модели.
# Блок-мажорный анролл: npz-слой z лежит в блоках [8+3*(z-8), 8+3*(z-8)+2].
# Капсула z=15..28 -> блоки 29..70 (42 записи, по 3 копии слоя). GGUF к такому файлу
# обязан нести t3.capsule.z0=29, t3.capsule.z1=71 (env T3_CAPZ0/T3_CAPZ1 в export_gguf.py).
import json, os, struct, sys
import numpy as np
import mlx.core as mx

def unpack_tern(alpha, pk, shape):
    q = np.empty((pk.size, 4), dtype=np.int8)
    for i in range(4):
        q[:, i] = (pk >> (2 * i)) & 3
    q = q.reshape(-1)[: int(np.prod(shape))].reshape(shape).astype(np.float32) - 1
    return q * np.asarray(alpha, dtype=np.float32)

def pack2(codes):
    c = (codes.astype(np.uint8) + 1)
    r, n = c.shape
    c4 = c.reshape(r, n // 4, 4)
    return (c4[:, :, 0] | (c4[:, :, 1] << 2) | (c4[:, :, 2] << 4) | (c4[:, :, 3] << 6)).astype(np.uint8)

def main(delta_path, out_path, z0=8, z1=30, passes=3):
    arrays = dict(mx.load(delta_path).items())
    meta = json.load(open(delta_path + ".meta.json"))
    rank = meta["rank"]
    layers = meta.get("layers") or list(range(15, 29))
    D, FF = 2560, 7168

    # блоки развёртки, покрывающие все копии слоёв капсулы, по возрастанию номера блока
    blocks = []
    for z in layers:
        first = z0 + passes * (z - z0)
        blocks.extend(range(first, first + passes))
    blocks = sorted(blocks)
    blk2z = {b: z0 + (b - z0) // passes for b in blocks}

    with open(out_path, "wb") as f:
        f.write(struct.pack("<8s2I", b"T3CAP02", rank, len(blocks)))
        for b in blocks:
            z = blk2z[b]
            for mat, d_in, d_out in (("gate", D, FF), ("up", D, FF), ("down", FF, D)):
                p = f"{z}.{mat}.0"
                A = unpack_tern(np.asarray(arrays[f"{p}.A.alpha"], dtype=np.float32),
                                np.asarray(arrays[f"{p}.A.pk"], dtype=np.uint8),
                                [int(v) for v in np.asarray(arrays[f"{p}.A.shape"])])
                B = unpack_tern(np.asarray(arrays[f"{p}.B.alpha"], dtype=np.float32),
                                np.asarray(arrays[f"{p}.B.pk"], dtype=np.uint8),
                                [int(v) for v in np.asarray(arrays[f"{p}.B.shape"])])
                A_codes = np.sign(A).astype(np.int8)
                B_codes = np.sign(B).astype(np.int8)
                A_alpha = np.abs(A).max(axis=0).astype(np.float16)
                B_alpha = np.abs(B).max(axis=0).astype(np.float16)
                f.write(np.ascontiguousarray(pack2(A_codes.T)).tobytes())
                f.write(A_alpha.tobytes())
                f.write(np.ascontiguousarray(pack2(B_codes)).tobytes())
                f.write(B_alpha.tobytes())
    mb = os.path.getsize(out_path) / 1e6
    print(f"T3CAP02-unrolled: {out_path} ({mb:.2f} МБ, rank={rank}, блоков {len(blocks)}, "
          f"блоки {blocks[0]}..{blocks[-1]})")
    assert 4 < mb < 10, f"размер вне ожиданий: {mb}"

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
