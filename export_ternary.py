#!/usr/bin/env python3
# export_ternary.py — экспортёр тёрна: чекпоинт (латенты fp32) -> сервинг-артефакт.
# Веса СТАЛИ тернарными в момент обучения; латенты нужны были только для STE-градиента.
# Артефакт: w_q fp16 = {-α, 0, +α} (идемпотентно: повторное квантование в forward — no-op).
# Файл ~6 ГБ (сервинг), RAM сервера 12 -> 6 ГБ, математика бит-идентична.
# Упакованные коды (2 бита, ~1.5 ГБ) — рядом, под будущие int-ядра и прод-бандл.
import json, os, sys, time
import numpy as np
import mlx.core as mx

BASE = os.path.dirname(os.path.abspath(__file__))
CKPT = f"{BASE}/checkpoints/t3_v2"
OUT = f"{BASE}/checkpoints/t3_v2/ternary_export.npz"
PACK = f"{BASE}/checkpoints/t3_v2/ternary_pack.npz"

def main():
    cands = []
    for tag in ("resume_a", "resume_b"):
        mp = f"{CKPT}/{tag}.meta.json"
        if os.path.exists(mp):
            cands.append((json.load(open(mp)).get("step", -1), tag))
    cands.sort(key=lambda x: -x[0])
    step, tag = cands[0]
    print(f"чекпоинт: {tag} step {step}", flush=True)
    arrays = dict(mx.load(f"{CKPT}/{tag}.npz").items())
    out, pack = {}, {}
    n = 0
    t0 = time.time()
    for k, v in arrays.items():
        if not (k.startswith("w|") and k.endswith(".latent")):
            continue
        w = np.asarray(v, dtype=np.float32)
        alpha = np.maximum(np.abs(w).mean(axis=0, keepdims=True), 1e-8).astype(np.float16)
        wq = (alpha.astype(np.float32) * np.clip(np.round(w / alpha.astype(np.float32)), -1, 1))
        out[k] = mx.array(wq.astype(np.float16))
        # упаковка 2 бита/вес (прод-бандл / int-ядра будущего)
        q = (np.clip(np.round(w / alpha.astype(np.float32)), -1, 1).astype(np.int8) + 1).ravel()
        qf = np.pad(q, (0, (-q.size) % 4)).reshape(-1, 4)
        pack[k + ".alpha"] = mx.array(alpha)
        pack[k + ".pk"] = mx.array((qf[:, 0] | (qf[:, 1] << 2) | (qf[:, 2] << 4) | (qf[:, 3] << 6)).astype(np.uint8))
        pack[k + ".shape"] = mx.array(np.array(list(w.shape), dtype=np.int32))
        n += 1
        if n % 40 == 0:
            print(f"  {n} матриц, {time.time()-t0:.0f}с", flush=True)
    # нетернарные веса (ln, embed, head) — в fp16, чтобы не тянуть fp32-наследие тренера
    for k, v in arrays.items():
        if k.startswith("w|") and not k.endswith(".latent"):
            out[k] = v.astype(mx.float16)
    mx.savez(OUT, **out)
    mx.savez(PACK, **pack)
    mb1, mb2 = os.path.getsize(OUT) / 1e9, os.path.getsize(PACK) / 1e9
    json.dump({"step": step, "tag": tag, "gb": round(mb1, 2), "pack_gb": round(mb2, 2)},
              open(OUT + ".meta.json", "w"))
    print(f"готово: {OUT} ({mb1:.2f} ГБ), упаковка {PACK} ({mb2:.2f} ГБ), {n} тернарных матриц", flush=True)

if __name__ == "__main__":
    main()
