#!/usr/bin/env python3
"""Т-3, реестр 26а (гигиена): проверка, сливает ли MLX AdamW шаг в один проход.
Арифметика шага AdamW: чтение w,g,m,v + запись w,m,v = 6 проходов * 2 байта *
число параметров. Замер фактического времени шага на синтетическом дереве
размера cfg -> эффективная ГБ/с. Если факт >> теории (с запасом на кэш) —
шаг рыхлый, ядро по профилю оправдано. Только диагностика, ничего не меняет."""
import json, sys, time
import mlx.core as mx
import mlx.optimizers as optim
import mlx.utils as mxu

def probe(n_params, iters=20):
    tree = {"w": mx.random.normal((n_params // 2, 2)).astype(mx.float16)}
    g = {"w": mx.random.normal((n_params // 2, 2)).astype(mx.float16)}
    opt = optim.AdamW(learning_rate=1e-4)
    opt.state = {"w": {"m": mx.zeros_like(tree["w"]), "v": mx.zeros_like(tree["w"]),
                        "t": mx.array(1)}}
    mx.eval(tree, g, opt.state)
    theory_bytes = n_params * 2 * 6          # w,g,m,v чтение + w,m,v запись (FP16)
    t0 = time.time()
    for _ in range(iters):
        opt.update({"w": tree["w"]}, {"w": g["w"]})
        mx.eval(opt.state)
    dt = (time.time() - t0) / iters
    eff = theory_bytes / dt / 1e9
    print(f"параметров {n_params/1e9:.2f}B: шаг {dt*1e3:.1f} мс, "
          f"эффективно {eff:.0f} ГБ/с (теория {theory_bytes/1e9:.1f} ГБ/шаг)")
    return eff

if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 3_000_000_000
    r = probe(n)
    verdict = ("OK: трафик близок к теории — фьюжн приемлем"
               if r > 150 else
               "РЫХЛО: эффективная полоса низкая — свое ядро по профилю (26а)")
    print("VERDICT:", verdict)
    json.dump({"n_params": n, "eff_gbs": r, "verdict": verdict},
              open("manifest/adamw_fusion_check.json", "w"), indent=1)
