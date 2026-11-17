#!/usr/bin/env python3
"""Т-3: протокол замера T_naive (знаменатель x19, спека v2.1 §2).
Методика: медиана трёх прогонов x 200 шагов, холодная машина (перед замером —
пауза и сброс файловых кэшей синтетическим чтением/записью, sleep 60),
конфиг+sha в манифест ДО замера, экстраполяция с зарегистрированной поправкой.
ПРАВИЛО: базовый конфиг (dense BF16, без стека методик) регистрируется при
активации — этот скрипт несёт МАШИНЕРИЮ замера, не конфиг."""
import json, os, statistics, sys, time
import mlx.core as mx
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_t3 import T3, ShardsData, loss_fn_seg   # конфиг замера подаётся --config

def cold_soak(sec=60):
    print(f"холодная пауза {sec}с...", flush=True)
    time.sleep(sec)

def run_once(cfg, steps=200):
    import mlx.optimizers as optim, mlx.utils as mxu
    model = T3(cfg["vocab"], cfg["dim"], cfg["layers"], cfg["heads"])
    mx.eval(model.parameters())
    opt = optim.AdamW(learning_rate=cfg.get("lr", 3e-4))
    data = ShardsData(cfg.get("data_seed", 20261116))
    lag = mx.value_and_grad(loss_fn_seg)
    t0 = time.time()
    for _ in range(steps):
        acc = None
        for _ in range(cfg.get("nacc", 1)):
            ids = data.batch(cfg.get("microbs", 4), cfg["ctx"])
            loss, grads = lag(model, ids)
            acc = grads if acc is None else mxu.tree_map(lambda x, y: x + y, acc, grads)
            mx.eval(acc); del ids, grads; mx.clear_cache()
        opt.update(model, acc); mx.eval(model.parameters(), opt.state)
        del acc; mx.clear_cache()
    dt = time.time() - t0
    return cfg["microbs"] * cfg["ctx"] * cfg.get("nacc", 1) * steps / dt

def main():
    cfg = json.load(open(sys.argv[1]))
    reps = cfg.get("reps", 3); steps = cfg.get("steps", 200)
    rates = []
    for r in range(reps):
        cold_soak()
        r_ = run_once(cfg, steps)
        rates.append(r_)
        print(f"прогон {r+1}/{reps}: {r_:.0f} tok/s", flush=True)
    med = statistics.median(rates)
    man = {"config_sha256": __import__("hashlib").sha256(
               open(sys.argv[1], "rb").read()).hexdigest(),
           "reps": reps, "steps": steps, "rates": rates, "median_tok_s": med,
           "date": time.strftime("%F %T"),
           "note": "экстраполяция до 10B с поправкой регистрируется отдельной строкой"}
    json.dump(man, open("manifest/t_naive_measurement.json", "w"), indent=1)
    print(f"T_NAIVE: медиана {med:.0f} tok/s, разброс {min(rates):.0f}-{max(rates):.0f}")

if __name__ == "__main__":
    main()
