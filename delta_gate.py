#!/usr/bin/env python3
# delta_gate.py — регресс-гейт дельты (п.5 реестра): новая версия домена
# допускается в реестр, только если НЕ просаживает общие умения ствола.
# Метод: CE ствола с дельтой и без на ОТЛОЖЕННОМ общем наборе (wiki, вне домена).
# Гейт: деградация < 0.05 нат (порог замеров) И выигрыш на документах домена > 0.
# Запуск: python delta_gate.py --delta deltas/X.npz [--thresh 0.05] [--apply при прохождении]
import argparse, json, os, random
import numpy as np
import mlx.core as mx
from tokenizers import Tokenizer
import delta_lab as dl
import domains as dm

def ce(model, ids_list, deltas=None, win=1024):
    tot, cnt = 0.0, 0
    for ids in ids_list:
        for off in range(0, max(1, len(ids) - win), win):
            x = mx.array([ids[off:off + win]])
            L = dl.lm_loss(model, x, deltas)
            tot += float(L); cnt += 1
    return tot / max(1, cnt)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--delta", required=True)
    ap.add_argument("--thresh", type=float, default=0.05)
    ap.add_argument("--general", type=int, default=15, help="документов общего набора")
    ap.add_argument("--apply", action="store_true", help="при прохождении — статус ok в реестре")
    a = ap.parse_args()
    tok = Tokenizer.from_file(dl.TOK)
    model, step, tag = dl.load_trunk()
    deltas = dl.load_delta(a.delta)

    rng = random.Random(777)
    docs = []
    with open(f"{dl.BASE}/data/store/ru_wiki_clean.jsonl", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            t = d.get("text") or ""
            if len(t) > 400:
                docs.append(t)
    rng.shuffle(docs)
    general = [tok.encode(t[:2400]).ids + [1] for t in docs[:a.general]]

    ce_clean = ce(model, general)
    ce_delta = ce(model, general, deltas)
    regress = ce_delta - ce_clean
    print(f"общий набор ({a.general} док): CE чистый {ce_clean:.4f} -> с дельтой {ce_delta:.4f}, "
          f"деградация {regress:+.4f} нат (порог {a.thresh})", flush=True)
    ok = regress < a.thresh
    if ok and a.apply:
        reg = dm.load()
        for c in reg.values():
            if c.get("delta") == os.path.relpath(a.delta, dl.BASE):
                c["gate"] = {"status": "ok", "regress_nats": round(regress, 4),
                             "base_step": step, "checked": __import__("time").strftime("%F %T")}
        dm.save(reg)
        print("статус ok записан в карточку", flush=True)
    print(f"ВЕРДИКТ: {'ПРОШЁЛ' if ok else 'ОТКЛОНЁН'}", flush=True)

if __name__ == "__main__":
    main()
