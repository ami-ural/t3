#!/usr/bin/env python3
"""Т-3: замер «память против числа экспертов» (спека, требование v2.1/17.11).
Арифметика статики: latent FP16 + AdamW (m,v FP16) + градиенты FP16 + эмбеддинг.
Режимы: --static (таблица по сетке экспертов) | --runtime (мини-прогон замера
пиковой под реальный лимит 85-90 ГБ). Запуск — при активации; сейчас — заготовка."""
import argparse, math

def gb(b): return b / 1e9

def static(active_b, dim, layers, vocab, experts, shared_frac=0.5):
    total_b = active_b / (shared_frac + (1 - shared_frac))  # dense-эквивалент
    total_b = active_b * (1.0 + (experts - 1) * (1 - shared_frac))
    emb = vocab * dim
    lat = (total_b - emb / 1e9 * 0) * 1e9
    w = lat * 2                 # FP16
    opt = lat * 4               # m+v FP16
    grd = lat * 2
    e = emb * 2
    return gb(w + opt + grd + e)

p = argparse.ArgumentParser()
p.add_argument("--static", action="store_true")
p.add_argument("--active-b", type=float, default=3.0)
p.add_argument("--dim", type=int, default=2048)
p.add_argument("--layers", type=int, default=28)
p.add_argument("--vocab", type=int, default=120000)
a = p.parse_args()
if a.static:
    print("эксперты | суммарные | статика ГБ (оценка) | вердикт при потолке 88 ГБ")
    for e in (2, 4, 6, 8, 12, 16):
        tot = a.active_b * (1 + (e - 1) * 0.5)
        mem = static(a.active_b, a.dim, a.layers, a.vocab, e)
        print(f"{e:>8} | {tot:>8.1f}B | {mem:>18.1f} | {'влезает' if mem < 88 else 'НЕТ'}")
