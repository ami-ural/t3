#!/usr/bin/env python3
"""Дрейф весов между чекпоинтами + остатки квантования. Т-3 аналитика."""
import zipfile, numpy as np, re, sys, collections

CK1 = "/Users/roman/проекты/t3/checkpoints/t3_prod/resume_a.npz"  # 23:13
CK2 = "/Users/roman/проекты/t3/checkpoints/t3_prod/resume_b.npz"  # 23:35 (~5 шагов спустя)

z1, z2 = zipfile.ZipFile(CK1), zipfile.ZipFile(CK2)
w1n = {n for n in z1.namelist() if n.startswith("w|") and n.endswith("latent.npy")}
w2n = {n for n in z2.namelist() if n.startswith("w|") and n.endswith("latent.npy")}
common = sorted(w1n & w2n)
print(f"матриц в обоих чекпоинтах: {len(common)}", flush=True)

tot_drift_num = tot_drift_den = 0.0
resid_all = []
agg = collections.defaultdict(lambda: {"drift": [], "resid": [], "stuck": 0.0, "n": 0})
by_layer = {}
for i, n in enumerate(common):
    w1 = np.load(z1.open(n)).astype(np.float32)
    w2 = np.load(z2.open(n)).astype(np.float32)
    d = float(np.linalg.norm(w2 - w1) / (np.linalg.norm(w1) + 1e-12))
    al = np.abs(w2).mean(axis=0, keepdims=True) + 1e-12
    q = al * np.clip(np.round(w2 / al), -1, 1)
    r = float(np.mean(np.abs(w2 - q) / al))          # остаток квантования / α
    zr = w2 / al
    st = float(np.mean(np.abs(zr - np.round(np.clip(zr, -1, 1))) < 0.05))
    tot_drift_num += float(np.linalg.norm(w2 - w1)**2); tot_drift_den += float(np.linalg.norm(w1)**2)
    resid_all.append(r)
    m = re.search(r"blocks\.(\d+)\.(?:b\.)?(qkv|proj|gate|up|down)", n)
    blk, kind = int(m.group(1)), m.group(2)
    a = agg[kind]; a["drift"].append(d); a["resid"].append(r); a["stuck"] += st; a["n"] += 1
    by_layer[blk] = (by_layer.get(blk, [0, 0, 0]))
    by_layer[blk][0] += d; by_layer[blk][1] += r; by_layer[blk][2] += 1
    if (i + 1) % 40 == 0: print(f"  обработано {i+1}/{len(common)}", flush=True)

print("\n===== ДРЕЙФ ВЕСОВ (за ~5 шагов, относительный L2) =====")
print(f"ГЛОБАЛЬНО: {np.sqrt(tot_drift_num/tot_drift_den)*100:.3f}% за ~5 шагов")
for k in ("qkv","proj","gate","up","down"):
    a = agg[k]
    print(f"  {k:5s}: дрейф {np.mean(a['drift'])*100:.3f}% | остаток квант {np.mean(a['resid']):.4f}α | у решётки {a['stuck']/a['n']*100:.1f}%")

print("\n===== ОСТАТКИ ПО ГЛУБИНЕ =====")
for blk in sorted(by_layer):
    d, r, c = by_layer[blk]
    print(f"  слой {blk:2d}: дрейф {d/c*100:.3f}% | остаток {r/c:.4f}α")

print(f"\nостаток квантования (все матрицы): mean {np.mean(resid_all):.4f}α, max {np.max(resid_all):.4f}α")
print("пояснение: остаток 0 = вес лежит точно на {-1,0,+1}; 0.25 = средний случай; спад остатка = латенты ПРИЖИМАЮТСЯ к решётке")
