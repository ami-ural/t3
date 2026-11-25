#!/usr/bin/env python3
"""Гистограмма CE для вердикта Rho-1. Безопасен на частичном файле (режет до целых элементов)."""
import sys, numpy as np, json, time
path = sys.argv[1] if len(sys.argv) > 1 else "data/shards/scores2.f16"
size = __import__("os").path.getsize(path) // 2 * 2
v = np.fromfile(path, dtype=np.float16, count=size // 2)
v = v[np.isfinite(v)]
print(f"токенов отскорено: {len(v)/1e6:.1f} млн")
for p in (1, 5, 10, 25, 50, 75, 90, 99):
    print(f"  p{p:>2}: CE {np.percentile(v, p):.2f}")
emp = {t: round(float((v < t).mean()) * 100, 1) for t in (0.7, 1.0, 1.5, 2.0, 3.0)}
print("доли лёгких:", emp)
verdict = "ЖИВОЙ (маска даст выигрыш)" if emp[1.5] >= 30 else "МЁРТВ (фильтр не окупит себя)"
rec = {"t": time.strftime("%F %T"), "stage": "rho1-histogram",
       "note": f"N={len(v)/1e6:.0f}M | доли CE<1.0/1.5/2.0: {emp[1.0]}%/{emp[1.5]}%/{emp[2.0]}% | вердикт: {verdict}"}
open("manifest/x19_table.jsonl", "a").write(json.dumps(rec, ensure_ascii=False) + "\n")
print("ВЕРДИКТ:", verdict)
