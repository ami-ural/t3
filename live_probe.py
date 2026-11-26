#!/usr/bin/env python3
"""LIVE-ПРОБА каркаса (26.11): дев-мозг coder:32b, память ru_fineweb, песочница,
план-граф, дыры, дайджест. Цель: проверить ВЗАИМОДЕЙСТВИЕ всех звеньев."""
import time, json
import agent_core as A
from fetch_rt import FetchRT

fetch = FetchRT(f"{A.T3}/data/store/ru_fineweb")
model = A.OllamaModel()
loop = A.Loop(model, A.ContextManager(fetch), sandbox_root=f"{A.AGENT}/sandbox_live")

GOAL = ("Найди в памяти сведения о Сталинградской битве (даты, ключевые факты), "
        "кратко резюмируй и запиши итог в файл stalingrad.txt")
USER = "Расскажи о Сталинградской битве и сохрани вывод в файл."

t0 = time.time()
st = loop.run(GOAL, user_msg=USER, max_steps=10)
print(f"\n=== СЕССИЯ {st.sid}: статус {st.d['status']}, шагов {len(st.d['steps'])}, "
      f"{time.time()-t0:.0f}с")
for s in st.d["steps"]:
    act = s.get("action", {})
    print(f"  шаг{s['i']} [{s['status']}]: say={str(act.get('say'))[:60]!r} "
          f"fetch={str(act.get('fetch'))[:40]!r} shell={bool(act.get('shell'))} "
          f"done={act.get('done')}")
    if s.get("err"): print(f"      ОШИБКА: {s['err'][:80]}")
print("\n=== ДАЙДЖЕСТ:", A.Digest().run())
print("=== ДЫРЫ (хвост):")
import os
if os.path.exists(A.HOLES):
    lines = open(A.HOLES).readlines()[-4:]
    for l in lines: print("  ", l.strip()[:130])
