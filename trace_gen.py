#!/usr/bin/env python3
"""Генератор темплейт-трасс fetch (ТЗ §10): чанк -> факт -> вопрос -> трасса.
Структурный контроль: ответ строится ТОЛЬКО из чанка (генератор физически не видит
других фактов). Формат трассы (токены нашего словаря + служебные 3..7):
текст(вопрос) <|fetch|> запрос </fetch|> <|memory|> чанк_ids <|/memory|> текст(ответ)
Выход: traces.meta.jsonl {tid, q, a, cid} + traces.ids (плоские токены, сепаратор SEP между трассами)."""
import json, re, argparse, os, time
import numpy as np
from tokenizers import Tokenizer

p = argparse.ArgumentParser()
p.add_argument("--store", default="data/store/ru_fineweb")
p.add_argument("--out", default="data/traces")
p.add_argument("--limit", type=int, default=0)
p.add_argument("--tok", default="/Users/roman/проекты/t3/tokenizers/bpe_117k/tokenizer.json")
a = p.parse_args()
os.makedirs(a.out, exist_ok=True)

tok = Tokenizer.from_file(a.tok)
FETCH, FETCH_E, MEMORY, MEMORY_E = 3, 4, 5, 6

# шаблоны фактов: предложения с датами/числами/именами
RE_DATE = re.compile(r"\b(1[5-9]\d{2}|20[0-2]\d)\s*г(?:ода|оду)?\.?")
RE_NUM = re.compile(r"\b(\d[\d\.]{0,9})\s*(%|тыс\.|млн|млрд|лет|года|год|человек|км)?")
RE_NAME = re.compile(r"\b[А-ЯЁ][а-яё]{2,}(?:\s+[А-ЯЁ][а-яё]{2,})?\b")

JUNK = ("посмотрите", "прочтите", "прочитать", ">>", "©", "http", "подпиш", "ролик",
        "сколько стоит", "купить", "скидк", "заказать", "!")
def sentences(text):
    parts = re.split(r"(?<=[.!?])\s+", text)
    out = []
    for s in parts:
        s = s.strip()
        if not (60 < len(s) < 380): continue
        if any(j in s.lower() for j in JUNK): continue
        if "!" in s or "?" in s: continue
        if not s[0].isupper(): continue
        out.append(s)
    return out

def make_qa(s):
    """Клоз-трасса: маскируем факт (дату/число), вопрос = предложение с пропуском."""
    for rx, hint in ((RE_DATE, "дату (год)"), (RE_NUM, "число")):
        m = rx.search(s)
        if m and 0 < s.find(m.group(0)) < 160:
            masked = s[:m.start()] + "[ ... ]" + s[m.end():]
            q = f"Вопрос: Восстановите {hint}: {masked.rstrip('.')} ?\n"
            return q, m.group(0).strip()
    return None

meta_out = open(f"{a.out}/traces.meta.jsonl", "w", buffering=1)
ids_out = open(f"{a.out}/traces.ids", "wb")
ids_mm = np.memmap(f"{a.store}/chunks.ids", dtype=np.uint32, mode="r")

def chunk_ids(m):
    return ids_mm[m["off"]//4 : m["off"]//4 + m["n"]]

n_tr, n_skip = 0, 0
t0 = time.time()
with open(f"{a.store}/chunks.meta.jsonl") as f:
    for i, line in enumerate(f):
        if a.limit and i >= a.limit: break
        m = json.loads(line)
        for s in sentences(m["raw"]):
            qa = make_qa(s)
            if not qa:
                continue
            q, answer = qa
            q_ids = tok.encode(q, add_special_tokens=False).ids
            if not (8 <= len(q_ids) <= 96):
                n_skip += 1; continue
            t_ids = q_ids + [FETCH] + q_ids[-24:] + [FETCH_E, MEMORY] \
                    + chunk_ids(m).tolist() + [MEMORY_E] \
                    + tok.encode("Ответ: " + answer + "\n", add_special_tokens=False).ids \
                    + [7]
            meta_out.write(json.dumps({"tid": f"tr-{n_tr:07d}", "cid": m["cid"],
                                        "q": q.strip(), "a": answer[:200]}, ensure_ascii=False) + "\n")
            ids_out.write(np.asarray(t_ids, dtype=np.uint32).tobytes())
            n_tr += 1
            break  # одна трасса с чанка (пилот)
        if i % 200000 == 0: print(f"  чанк {i}, трасс {n_tr}, {time.time()-t0:.0f}с", flush=True)
ids_out.close(); meta_out.close()
json.dump({"traces": n_tr, "skipped": n_skip, "sec": round(time.time()-t0,1)},
          open(f"{a.out}/manifest.json", "w"))
print("TRACES-DONE", n_tr, "skipped", n_skip)
