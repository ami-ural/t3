#!/usr/bin/env python3
"""GrandMaster + NuminaMath -> псевдо-доки в data/corpus/ (zzz6_gm.txt, zzz7_numina.txt).
Формат диалога: '== Пользователь ==\n...\n== Ассистент ==\n...'; мат: '== Задача ==\n...\n== Решение ==\n...'."""
import pyarrow.parquet as pq, glob, re, hashlib, os

T3 = "/Users/roman/проекты/t3"
MIN_CHARS = 200
BOILER = re.compile(r"(cookie|javascript|user agreement)", re.I)
def norm(s): return re.sub(r"\W+", " ", s.lower())[:256]
def ok(t):
    n = len(t)
    if n < MIN_CHARS: return False
    if sum(c.isalpha() for c in t) / max(1, n) < 0.5: return False
    if BOILER.search(t[:1500]) and n < 30000: return False
    return True

# --- GrandMaster ---
seen = set(); kept = 0; chars = 0
with open(f"{T3}/data/corpus/zzz6_gm.txt", "w", encoding="utf-8") as out:
    for f in sorted(glob.glob(f"{T3}/data/hf/Vikhrmodels__GrandMaster-PRO-MAX/*.parquet")):
        t = pq.read_table(f, columns=["conversation", "prompt_lang", "answer_lang"])
        for row in t.to_pylist():
            conv = row.get("conversation") or []
            if row.get("answer_lang") not in (None, "ru"):   # RU-приоритет по спеке
                continue
            parts = []
            for m in conv:
                role = m.get("role", "?")
                txt = re.sub(r"\s+", " ", m.get("content", "")).strip()
                if txt:
                    parts.append(f"== {role} ==\n{txt}")
            doc = "\n\n".join(parts)
            if not ok(doc): continue
            h = hashlib.md5(norm(doc).encode()).hexdigest()
            if h in seen: continue
            seen.add(h)
            out.write(doc + "\n\n")
            kept += 1; chars += len(doc)
print(f"GrandMaster: {kept} диалогов, {chars/1e6:.0f} МБ символов, ~{chars/4.0/1e6:.0f}M ток", flush=True)

# --- NuminaMath ---
seen = set(); kept = 0; chars = 0
with open(f"{T3}/data/corpus/zzz7_numina.txt", "w", encoding="utf-8") as out:
    for f in sorted(glob.glob(f"{T3}/data/hf/AI-MO__NuminaMath-CoT/*.parquet")):
        t = pq.read_table(f, columns=["problem", "solution", "source"])
        for row in t.to_pylist():
            prob = (row.get("problem") or "").strip()
            sol = (row.get("solution") or "").strip()
            if not prob or not sol: continue
            doc = f"== Задача ==\n{prob}\n\n== Решение ==\n{sol}"
            if not ok(doc): continue
            if len(doc) > 120000: continue
            h = hashlib.md5(norm(doc).encode()).hexdigest()
            if h in seen: continue
            seen.add(h)
            out.write(doc + "\n\n")
            kept += 1; chars += len(doc)
print(f"NuminaMath: {kept} задач, {chars/1e6:.0f} МБ символов, ~{chars/4.0/1e6:.0f}M ток", flush=True)
