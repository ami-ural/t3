#!/usr/bin/env python3
"""Инжест корпуса: чистка + антимусорный фильтр ДО токенизации.
Вход: jsonl {"text": ...} или каталог .txt/.html->txt. Выход: clean jsonl -> затем pretokenize.py.
Фильтр: длина, доля букв, булерплейт, дедуп (хэш нормализованной строки)."""
import argparse, hashlib, json, os, re, sys
p = argparse.ArgumentParser()
p.add_argument("--in", dest="inp", required=True, help="jsonl или каталог с txt")
p.add_argument("--out", required=True)
p.add_argument("--min-chars", type=int, default=500)
p.add_argument("--max-chars", type=int, default=200000)
a = p.parse_args()
BOILER = re.compile(r"(cookie|javascript|подпишитесь|редакция|©|все права|user agreement)", re.I))
def norm(s): return re.sub(r"\W+", " ", s.lower())[:256]
def ok(t):
    n = len(t)
    if not (a.min_chars <= n <= a.max_chars): return False
    letters = sum(c.isalpha() for c in t)
    if letters / max(1, n) < 0.55: return False
    if BOILER.search(t[:2000]) and letters < 4000: return False
    if t.count("http") > 8: return False
    return True
def docs():
    if os.path.isdir(a.inp):
        for f in sorted(os.listdir(a.inp)):
            if f.endswith((".txt", ".html", ".htm")):
                t = open(os.path.join(a.inp, f), encoding="cp1251", errors="ignore").read()
                t = re.sub(r"<[^>]+>", " ", t)
                yield t
    else:
        for line in open(a.inp):
            try: yield json.loads(line)["text"]
            except Exception: pass
seen, kept, dropped = set(), 0, 0
out = open(a.out, "w")
for t in docs():
    h = hashlib.md5(norm(t).encode()).hexdigest()
    if h in seen: dropped += 1; continue
    if not ok(t): dropped += 1; continue
    seen.add(h); out.write(json.dumps({"text": t}, ensure_ascii=False) + "\n"); kept += 1
out.close()
print(json.dumps({"kept": kept, "dropped": dropped, "out": a.out}))
