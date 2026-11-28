#!/usr/bin/env python3
# ria_to_jsonl.py — ria.json.gz (1M новостей, HTML) -> jsonl {"text"} для ingest.
import gzip, json, re

SRC = "/Users/roman/проекты/t3/data/ingest_errors/ria.json.gz"
OUT = "/Users/roman/проекты/t3/data/ingest_errors/ria_events.jsonl"
TAG = re.compile(r"<[^>]+>")

n = 0
with gzip.open(SRC, "rt", encoding="utf-8", errors="replace") as f, \
     open(OUT, "w", encoding="utf-8") as o:
    for line in f:
        try:
            d = json.loads(line)
        except Exception:
            continue
        title = (d.get("title") or "").strip()
        text = TAG.sub(" ", d.get("text") or "")
        text = re.sub(r"\s+", " ", text).strip()
        body = (title + ". " + text).strip()
        if len(body) < 200:
            continue
        o.write(json.dumps({"text": body, "date": "", "src": "ria", "period": "2010-2014"},
                           ensure_ascii=False) + "\n")
        n += 1
        if n % 100000 == 0:
            print(f"{n}...", flush=True)
print(f"готово: {n} новостей -> {OUT}")
