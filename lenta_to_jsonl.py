#!/usr/bin/env python3
# lenta_to_jsonl.py — Lenta.Ru CSV.gz -> jsonl {"text"} для ingest-приёмной.
# Дата берётся из URL (/news/2013/01/15/...), заголовок сливается с текстом.
import csv, gzip, json, re, sys

SRC = "/Users/roman/проекты/t3/data/ingest_errors/lenta-ru-news.csv.gz"
OUT = "/Users/roman/проекты/t3/data/ingest_inbox/lenta_events.jsonl"
DATE = re.compile(r"/news/(\d{4})/(\d{2})/(\d{2})/")

n = 0
with gzip.open(SRC, "rt", encoding="utf-8", errors="replace") as f, \
     open(OUT, "w", encoding="utf-8") as o:
    rdr = csv.reader(f, escapechar="\\")
    head = next(rdr, None)
    for row in rdr:
        if len(row) < 4:
            continue
        url, title, text = row[0], row[1], row[2]
        m = DATE.search(url)
        date = f"{m.group(1)}-{m.group(2)}-{m.group(3)}" if m else ""
        body = (title.strip() + ". " + text.strip()).strip()
        if len(body) < 200:
            continue
        o.write(json.dumps({"text": body, "date": date, "src": "lenta",
                            "url": url}, ensure_ascii=False) + "\n")
        n += 1
        if n % 100000 == 0:
            print(f"{n}...", flush=True)
print(f"готово: {n} статей -> {OUT}")
