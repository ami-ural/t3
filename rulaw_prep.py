#!/usr/bin/env python3
"""rulaw_prep.py — НПА XML -> jsonl текстов для storage (фаза А2).
310 670 актов из data/rulaw/unpacked/corpus_xml_full/*.xml -> corpus_add/rulaws.jsonl.
Очистка: xml-entities, служебные переносы, короткий мусор. Одна строка = один акт (текст целиком,
storage сам нарежет чанки)."""
import glob, json, os, re, html, time

T3 = os.path.expanduser("~/проекты/t3")
SRC = f"{T3}/data/rulaw/unpacked/corpus_xml_full"
OUT = f"{T3}/data/corpus_add/rulaws.jsonl"
MIN_CHARS = 200

def clean(t):
    t = html.unescape(t)
    t = re.sub(r"<[^>]+>", " ", t)
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r"\n\s*\n+", "\n", t)
    return t.strip()

files = sorted(glob.glob(f"{SRC}/*.xml"))
t0 = time.time()
kept = 0
with open(OUT, "w", encoding="utf-8") as out:
    for i, f in enumerate(files):
        try:
            raw = open(f, encoding="utf-8", errors="ignore").read()
            m = re.search(r"<textIPS>(.*?)</textIPS>", raw, re.S) or re.search(r"<text[^>]*>(.*?)</text", raw, re.S)
            t = clean(m.group(1) if m else raw)
        except Exception:
            continue
        if len(t) < MIN_CHARS:
            continue
        kept += 1
        out.write(json.dumps({"text": t}, ensure_ascii=False) + "\n")
        if i % 20000 == 0 and i:
            el = time.time() - t0
            print(f"{i} файлов, kept {kept}, {el:.0f}с, ETA {(len(files)-i)/max(1,i)*el:.0f}с", flush=True)
print(f"ГОТОВО: {kept} актов из {len(files)} -> {OUT}, {time.time()-t0:.0f}с", flush=True)
