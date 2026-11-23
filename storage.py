#!/usr/bin/env python3
"""Хранилище Т-250 (замысел гл.8): корпус -> чанки {ids + raw + provenance}.
ids: uint32-плоский файл (та же токенизация, что у обучения, bpe_117k).
meta: jsonl {cid, prov{src,doc,span}, raw} + манифест. Дедуп нормализованным хэшем.
Запуск: python storage.py --in data/corpus_add/lang_ru_clean.jsonl --out data/store/ru_fineweb [--limit N]"""
import argparse, hashlib, json, os, re, time
import numpy as np
from tokenizers import Tokenizer

p = argparse.ArgumentParser()
p.add_argument("--in", dest="inp", required=True)
p.add_argument("--out", required=True)
p.add_argument("--words", type=int, default=180)
p.add_argument("--overlap", type=int, default=30)
p.add_argument("--limit", type=int, default=0)
p.add_argument("--tok", default="/Users/roman/проекты/t3/tokenizers/bpe_117k/tokenizer.json")
a = p.parse_args()
os.makedirs(a.out, exist_ok=True)

tok = Tokenizer.from_file(a.tok)
WORDS, OV = a.words, a.overlap
def norm(s): return re.sub(r"\W+", " ", s.lower())[:256]
ids_f = open(f"{a.out}/chunks.ids", "wb")
meta_f = open(f"{a.out}/chunks.meta.jsonl", "w", buffering=1)
seen, n_chunk, n_tok, n_doc = set(), 0, 0, 0
t0 = time.time()

def flush(chunk_words, src, doc, span0):
    global n_chunk, n_tok
    raw = " ".join(chunk_words)
    h = hashlib.md5(norm(raw).encode()).hexdigest()
    if h in seen: return
    enc = tok.encode(raw, add_special_tokens=False).ids
    arr = np.asarray(enc, dtype=np.uint32)
    off = ids_f.tell()
    ids_f.write(arr.tobytes())
    cid = f"{os.path.basename(a.out)}-{n_chunk:07d}"
    meta_f.write(json.dumps({"cid": cid, "off": off, "n": len(arr),
                             "prov": {"src": src, "doc": doc, "w0": span0, "w1": span0 + len(chunk_words)},
                             "raw": raw}, ensure_ascii=False) + "\n")
    seen.add(h); n_chunk += 1; n_tok += len(arr)

src = os.path.basename(a.inp)
with open(a.inp) as f:
    for di, line in enumerate(f):
        if a.limit and di >= a.limit: break
        try: text = json.loads(line)["text"]
        except Exception: continue
        words = text.split()
        if len(words) < 50: continue
        n_doc += 1
        i = 0
        while i < len(words):
            flush(words[i:i + WORDS], src, di, i)
            i += WORDS - OV
        if di % 20000 == 0:
            print(f"  док {di}, чанков {n_chunk}, ток {n_tok/1e6:.0f}M, {time.time()-t0:.0f}с", flush=True)
ids_f.close(); meta_f.close()
man = {"store": os.path.basename(a.out), "src": src, "docs": n_doc, "chunks": n_chunk,
       "tokens": n_tok, "words_per_chunk": WORDS, "overlap": OV, "sec": round(time.time() - t0, 1),
       "sha_meta": hashlib.sha256(open(f"{a.out}/chunks.meta.jsonl", "rb").read()).hexdigest()[:16]}
json.dump(man, open(f"{a.out}/manifest.json", "w"), ensure_ascii=False, indent=1)
print("STORAGE-DONE", json.dumps(man), flush=True)
