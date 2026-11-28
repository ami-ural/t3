#!/usr/bin/env python3
# store_search.py — поиск по чанкам стора (BM25 из index_bm25) для дуэта капсула+fetch.
# Ленивая загрузка индекса в память; выдача raw-текста чанка с provenance.
import json, math, os
import numpy as np

WORD = None
_cache = {}

def _tok(s):
    global WORD
    if WORD is None:
        import re
        WORD = re.compile(r"[а-яА-Яa-zA-Z0-9ёЁ]+")
    return WORD.findall(s.lower())

def load(store):
    if store in _cache:
        return _cache[store]
    idx = f"{store}/index_bm25"
    z = np.load(f"{idx}/bm25.npz")
    terms = json.load(open(f"{idx}/terms.json"))
    meta = f"{store}/chunks.meta.jsonl"
    _cache[store] = (z["postings"], z["doc_off"], z["lens"], z["df"], terms, meta)
    return _cache[store]

def _meta_offsets(meta):
    """doc_id -> байтовое смещение строки в chunks.meta.jsonl; кэш в meta_off.npy."""
    cache = meta + ".off.npy"
    if os.path.exists(cache):
        return np.load(cache)
    offs = np.zeros(40_000_000, dtype=np.int64)
    n = 0
    with open(meta, "rb") as f:
        pos = 0
        for line in f:
            offs[n] = pos
            pos += len(line)
            n += 1
            if n >= len(offs):
                offs = np.concatenate([offs, np.zeros(len(offs), dtype=np.int64)])
    offs = offs[:n]
    np.save(cache, offs)
    return offs

def search(store, query, topk=1):
    postings, doc_off, lens, df, terms, meta = load(store)
    N = len(lens)
    qtoks = [t for t in _tok(query) if t in terms]
    if not qtoks:
        return []
    scores = np.zeros(N, dtype=np.float64)
    avg = lens.mean() if len(lens) else 1
    for w in qtoks:
        tid = terms[w]
        idf = math.log(1 + (N - df[tid] + 0.5) / (df[tid] + 0.5))
        pos = np.flatnonzero(postings == tid)
        docs = np.searchsorted(doc_off, pos, side="right") - 1
        for d in np.unique(docs):
            tf = int((docs == d).sum())
            scores[d] += idf * tf * 2.2 / (tf + 1.2 * (1 - 0.75 + 0.75 * lens[d] / avg))
    top = [int(t) for t in np.argsort(-scores)[:topk] if scores[t] > 0]
    if not top:
        return []
    offs = _meta_offsets(meta)
    out = []
    with open(meta, "rb") as f:
        for d in top:
            f.seek(int(offs[d]))
            r = json.loads(f.readline().decode("utf-8", errors="replace"))
            out.append({"cid": r.get("cid"), "raw": r.get("raw", "")[:1500],
                        "prov": r.get("prov", {}), "score": round(float(scores[d]), 3)})
    out.sort(key=lambda x: -x["score"])
    return out

if __name__ == "__main__":
    import sys, time
    store, q = sys.argv[1], sys.argv[2]
    t0 = time.time()
    for h in search(store, q, topk=2):
        print(f"[{h['score']}] {h['cid']}: {h['raw'][:220]}")
    print(f"({time.time()-t0:.2f}с)")
