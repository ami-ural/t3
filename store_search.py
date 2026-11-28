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
    top = np.argsort(-scores)[:topk]
    out = []
    with open(meta, encoding="utf-8") as f:
        need = {int(t) for t in top if scores[t] > 0}
        for i, line in enumerate(f):
            if i in need:
                r = json.loads(line)
                out.append({"cid": r.get("cid"), "raw": r.get("raw", "")[:1500],
                            "prov": r.get("prov", {}), "score": round(float(scores[i]), 3)})
            if len(out) == len(need):
                break
    out.sort(key=lambda x: -x["score"])
    return out

if __name__ == "__main__":
    import sys, time
    store, q = sys.argv[1], sys.argv[2]
    t0 = time.time()
    for h in search(store, q, topk=2):
        print(f"[{h['score']}] {h['cid']}: {h['raw'][:220]}")
    print(f"({time.time()-t0:.2f}с)")
