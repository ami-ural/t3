#!/usr/bin/env python3
"""Индекс Т-250 (пакет 2): BM25 поверх чанков хранилища. Векторный слот — интерфейс.
Сборка: python index.py --store data/store/ru_fineweb
Поиск:   python index.py --store ... --query "что такое тернарная сеть" [--topk 5]"""
import argparse, json, math, os, re, time
import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--store", required=True)
p.add_argument("--query", default=None)
p.add_argument("--topk", type=int, default=5)
a = p.parse_args()

IDX = f"{a.store}/index_bm25"
os.makedirs(IDX, exist_ok=True)
WORD = re.compile(r"[а-яА-Яa-zA-Z0-9ёЁ]+")

def tokenize(s): return WORD.findall(s.lower())

if a.query is None:  # сборка
    meta = open(f"{a.store}/chunks.meta.jsonl")
    terms, df = {}, np.zeros(0, dtype=np.int64)   # term -> id; df per id
    post_list, doc_off = [], np.zeros(1, dtype=np.int64)  # плоские постинги
    N = 0; t0 = time.time()
    with open(f"{a.store}/chunks.meta.jsonl") as f:
        for line in f:
            m = json.loads(line)
            toks = tokenize(m["raw"])
            ids = []
            for w in toks:
                tid = terms.get(w)
                if tid is None:
                    tid = len(terms); terms[w] = tid
                ids.append(tid)
            arr = np.asarray(ids, dtype=np.int32)
            post_list.append(arr)
            N += 1
            if N % 500000 == 0: print(f"  {N} чанков, слов {len(terms)}, {time.time()-t0:.0f}с", flush=True)
    lens = np.asarray([len(x) for x in post_list], dtype=np.int32)
    postings = np.concatenate(post_list) if post_list else np.zeros(0, dtype=np.int32)
    doc_off = np.zeros(len(post_list) + 1, dtype=np.int64); np.cumsum(lens, out=doc_off[1:])
    df = np.bincount(postings, minlength=len(terms)).astype(np.int64)
    np.savez_compressed(f"{IDX}/bm25.npz", postings=postings, doc_off=doc_off, lens=lens, df=df)
    json.dump(terms, open(f"{IDX}/terms.json", "w"), ensure_ascii=False)
    man = {"chunks": N, "terms": len(terms), "sec": round(time.time() - t0, 1)}
    json.dump(man, open(f"{IDX}/manifest.json", "w"))
    print("INDEX-DONE", man, flush=True)
else:  # поиск
    z = np.load(f"{IDX}/bm25.npz"); terms = json.load(open(f"{IDX}/terms.json"))
    postings, doc_off, lens, df = z["postings"], z["doc_off"], z["lens"], z["df"]
    N = len(lens); avg = float(lens.mean())
    scores = np.zeros(N, dtype=np.float64)
    qtoks = [t for t in tokenize(a.query) if t in terms]
    for w in qtoks:
        tid = terms[w]; idf = math.log(1 + (N - df[tid] + 0.5) / (df[tid] + 0.5))
        pos = np.flatnonzero(postings == tid)
        docs = np.searchsorted(doc_off, pos, side="right") - 1
        tf = np.bincount(docs, minlength=N).astype(np.float64)
        dl = lens.astype(np.float64)
        scores += idf * (tf * 2.2) / (tf + 1.2 * (1 - 0.75 + 0.75 * dl / avg))
    top = np.argpartition(scores, -a.topk)[-a.topk:][::-1]
    meta = open(f"{a.store}/chunks.meta.jsonl")
    wanted = {int(i): None for i in top}
    for i, line in enumerate(meta):
        if i in wanted: wanted[i] = json.loads(line)
        if all(v is not None for v in wanted.values()): break
    for i in top:
        m = wanted[int(i)]
        print(f"[{scores[int(i)]:.2f}] cid={m['cid']} prov={m['prov']} :: {m['raw'][:180]}")
