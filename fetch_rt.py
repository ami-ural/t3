#!/usr/bin/env python3
"""Fetch-рантайм Т-250 (пакет 3, контракт C.3): поиск -> <|memory|>-блок -> журнал дыр.
Офлайн-probe без ядра: python fetch_rt.py --probe "вопрос" [--topk 3]
API: from fetch_rt import FetchRT; rt = FetchRT(store); rt.search(q) -> [meta];
     rt.memory_block(metas) -> list[int] (готовые id токенов)."""
import argparse, json, math, os, re, time
import numpy as np

FETCH, FETCH_E, MEMORY, MEMORY_E, SEP = 3, 4, 5, 6, 7
WORD = re.compile(r"[а-яА-Яa-zA-Z0-9ёЁ]+")

class FetchRT:
    def __init__(self, store):
        self.store = store
        self.meta = open(f"{store}/chunks.meta.jsonl")
        self.ids = np.memmap(f"{store}/chunks.ids", dtype=np.uint32, mode="r")
        z = np.load(f"{store}/index_bm25/bm25.npz")
        self.postings, self.doc_off, self.lens, self.df = z["postings"], z["doc_off"], z["lens"], z["df"]
        self.terms = json.load(open(f"{store}/index_bm25/terms.json"))
        self.N = len(self.lens); self.avg = float(self.lens.mean())

    def _line(self, i):
        self.meta.seek(0)
        for j, line in enumerate(self.meta):
            if j == i: return json.loads(line)

    def search(self, query, topk=3):
        scores = np.zeros(self.N, dtype=np.float64)
        for w in WORD.findall(query.lower()):
            if w not in self.terms: continue
            tid = self.terms[w]; idf = math.log(1 + (self.N - self.df[tid] + 0.5) / (self.df[tid] + 0.5))
            pos = np.flatnonzero(self.postings == tid)
            docs = np.searchsorted(self.doc_off, pos, side="right") - 1
            tf = np.bincount(docs, minlength=self.N).astype(np.float64)
            dl = self.lens.astype(np.float64)
            scores += idf * (tf * 2.2) / (tf + 1.2 * (1 - 0.75 + 0.75 * dl / self.avg))
        top = np.argpartition(scores, -topk)[-topk:][::-1]
        return [(int(i), float(scores[int(i)]), self._line(int(i))) for i in top]

    def chunk_ids(self, meta):
        off, n = meta["off"], meta["n"]
        return self.ids[off // 4: off // 4 + n].tolist()

    def memory_block(self, metas):
        out = [MEMORY]
        for m in metas:
            out += self.chunk_ids(m) + [SEP]
        out[-1] = MEMORY_E
        return out

    def probe(self, question, topk=3, holes=f"{os.path.expanduser('~/проекты/t3')}/data/store/holes.jsonl"):
        res = self.search(question, topk)
        os.makedirs(os.path.dirname(holes), exist_ok=True)
        if res[0][1] <= 0.0:  # ничего не нашли -> журнал дыр
            with open(holes, "a") as f:
                f.write(json.dumps({"t": time.strftime("%F %T"), "q": question, "note": "empty retrieval"}, ensure_ascii=False) + "\n")
            print("ДЫРА: ничего не найдено -> журнал дыр")
            return []
        block = self.memory_block([m for _, _, m in res])
        print(f"нашёл {len(res)} чанков, блок {len(block)} токенов")
        for i, s, m in res:
            print(f"  [{s:.2f}] {m['cid']} prov={m['prov']['doc']}w{m['prov']['w0']} :: {m['raw'][:150]}")
        print(f"  block-head: {block[:12]}... <|memory|>=5 <|/memory|>=6 sep=7")
        return block

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--store", default="data/store/ru_fineweb")
    p.add_argument("--probe", default=None)
    p.add_argument("--topk", type=int, default=3)
    a = p.parse_args()
    rt = FetchRT(a.store)
    if a.probe:
        rt.probe(a.probe, a.topk)
    else:
        print(f"FetchRT готов: {rt.N} чанков, {len(rt.terms)} термов. Используйте --probe 'вопрос'")
