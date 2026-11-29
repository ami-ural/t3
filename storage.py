#!/usr/bin/env python3
"""Хранилище Т-250 (замысел гл.8): корпус -> чанки {ids + raw + provenance}.
ids: uint32-плоский файл (та же токенизация, что у обучения, bpe_117k).
meta: jsonl {cid, prov{src,doc,span}, raw} + манифест. Дедуп нормализованным хэшем.
Запуск: python storage.py --in data/corpus_add/x.jsonl --out data/store/x [--limit N]
Импорт: from storage import build_store; build_store(inp, out, ...) — для бинарника/контура."""
import argparse, hashlib, json, os, re, time
import numpy as np

WORDS, OV = 180, 30

def _norm(s):
    return re.sub(r"\W+", " ", s.lower())[:256]

def build_store(inp, out, words=180, overlap=30, limit=0, tok_path=None):
    from tokenizers import Tokenizer
    if tok_path is None:
        tok_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "tokenizers/bpe_117k/tokenizer.json")
    tok = Tokenizer.from_file(tok_path)
    os.makedirs(out, exist_ok=True)
    ids_f = open(f"{out}/chunks.ids", "wb")
    meta_f = open(f"{out}/chunks.meta.jsonl", "w", encoding="utf-8")
    seen, n_doc, n_chunk, n_tok = set(), 0, 0, 0
    t0 = time.time()
    src = os.path.basename(out)

    def flush(chunk_words, doc, span0):
        nonlocal n_chunk, n_tok
        raw = " ".join(chunk_words)
        h = hashlib.md5(_norm(raw).encode()).hexdigest()
        if h in seen:
            return
        enc = tok.encode(raw, add_special_tokens=False).ids
        arr = np.asarray(enc, dtype=np.uint32)
        off = ids_f.tell()
        ids_f.write(arr.tobytes())
        cid = f"{src}-{n_chunk:07d}"
        meta_f.write(json.dumps({"cid": cid, "off": off, "n": len(arr),
                                 "prov": {"src": src, "doc": doc, "w0": span0, "w1": span0 + len(chunk_words)},
                                 "raw": raw}, ensure_ascii=False) + "\n")
        seen.add(h); n_chunk += 1; n_tok += len(arr)

    with open(inp) as f:
        for di, line in enumerate(f):
            if limit and di >= limit:
                break
            try:
                text = json.loads(line)["text"]
            except Exception:
                continue
            w = text.split()
            if len(w) < 50:
                continue
            n_doc += 1
            i = 0
            while i < len(w):
                flush(w[i:i + words], di, i)
                i += words - overlap
            if di % 20000 == 0:
                print(f"  док {di}, чанков {n_chunk}, ток {n_tok/1e6:.0f}M, {time.time()-t0:.0f}с", flush=True)
    ids_f.close(); meta_f.close()
    man = {"store": os.path.basename(out), "src": os.path.basename(inp), "docs": n_doc,
           "chunks": n_chunk, "tokens": n_tok, "words_per_chunk": words, "overlap": overlap,
           "sec": round(time.time() - t0, 1),
           "sha_meta": hashlib.sha256(open(f"{out}/chunks.meta.jsonl", "rb").read()).hexdigest()[:16]}
    json.dump(man, open(f"{out}/manifest.json", "w"), ensure_ascii=False, indent=1)
    print("STORAGE-DONE", json.dumps(man), flush=True)
    return man

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--in", dest="inp", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--words", type=int, default=180)
    p.add_argument("--overlap", type=int, default=30)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--tok", default=None)
    a = p.parse_args()
    build_store(a.inp, a.out, a.words, a.overlap, a.limit, a.tok)
