#!/usr/bin/env python3
"""Т-3 (реестр п.14): претокенизация корпуса словарём 120K -> uint32-мmap-шарды.
Форматы: data/shards/shard_NNN.u32 (mmap-runtime, плоские токены) + shard_NNN.json
(границы документов); zstd-архив копия (хранение/передача). Сид пинится, шарды
бит-сравнимы между прогонами. Манифест: sha256 каждого шарда, токенов, документов."""
import hashlib, json, os, time
MAKE_ZST = "--zst" in os.sys.argv
try:
    import zstandard as zstd
except Exception:
    zstd = None
import numpy as np
from tokenizers import Tokenizer

T3 = "/Users/roman/проекты/t3"
CORPUS = f"{T3}/data/corpus"
SHARDS = f"{T3}/data/shards"
TOK = f"{T3}/tokenizers/bpe_117k/tokenizer.json"
SEED = 20261116
SHARD_DOCS = 20000          # документов на шард
BATCH = 4096
os.makedirs(SHARDS, exist_ok=True)

tok = Tokenizer.from_file(TOK)
tok.model  # noqa
import tokenizers
if hasattr(tok, "enable_padding"):
    pass

def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()

# манифест: пересборка с диска (идемпотентно, переживает смерти процесса)
def rebuild_from_disk():
    out = []
    for f in sorted(os.listdir(SHARDS)):
        if not f.endswith(".json"):
            continue
        base = f"{SHARDS}/{f[:-5]}"
        meta = json.load(open(base + ".json"))
        toks = sum(d["len"] for d in meta["docs"])
        rec = {"n": int(f[:-5].split("_")[1]), "tokens": toks,
               "docs": len(meta["docs"]), "sha256_u32": sha256(base + ".u32")}
        if os.path.exists(base + ".u32.zst"):
            rec["sha256_zst"] = sha256(base + ".u32.zst")
        out.append(rec)
    return out

man = {"seed": SEED, "tokenizer_sha256": sha256(TOK), "shards": rebuild_from_disk()}
DONE_SHARDS = len(man["shards"])
SKIP_DOCS = DONE_SHARDS * SHARD_DOCS
json.dump(man, open(f"{T3}/manifest/shards_manifest.json", "w"),
          ensure_ascii=False, indent=1)
print(f"resume: DONE_SHARDS={DONE_SHARDS} SKIP_DOCS={SKIP_DOCS} n_shards стартует с {DONE_SHARDS}", flush=True)
print(f"resume: {DONE_SHARDS} шардов с диска", flush=True)

def docs_iter():
    """Потоковое чтение (chunks) — целые файлы в RAM не читаем (zzz4 = 103 ГБ убил процесс)."""
    n = 0
    for fn in sorted(os.listdir(CORPUS)):
        if fn.endswith(".txt"):
            buf = ""
            with open(os.path.join(CORPUS, fn), encoding="utf-8") as f:
                for chunk in iter(lambda: f.read(1 << 22), ""):
                    buf += chunk
                    parts = buf.split("\n\n")
                    buf = parts.pop()
                    for d in parts:
                        if d.strip():
                            if n < SKIP_DOCS:
                                n += 1
                            else:
                                yield d
            if buf.strip():
                if n < SKIP_DOCS:
                    n += 1
                else:
                    yield buf

t0 = time.time()
buf, starts, lens, n_docs, n_shards, total_tokens = [], [], [], 0, 0, 0
n_shards = DONE_SHARDS   # ПОСЛЕ кортежа, иначе обнуление
assert n_shards == DONE_SHARDS and SKIP_DOCS == DONE_SHARDS * SHARD_DOCS, "init сломан"

def flush_shard():
    global buf, starts, lens, n_docs, n_shards, total_tokens
    n_shards += DONE_SHARDS if False else 0  # no-op
    if not buf:
        return
    arr = np.concatenate(buf).astype(np.uint32)
    base = f"{SHARDS}/shard_{n_shards:05d}"
    tmp = base + ".tmp"
    arr.tofile(tmp + ".u32")
    meta = {"start": 0, "docs": [{"start": int(s), "len": int(l)}
                                 for s, l in zip(starts, lens)]}
    json.dump(meta, open(tmp + ".json", "w"))
    if MAKE_ZST and zstd is not None:
        cctx = zstd.ZstdCompressor(level=9)
        with open(tmp + ".u32", "rb") as fi, open(tmp + ".u32.zst", "wb") as fo:
            cctx.copy_stream(fi, fo)
    for ext in ((".u32", ".json") + ((".u32.zst",) if MAKE_ZST else ())):
        os.replace(tmp + ext, base + ext)
    rec = {"n": n_shards, "tokens": int(len(arr)), "docs": len(lens),
           "sha256_u32": sha256(base + ".u32")}
    if MAKE_ZST:
        rec["sha256_zst"] = sha256(base + ".u32.zst")
    man["shards"].append(rec)
    json.dump(man, open(f"{T3}/manifest/shards_manifest.json", "w"),
              ensure_ascii=False, indent=1)
    total_tokens += len(arr)
    print(f"shard {n_shards}: {len(arr)} ток, {len(lens)} док, "
          f"{time.time()-t0:.0f}с", flush=True)
    buf, starts, lens, n_docs = [], [], [], 0
    n_shards += 1

batch = []
for d in docs_iter():
    batch.append(d)
    if len(batch) >= BATCH:
        encs = tok.encode_batch(batch)
        pos = sum(len(x) for x in buf) if buf else 0
        for e in encs:
            a = np.array(e.ids, dtype=np.uint32)
            buf.append(a)
            starts.append(pos)
            lens.append(len(a))
            pos += len(a)
        n_docs += len(batch)
        batch = []
        if n_docs >= SHARD_DOCS:
            flush_shard()
if batch:
    encs = tok.encode_batch(batch)
    pos = sum(len(x) for x in buf) if buf else 0
    for e in encs:
        a = np.array(e.ids, dtype=np.uint32)
        buf.append(a)
        starts.append(pos)
        lens.append(len(a))
        pos += len(a)
    n_docs += len(batch)
flush_shard()

man["total_tokens"] = int(total_tokens)
man["total_shards"] = n_shards
man["sec"] = round(time.time() - t0)
json.dump(man, open(f"{T3}/manifest/shards_manifest.json", "w"),
          ensure_ascii=False, indent=1)
print(f"SHARDS-DONE: {n_shards} шардов, {total_tokens/1e6:.0f}M токенов, "
      f"{man['sec']}с")
