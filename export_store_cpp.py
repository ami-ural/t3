#!/usr/bin/env python3
# export_store_cpp.py — store (bm25-индекс + meta) -> плоский store.bin для тритон-сервера (mmap).
# Формат store.bin (все little-endian):
#   hdr: magic "T3ST01", u64 n_terms, u64 n_docs, double avg_len
#   terms blob: последовательные NUL-terminated utf-8 строки
#   term table: n_terms × {u64 name_off, u32 df, u64 post_off}  (post_off в байтах от начала postings blob)
#   postings blob: per term: df × {u32 doc, u32 tf}
#   doclens: n_docs × u32
#   meta offs: n_docs × u64 (байт-офсет строки в chunks.meta.jsonl)
import json, os, struct, sys
import numpy as np

def main(store_dir, out_path=None):
    idx = f"{store_dir}/index_bm25/bm25.npz"
    terms_p = f"{store_dir}/index_bm25/terms.json"
    meta_p = f"{store_dir}/chunks.meta.jsonl"
    out_path = out_path or f"{store_dir}/store.bin"

    z = np.load(idx)
    terms = json.load(open(terms_p))            # term(str) -> id
    df_arr = z["df"]; postings = z["postings"]; doc_off = z["doc_off"]; lens = z["lens"]
    N = len(lens)
    avg = float(lens.mean())
    n_terms = len(terms)
    id2term = [None]*n_terms
    for t, i in terms.items():
        id2term[i] = t

    print("инверсия постингов…", flush=True)
    inv = [[] for _ in range(n_terms)]
    p = postings
    for d in range(N):
        seg = p[doc_off[d]:doc_off[d+1]]
        if len(seg) == 0:
            continue
        u, c = np.unique(seg, return_counts=True)
        for t, tf in zip(u, c):
            inv[int(t)].append((d, int(tf)))

    print("мета-офсеты…", flush=True)
    meta_offs = np.zeros(N, dtype=np.uint64)
    with open(meta_p, "rb") as f:
        off = 0
        for i in range(N):
            meta_offs[i] = off
            f.readline()
            off = f.tell()

    print(f"запись: n_terms={n_terms} N={N} avg={avg:.1f}", flush=True)
    with open(out_path, "wb") as f:
        f.write(struct.pack("<8sQQd", b"T3ST01", n_terms, N, avg))
        # terms blob + table + postings — два прохода: сначала соберём в память частями
        blob = bytearray(); table = bytearray(); post = bytearray()
        cur_name = 0; cur_post = 0
        for i in range(n_terms):
            b = id2term[i].encode("utf-8")
            lst = inv[i]
            table += struct.pack("<QIQ", cur_name, len(lst), cur_post)
            blob += b + b"\x00"
            cur_name += len(b) + 1
            for (d, tf) in lst:
                post += struct.pack("<II", d, tf)
            cur_post += len(lst) * 8
        f.write(bytes(blob)); f.write(bytes(table)); f.write(bytes(post))
        f.write(lens.astype(np.uint32).tobytes())
        f.write(meta_offs.tobytes())
    print(f"готово: {out_path} ({os.path.getsize(out_path)/1e9:.2f} ГБ)")

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
