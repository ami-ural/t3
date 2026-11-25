#!/usr/bin/env python3
"""librusec -> блоки ~2000 слов -> фильтр ingest-стиля -> dedup -> data/librusec_prep/zzz4_librusec.txt.
Вход: data/librusec/NN.jsonl.zst БЕЗ .aria2-сиbling (только докачанные). Выход собирается в .tmp
и переносится в data/corpus/ только после прохода ВСЕХ 23 файлов (защита pretokenize-resume).
Состояние: data/librusec_prep/state.json + seen.txt (дедуп переживает перезапуски).
Строка librusec: {"text": ..., "id": ...}. id игнорируем (жанровой метаданты в файлах нет).
ОСОБЕННОСТЬ: книги в файлах — одной строкой без переносов; режем на предложения."""
import hashlib, json, os, re, sys
import zstandard as zstd

T3 = "/Users/roman/проекты/t3"
SRC = f"{T3}/data/librusec"
WORK = f"{T3}/data/librusec_prep"
OUT_TMP = f"{WORK}/zzz4_librusec.txt.tmp"
OUT_FINAL = f"{T3}/data/corpus/zzz4_librusec.txt"
STATE = f"{WORK}/state.json"
SEEN = f"{WORK}/seen.txt"
BLOCK_WORDS = 2000
MIN_CHARS, MAX_CHARS = 500, 200000
SENT = re.compile(r"(?<=[.!?…»\"])\s+")
BOILER = re.compile(r"(cookie|javascript|подпишитесь|редaкция|©|все права|user agreement)", re.I)

def norm(s): return re.sub(r"\W+", " ", s.lower())[:256]
def ok(t):
    n = len(t)
    if not (MIN_CHARS <= n <= MAX_CHARS): return False
    if sum(c.isalpha() for c in t) / max(1, n) < 0.55: return False
    if BOILER.search(t[:2000]) and n < 40000: return False
    if t.count("http") > 8: return False
    return True

def blocks_of(text):
    """Текст -> блоки ~BLOCK_WORDS слов: сначала по переносам, длинное — по предложениям."""
    buf, n = [], 0
    for par in text.split("\n"):
        pieces = [par] if len(par.split()) <= BLOCK_WORDS else SENT.split(par)
        for pc in pieces:
            w = len(pc.split())
            if n + w > BLOCK_WORDS and buf:
                yield "\n".join(buf); buf, n = [], 0
            if pc.strip():
                buf.append(pc.strip()); n += w
    if buf and n >= 80:
        yield "\n".join(buf)

def main():
    os.makedirs(WORK, exist_ok=True)
    state = json.load(open(STATE)) if os.path.exists(STATE) else {"done": [], "blocks": 0}
    seen = set()
    if os.path.exists(SEEN):
        with open(SEEN) as f:
            seen = set(l.strip() for l in f if l.strip())
    print(f"seen загружен: {len(seen)}", flush=True)

    files = sorted(f for f in os.listdir(SRC) if f.endswith(".jsonl.zst") and not os.path.exists(f"{SRC}/{f}.aria2"))
    todo = [f for f in files if f not in state["done"]]
    print(f"файлов готово: {len(files)}, в очереди: {len(todo)}, блоков уже: {state['blocks']}", flush=True)

    out = open(OUT_TMP, "a", encoding="utf-8")
    seenf = open(SEEN, "a")
    for f in todo:
        path = f"{SRC}/{f}"
        n_in = n_keep = 0
        dctx = zstd.ZstdDecompressor(max_window_log=31)
        carry = b""
        with open(path, "rb") as fh, dctx.stream_reader(fh, read_size=1 << 22) as r:
            while True:
                chunk = r.read(1 << 22)
                if not chunk: break
                carry += chunk
                *lines, carry = carry.split(b"\n")
                for raw in lines:
                    if not raw.strip(): continue
                    n_in += 1
                    try:
                        t = json.loads(raw)["text"]
                    except Exception:
                        continue
                    for b in blocks_of(t):
                        if not ok(b): continue
                        h = hashlib.md5(norm(b).encode()).hexdigest()
                        if h in seen: continue
                        seen.add(h); seenf.write(h + "\n")
                        out.write(b.replace("\n\n", "\n") + "\n\n")
                        n_keep += 1
        out.flush(); seenf.flush()
        state["done"].append(f); state["blocks"] += n_keep
        json.dump(state, open(STATE, "w"))
        print(f"[{f}] строк {n_in} -> блоков {n_keep} (всего {state['blocks']})", flush=True)

    out.close(); seenf.close()
    if len(state["done"]) == 20:
        os.replace(OUT_TMP, OUT_FINAL)
        json.dump({**state, "final": OUT_FINAL}, open(STATE, "w"))
        print(f"ВСЕ 23 ФАЙЛА ГОТОВЫ -> {OUT_FINAL}; блоков {state['blocks']}", flush=True)
    else:
        print(f"прогресс {len(state['done'])}/20; следующий запуск догонит", flush=True)

if __name__ == "__main__":
    main()
