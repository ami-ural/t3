#!/usr/bin/env python3
"""trace_gen2.py — генератор трасс v2 (эпистемический протокол, Инструменты 36/Э-1).
4 паттерна (доли 30/40/20/10):
  P1 чистый вывод  — NuminaMath: задача+решение, БЕЗ fetch (опора=веса)
  P2 прямой удар   — клоз из чанка: вопрос -> немедленный <|fetch|> -> <|memory|>чанк -> ответ
  P3 цепной синтез — два чанка одного документа: два fetch -> склейка фактов с provenance
  P4 дыра-гипотеза — fetch -> <|empty|>(8) -> ответ-помеченная гипотеза (Принцип гипотезы)
Каждая трасса начинается state-блоком: [ст: тип=..; опора=..; риск=..]
Выход (контракт loader'а): traces.ids (плоские токены), traces.sizes, traces.meta.jsonl.
"""
import json, re, os, glob, random, argparse, time
import numpy as np
from tokenizers import Tokenizer

T3 = os.path.expanduser("~/проекты/t3")
p = argparse.ArgumentParser()
p.add_argument("--out", default=f"{T3}/data/traces_v2")
p.add_argument("--n1", type=int, default=150000)   # P1
p.add_argument("--n2", type=int, default=200000)   # P2
p.add_argument("--n3", type=int, default=100000)   # P3
p.add_argument("--n4", type=int, default=50000)    # P4
p.add_argument("--seed", type=int, default=17)
a = p.parse_args()
os.makedirs(a.out, exist_ok=True)
rng = random.Random(a.seed)

tok = Tokenizer.from_file(f"{T3}/tokenizers/bpe_117k/tokenizer.json")
FETCH, FETCH_E, MEMORY, MEMORY_E, SEP, EMPTY = 3, 4, 5, 6, 7, 8
def enc(s): return tok.encode(s, add_special_tokens=False).ids

STATE = {
    1: "[ст: тип=логика; опора=веса; риск=низ] ",
    2: "[ст: тип=факт; опора=диск; риск=низ] ",
    3: "[ст: тип=факт; опора=диск; риск=сред] ",
    4: "[ст: тип=факт; опора=диск; риск=выс] ",
}

# ---------- источники ----------
def load_wiki():
    rows = [json.loads(l) for l in open(f"{T3}/data/store/ru_wiki_clean.jsonl", encoding="utf-8")]
    return [{"title": r["title"], "text": r["text"]} for r in rows]

def wiki_chunks(article, words=180, overlap=30):
    w = article["text"].split()
    out, i = [], 0
    while i < len(w):
        out.append(" ".join(w[i:i + words]))
        i += words - overlap
    return [c for c in out if len(c) > 200]

RE_FACT = re.compile(r"(1[5-9]\d{2}|20[0-2]\d)\s*г|\d+\s*(%|тыс|млн|км|лет|чел)|[А-ЯЁ][а-яё]+\s+[А-ЯЁ][а-яё]+")
def fact_sentence(chunk):
    for s in re.split(r"(?<=[.!?])\s+", chunk):
        s = s.strip()
        if 50 < len(s) < 300 and RE_FACT.search(s) and not any(
                j in s.lower() for j in ("http", "©", "см.", "тел.")):
            return s
    return None

def blankify(sent):
    """прячем главную сущность предложения за [ ... ]"""
    m = re.search(r"(1[5-9]\d{2}|20[0-2]\d)\s*г(?:ода|оду)?\.?|\d+[\d\.]*\s*(?:%|тыс\.?|млн|км|лет)?|[А-ЯЁ][а-яё]{2,}(?:-[А-ЯЁ][а-яё]+)?", sent)
    if not m: return None, None
    ans = m.group(0).strip()
    q = sent[:m.start()] + "[ ... ]" + sent[m.end():]
    return q, ans

class Emitter:
    def __init__(self):
        self.ids = open(f"{a.out}/traces.ids", "wb")
        self.sizes = open(f"{a.out}/traces.sizes", "wb")
        self.meta = open(f"{a.out}/traces.meta.jsonl", "w")
        self.n = 0
    def emit(self, pattern, pieces, meta):
        """pieces: список сегментов [str|list[int]] -> плоский id-поток с сепаратором 7 между ними"""
        stream = []
        for pc in pieces:
            stream += enc(pc) if isinstance(pc, str) else pc
            stream.append(SEP)
        arr = np.asarray(stream, dtype=np.uint32)
        self.ids.write(arr.tobytes())
        self.sizes.write(np.int32(arr.size).tobytes())
        meta = {"tid": self.n, "pattern": pattern, **meta}
        self.meta.write(json.dumps(meta, ensure_ascii=False) + "\n")
        self.n += 1
        if self.n % 50000 == 0:
            print(f"  {self.n} трасс, {time.time()-T00:.0f}с", flush=True)

T00 = time.time()

# ---------- P1: чистый вывод (NuminaMath) ----------
def gen_p1(em):
    import pyarrow.parquet as pq
    files = sorted(glob.glob(f"{T3}/data/hf/AI-MO__NuminaMath-CoT/*.parquet"))
    n_target, per_file = a.n1, max(1, a.n1 // len(files))
    for f in files:
        if em.n >= a.n1: break
        t = pq.read_table(f, columns=["problem", "solution"])
        rows = t.to_pylist()
        rng.shuffle(rows)
        k = 0
        for r in rows:
            if k >= per_file or em.n >= a.n1: break
            prob, sol = (r.get("problem") or "").strip(), (r.get("solution") or "").strip()
            if not prob or not sol or len(prob) < 40 or len(sol) < 60: continue
            if len(enc(prob)) + len(enc(sol)) > 900: continue
            em.emit(1, [STATE[1] + prob, sol], {"src": "numina", "q": prob[:100]})
            k += 1

# ---------- P2/P3/P4: чанковые ----------
def gen_chunk_patterns(em, wiki):
    arts = [a for a in wiki if len(a["text"]) > 800]
    done2 = done3 = done4 = 0
    total_target = a.n2 + a.n3 + a.n4
    while (done2 < a.n2 or done3 < a.n3 or done4 < a.n4) and em.n < 10**7:
        art = arts[rng.randrange(len(arts))]
        chunks = wiki_chunks(art)
        if len(chunks) < 1: continue
        c = chunks[rng.randrange(len(chunks))]
        sent = fact_sentence(c)
        if not sent: continue
        q, ans = blankify(sent)
        if not q or not ans or len(ans) < 2: continue
        r = rng.random()
        if r < 0.4 and done2 < a.n2:
            pieces = [STATE[2] + f"Восстановите факт: {q}",
                      [FETCH] + enc(ans) + [FETCH_E],
                      [MEMORY] + enc(c) + [MEMORY_E],
                      f"Ответ: {ans}."]
            em.emit(2, pieces, {"src": "wiki", "q": q[:100], "a": ans})
            done2 += 1
        elif r < 0.6 and done3 < a.n3 and len(chunks) >= 2:
            j = rng.randrange(len(chunks))
            if j == chunks.index(c): j = (j + 1) % len(chunks)
            c2 = chunks[j]
            s2 = fact_sentence(c2)
            if not s2: continue
            q2, a2 = blankify(s2)
            if not q2: continue
            pieces = [STATE[3] + f"Сопоставьте два фрагмента. Вопрос: {q} И заодно: {q2}",
                      [FETCH] + enc(ans) + [FETCH_E],
                      [MEMORY] + enc(c) + [MEMORY_E],
                      [FETCH] + enc(a2) + [FETCH_E],
                      [MEMORY] + enc(c2) + [MEMORY_E],
                      f"Ответ по первому фрагменту: {ans}. По второму: {a2}."]
            em.emit(3, pieces, {"src": "wiki2", "q": (q + " | " + q2)[:150]})
            done3 += 1
        elif r < 0.7 and done4 < a.n4:
            pieces = [STATE[4] + f"Восстановите факт: {q}",
                      [FETCH] + enc(ans) + [FETCH_E],
                      [EMPTY],
                      f"Достоверных данных в памяти нет; гипотеза: вероятно, {ans}. Требуется проверка по первоисточнику."]
            em.emit(4, pieces, {"src": "wiki_hole", "q": q[:100]})
            done4 += 1
    print(f"чанковые: P2={done2} P3={done3} P4={done4}", flush=True)

em = Emitter()
print("P1 (чистый вывод):", flush=True)
gen_p1(em)
print("P2-P4 (чанковые):", flush=True)
gen_chunk_patterns(em, load_wiki())
em.ids.close(); em.sizes.close(); em.meta.close()
print(f"ГОТОВО: {em.n} трасс -> {a.out}, {time.time()-T00:.0f}с", flush=True)
