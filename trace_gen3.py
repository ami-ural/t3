#!/usr/bin/env python3
"""trace_gen3.py — генератор трасс v3 по утверждённым полосам (35/20/35/10).
Полосы (решение заказчика 30.11):
  1. Логика/мат/код RU+EN   35%: numina EN + ru_reason + синтетика RU (шаблоны)
  2. Эпистемические трассы  20%: P2/P3/P4 wiki + Entity Swapping (30% P2)
  3. Литература RU          35%: либрусек, чанк -> продолжение
  4. Диалоги                10%: gm-диалоги (запас ~6.5% — дефицит, см. журнал)
Цель ~2.4 млрд токенов. CPU-задача, параллельно с тренером. Контракт выхода как в v2.
"""
import json, re, os, glob, random, argparse, time
import numpy as np
from tokenizers import Tokenizer

T3 = os.path.expanduser("~/проекты/t3")
p = argparse.ArgumentParser()
p.add_argument("--out", default=f"{T3}/data/traces_v3")
p.add_argument("--n1",    type=int, default=600000)   # P1 EN numina (весь запас ~688K)
p.add_argument("--n1ru",  type=int, default=7500)     # P1-RU ru_reason (весь объём)
p.add_argument("--n1syn", type=int, default=400000)   # P1-RU синтетика (доля снижена: появились реальные)
p.add_argument("--n2",    type=int, default=650000)   # P2 прямой удар (+entity swap)
p.add_argument("--n3",    type=int, default=270000)   # P3 цепной синтез
p.add_argument("--n4",    type=int, default=80000)    # P4 дыра-гипотеза
p.add_argument("--n5",    type=int, default=1450000)  # P5 литература (либрусек)
p.add_argument("--n6",    type=int, default=62000)    # P6 диалоги (gm, весь запас)
p.add_argument("--n_orca",   type=int, default=0)   # P1-RU orca-math-word-problems-200k-ru (добивка)
p.add_argument("--n_omr",    type=int, default=0)   # P1 EN OpenMathReasoning CoT (добивка)
p.add_argument("--n6b",      type=int, default=0)   # P6 диалоги ru_turbo_alpaca + ru_sharegpt_cleaned (добивка)
p.add_argument("--n_ground", type=int, default=0)   # P2 Grounded-RAG-RU-v2 (добивка)
p.add_argument("--n_mccme",  type=int, default=0)   # P1-RU МЦНМО (задачники, добивка)
p.add_argument("--n5b", type=int, default=0)   # P5 ru_classics (добивка канона)
p.add_argument("--lit-step", type=int, default=150)
p.add_argument("--seed", type=int, default=23)
p.add_argument("--append", action="store_true", help="дописать в существующий пул (добивка до 3 млрд), не перезаписывать")
a = p.parse_args()
os.makedirs(a.out, exist_ok=True)
rng = random.Random(a.seed + (777 if a.append else 0))

tok = Tokenizer.from_file(f"{T3}/tokenizers/bpe_117k/tokenizer.json")
FETCH, FETCH_E, MEMORY, MEMORY_E, SEP, EMPTY = 3, 4, 5, 6, 7, 8
def enc(s): return tok.encode(s, add_special_tokens=False).ids

STATE = {
    1: "[ст: тип=логика; опора=веса; риск=низ] ",
    2: "[ст: тип=факт; опора=диск; риск=низ] ",
    3: "[ст: тип=факт; опора=диск; риск=сред] ",
    4: "[ст: тип=факт; опора=диск; риск=выс] ",
    5: "[ст: тип=язык; опора=веса; риск=низ] ",
    6: "[ст: тип=диалог; опора=веса; риск=низ] ",
}

def cyr_frac(s):
    cyr = sum(1 for c in s if 'а' <= c.lower() <= 'я' or c.lower() == 'ё')
    lat = sum(1 for c in s if 'a' <= c.lower() <= 'z')
    return cyr / max(1, cyr + lat)

class Emitter:
    def __init__(self):
        mode = "ab" if a.append else "wb"
        self.ids = open(f"{a.out}/traces.ids", mode)
        self.sizes = open(f"{a.out}/traces.sizes", mode)
        self.meta = open(f"{a.out}/traces.meta.jsonl", "a" if a.append else "w")
        self.n = 0
        self.tok_total = 0
        # в append-режиме tid продолжают нумерацию пула
        self.base_tid = 0
        if a.append:
            try:
                with open(f"{a.out}/traces.meta.jsonl", encoding="utf-8") as mf:
                    for _ in mf: self.base_tid += 1
            except FileNotFoundError:
                pass
    def emit(self, pattern, pieces, meta):
        stream = []
        for pc in pieces:
            stream += enc(pc) if isinstance(pc, str) else pc
            stream.append(SEP)
        arr = np.asarray(stream, dtype=np.uint32)
        self.ids.write(arr.tobytes())
        self.sizes.write(np.int32(arr.size).tobytes())
        meta = {"tid": (self.base_tid + self.n), "pattern": pattern, **meta}
        self.meta.write(json.dumps(meta, ensure_ascii=False) + "\n")
        self.n += 1
        self.tok_total += arr.size
        if self.n % 100000 == 0:
            print(f"  {self.n} трасс, {self.tok_total/1e6:.0f} млн токенов, {time.time()-T00:.0f}с", flush=True)

T00 = time.time()

# ---------- ПОЛОСА 1: логика/мат ----------
def gen_p1(em):
    import pyarrow.parquet as pq
    files = sorted(glob.glob(f"{T3}/data/hf/AI-MO__NuminaMath-CoT/*.parquet"))
    per_file = max(1, a.n1 // max(1, len(files)))
    for f in files:
        if em.n >= a.n1: break
        rows = pq.read_table(f, columns=["problem", "solution"]).to_pylist()
        rng.shuffle(rows)
        k = 0
        for r in rows:
            if k >= per_file or em.n >= a.n1: break
            prob, sol = (r.get("problem") or "").strip(), (r.get("solution") or "").strip()
            if not prob or not sol or len(prob) < 40 or len(sol) < 60: continue
            if len(enc(prob)) + len(enc(sol)) > 900: continue
            em.emit(1, [STATE[1] + prob, sol], {"src": "numina", "q": prob[:100]})
            k += 1

def gen_p1_ru(em):
    path = f"{T3}/data/corpus/ru_reason.txt"
    q = sol = None
    made = 0
    def flush():
        nonlocal q, sol, made
        if q and sol:
            q, sol = q.strip(), sol.strip()
            if 30 < len(q) < 800 and 40 < len(sol) < 4000 and cyr_frac(q) > 0.4 and made < a.n1ru:
                em.emit(1, [STATE[1] + q, sol], {"src": "ru_reason", "q": q[:100]})
                made += 1
        q = sol = None
    for line in open(path, encoding="utf-8", errors="ignore"):
        line = line.rstrip()
        if line.startswith("Вопрос:"):
            flush(); q = line[len("Вопрос:"):]
        elif line.startswith("Решение:"):
            sol = line[len("Решение:"):]
        elif line and sol is not None:
            sol += " " + line
        elif line and q is not None and sol is None:
            q += " " + line
    flush()
    print(f"P1-RU: {made} трасс", flush=True)

NAMES_M = ["Иван", "Пётр", "Сергей", "Дмитрий", "Андрей", "Алексей", "Максим", "Николай", "Виктор", "Роман"]
NAMES_F = ["Наталья", "Мария", "Ольга", "Анна", "Елена", "Татьяна", "Светлана", "Екатерина", "Юлия", "Оксана"]
ITEMS = [("клип", "клипа", "клипов"), ("яблоко", "яблока", "яблок"), ("книгу", "книги", "книг"),
         ("билет", "билета", "билетов"), ("открытку", "открытки", "открыток"), ("конфету", "конфеты", "конфет")]
RUB = ("рубль", "рубля", "рублей")

def pl(n, forms):
    n = abs(n) % 100
    if 10 < n < 20: return forms[2]
    n = n % 10
    if n == 1: return forms[0]
    if 1 < n < 5: return forms[1]
    return forms[2]

# ---------- П1-RU: настоящие RU-мат датасеты (gsm8k-ru, T-math, saiga_scored) ----------
def gen_p1_ru_real(em):
    import pyarrow.parquet as pq
    made = 0
    # gsm8k-ru: вопрос/ответ в стиле GSM (<<>> и ####)
    for f in sorted(glob.glob(f"{T3}/data/hf/d0rj__gsm8k-ru/**/*.parquet", recursive=True)):
        for r in pq.read_table(f, columns=["question", "answer"]).to_pylist():
            q, s = (r.get("question") or "").strip(), (r.get("answer") or "").strip()
            if len(q) < 30 or len(s) < 30 or cyr_frac(q) < 0.5: continue
            em.emit(1, [STATE[1] + q, s], {"src": "gsm8k_ru", "q": q[:100]})
            made += 1
    # T-math: олимпиадные задачи (мало, но золото) — вопрос + разбор из solutions
    for f in sorted(glob.glob(f"{T3}/data/hf/t-tech__T-math/**/*.parquet", recursive=True)):
        for r in pq.read_table(f).to_pylist():
            q = (r.get("question") or "").strip()
            sols = r.get("solutions") or []
            s = "\n\n".join(x.strip() for x in sols if x and x.strip())
            ans = (r.get("full_answer") or r.get("verifiable_answer") or "").strip()
            if s and ans: s += f"\n\nОтвет: {ans}."
            if len(q) < 30 or len(s) < 30: continue
            em.emit(1, [STATE[1] + q, s], {"src": "tmath", "q": q[:100]})
            made += 1
    # saiga_scored: математические и логические срезы (messages-формат, фильтр по теме и языку)
    try:
        for f in sorted(glob.glob(f"{T3}/data/hf/IlyaGusev__saiga_scored/**/*.parquet", recursive=True)):
            for r in pq.read_table(f).to_pylist():
                topic = str(r.get("sonnet_topic", "")).lower()
                if not any(k in topic for k in ("math", "reason", "logic", "матем")): continue
                if str(r.get("language", "")).lower() not in ("russian", "ru"): continue
                msgs = r.get("messages") or []
                if len(msgs) < 2: continue
                q = (msgs[0].get("content") or "").strip()
                s = (msgs[1].get("content") or "").strip()
                if len(q) < 30 or len(s) < 30: continue
                em.emit(1, [STATE[1] + q, s], {"src": "saiga_math", "q": q[:100]})
                made += 1
    except Exception as e:
        print(f"saiga: пропуск ({e})", flush=True)
    print(f"P1-RU real: {made} трасс", flush=True)

def gen_p1_syn(em):
    """Синтетика RU GSM-стил: задачи генерируются с гарантированно верным решением."""
    made = 0
    while made < a.n1syn:
        kind = rng.randrange(5)
        female = rng.random() < 0.5
        name = rng.choice(NAMES_F if female else NAMES_M)
        gv = "а" if female else ""          # гласная спряжения: продал/продала
        it = rng.choice(ITEMS)
        if kind == 0:  # купил a по цене b, заплатил c, сдача
            price = rng.randrange(3, 90)
            cnt = rng.randrange(2, 12)
            paid = price * cnt + rng.randrange(1, 200)
            change = paid - price * cnt
            q = f"{name} купил{gv} {cnt} {pl(cnt, it)} по {price} {pl(price, RUB)} за каждую и заплатил{gv} {paid} рублей. Сколько рублей сдачи получил{gv} {name}?"
            s = f"{name} потратил{gv} {cnt} * {price} = <<{cnt}*{price}={price*cnt}>>{price*cnt} рублей. Сдача: {paid} - {price*cnt} = <<{paid}-{price*cnt}={change}>>{change} рублей. #### {change}"
        elif kind == 1:  # в апреле x, в мае в k раз больше/меньше, итого
            base = rng.randrange(6, 60) * 2
            k = rng.choice([2, 3])
            more = rng.random() < 0.5
            second = base * k if more else base // k
            if not more and base % k: continue
            tot = base + second
            word = "больше" if more else "меньше"
            q = f"В апреле {name} продал{gv} {base} {pl(base, it)}, а в мае — в {k} раза {word}. Сколько всего {pl(base + second, it)} продал{gv} {name} за два месяца?"
            op = "*" if more else "/"
            s = f"В мае: {base} {op} {k} = <<{base}{op}{k}={second}>>{second}. Всего: {base} + {second} = <<{base}+{second}={tot}>>{tot}. #### {tot}"
        elif kind == 2:  # скорость/расстояние/время
            v = rng.randrange(4, 19) * 5
            t = rng.randrange(2, 9)
            d = v * t
            q = f"{name} едет на велосипеде со скоростью {v} км/ч. Какое расстояние преодолеет {name} за {t} часов?"
            s = f"Расстояние = скорость * время = {v} * {t} = <<{v}*{t}={d}>>{d} км. #### {d}"
        elif kind == 3:  # возраст: отец в k раз старше
            k = rng.choice([2, 3, 4])
            child = rng.randrange(4, 15)
            parent = child * k
            q = f"Отцу {name} {k} раз больше лет, чем {name}. Сколько лет отцу и {name} вместе, если {name} — {child} лет?"
            s = f"Отцу: {child} * {k} = <<{child}*{k}={parent}>>{parent} лет. Вместе: {parent} + {child} = <<{parent}+{child}={parent+child}>>{parent+child}. #### {parent+child}"
        else:  # работа: совместная
            x = rng.randrange(2, 9)
            y = rng.choice([t for t in range(2, 9) if t != x])
            num, den = x + y, x * y
            from math import gcd
            g = gcd(num, den)
            q = f"Первая труба наполняет бассейн за {x} часов, вторая — за {y} часов. За сколько часов наполнят бассейн обе трубы вместе?"
            if den % num == 0:
                s = f"За час вместе: 1/{x} + 1/{y} = ({y}+{x})/{den} = {num}/{den} бассейна. Весь бассейн: {den}/{num} = <<{den}/{num}={den//num}>>{den//num} часов. #### {den//num}"
            else:
                s = f"За час вместе: 1/{x} + 1/{y} = {num}/{den} бассейна ({num}/{g} из {den//g} частей). Время: {den}/{num} = <<{den}/{num}={den/num:.2f}>>{den/num:.2f} часов. #### {den/num:.2f}"
        em.emit(1, [STATE[1] + q, s], {"src": "ru_math_syn", "q": q[:100]})
        made += 1
        if made % 200000 == 0:
            print(f"  синтетика: {made}", flush=True)
    print(f"P1-RU-syn: {made} трасс", flush=True)

# ---------- ПОЛОСА 2: эпистемические трассы (wiki, как в v2 + Entity Swapping) ----------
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
    m = re.search(r"(1[5-9]\d{2}|20[0-2]\d)\s*г(?:ода|оду)?\.?|\d+[\d\.]*\s*(?:%|тыс\.?|млн|км|лет)?|[А-ЯЁ][а-яё]{2,}(?:-[А-ЯЁ][а-яё]+)?", sent)
    if not m: return None, None
    ans = m.group(0).strip()
    q = sent[:m.start()] + "[ ... ]" + sent[m.end():]
    return q, ans

RE_YEAR = re.compile(r"^(1[5-9]\d{2}|20[0-2]\d)$")
def swap_entity(ans):
    """Entity swapping: подмена значения, чтобы ответ был ТОЛЬКО из чанка."""
    if RE_YEAR.match(ans):
        y = int(ans)
        ny = y + rng.choice([-3, -2, -1, 1, 2, 3, 5])
        if 1400 <= ny <= 2030: return str(ny)
        return None
    if ans.isdigit():
        d = int(ans)
        if d > 3: return str(d + rng.choice([-2, -1, 1, 2, 5]))
        return None
    return None

def gen_chunk_patterns(em, wiki):
    arts = [x for x in wiki if len(x["text"]) > 800]
    done2 = done3 = done4 = swapped = 0
    while (done2 < a.n2 or done3 < a.n3 or done4 < a.n4) and em.n < 10**8:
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
            c_use, ans_use, sw = c, ans, False
            if rng.random() < 0.3:
                new_ans = swap_entity(ans)
                if new_ans:
                    # подменяем значение и в чанке, и в ответе: ответ верен ТОЛЬКО по чанку
                    c_use = c.replace(ans, new_ans, 1)
                    if c_use != c:
                        ans_use, sw = new_ans, True
            pieces = [STATE[2] + f"Восстановите факт: {q}",
                      [FETCH] + enc(ans_use) + [FETCH_E],
                      [MEMORY] + enc(c_use) + [MEMORY_E],
                      f"Ответ: {ans_use}."]
            em.emit(2, pieces, {"src": "wiki", "q": q[:100], "a": ans_use, "swap": sw})
            done2 += 1
            swapped += int(sw)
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
    print(f"чанковые: P2={done2} (swap {swapped}) P3={done3} P4={done4}", flush=True)

# ---------- ПОЛОСА 3: литература (либрусек) ----------
def gen_p5(em):
    path = f"{T3}/data/corpus/zzz4_librusec.txt"
    buf = []
    made = 0
    CTX, CONT, STEP = 170, 110, a.lit_step
    NEED = CTX + CONT + 100
    with open(path, encoding="utf-8", errors="ignore") as f:
        for line in f:
            w = line.split()
            if not w:
                continue
            buf.extend(w)
            if len(buf) >= NEED:
                i = rng.randrange(0, len(buf) - CTX - CONT)
                ctx = " ".join(buf[i:i + CTX])
                cont = " ".join(buf[i + CTX:i + CTX + CONT])
                if len(ctx) > 400 and len(cont) > 200 and cyr_frac(ctx) > 0.5:
                    em.emit(5, [STATE[5] + "Продолжите текст.\n" + ctx, cont],
                            {"src": "librusec", "q": ctx[:100]})
                    made += 1
                    if made >= a.n5:
                        print(f"P5: {made} трасс", flush=True)
                        return
                del buf[:STEP]
    print(f"P5: {made} трасс (файл кончился)", flush=True)

# ---------- ПОЛОСА 4: диалоги (gm) ----------
def gen_p6(em):
    path = f"{T3}/data/corpus/zzz6_gm.txt"
    turns = []
    role = None
    buf_text = []
    made = 0
    def flush_dialog():
        nonlocal turns, made
        if len(turns) >= 2:
            body = "\n".join(f"{'Пользователь' if r == 'user' else 'Ассистент'}: {t}" for r, t in turns)
            if 200 < len(body) < 9000 and made < a.n6:
                em.emit(6, [STATE[6] + body], {"src": "gm_dialog", "q": turns[0][1][:100]})
                made += 1
        turns = []
    for line in open(path, encoding="utf-8", errors="ignore"):
        line = line.rstrip("\n")
        m = re.match(r"^== (user|assistant) ==$", line.strip())
        if m:
            if role and buf_text:
                turns.append((role, " ".join(buf_text).strip()))
            role = m.group(1)
            buf_text = []
        elif line.strip() and role:
            buf_text.append(line.strip())
        if not line.strip() and role and buf_text:
            turns.append((role, " ".join(buf_text).strip()))
            role, buf_text = None, []
            if len(turns) >= 8:
                flush_dialog()
    flush_dialog()
    print(f"P6: {made} трасс", flush=True)

em = Emitter()

# ---------- ДОБИВКА 30.11: новые источники (заказчик) ----------
def gen_p1_orca_ru(em):
    import pyarrow.parquet as pq
    if not a.n_orca: return
    made = 0
    for f in sorted(glob.glob(f"{T3}/data/hf/d0rj__orca-math-word-problems-200k-ru/**/*.parquet", recursive=True)):
        if made >= a.n_orca: break
        for r in pq.read_table(f, columns=["question", "answer"]).to_pylist():
            if made >= a.n_orca: break
            q, s = (r.get("question") or "").strip(), (r.get("answer") or "").strip()
            if len(q) < 30 or len(s) < 60 or cyr_frac(q) < 0.5: continue
            if len(enc(q)) + len(enc(s)) > 1200: continue
            em.emit(1, [STATE[1] + q, s], {"src": "orca_math_ru", "q": q[:100]})
            made += 1
    print(f"P1-RU orca: {made} трасс", flush=True)

def gen_p1_omr(em):
    import pyarrow.parquet as pq
    if not a.n_omr: return
    made = 0
    for f in sorted(glob.glob(f"{T3}/data/hf/nvidia__OpenMathReasoning/**/*.parquet", recursive=True)):
        if made >= a.n_omr: break
        try:
            rows = pq.read_table(f).to_pylist()
        except Exception:
            continue
        for r in rows:
            if made >= a.n_omr: break
            q = (r.get("problem") or r.get("question") or "").strip()
            s = (r.get("generated_solution") or r.get("solution") or r.get("cot") or "").strip()
            s = s.replace("<think>", "").replace("</think>", "").strip()
            if len(q) < 30 or len(s) < 60: continue
            if len(enc(q)) + len(enc(s)) > 3000: continue
            em.emit(1, [STATE[1] + q, s], {"src": "openmathreasoning", "q": q[:100]})
            made += 1
    print(f"P1 EN OpenMathReasoning: {made} трасс", flush=True)

def gen_p6_turbo(em):
    if not a.n6b: return
    made = 0
    # ru_turbo_alpaca: инструктивный альпака-формат
    try:
        import zstandard as zstd
        p = f"{T3}/data/hf/IlyaGusev__ru_turbo_alpaca/ru_turbo_alpaca.jsonl.zst"
        with open(p, 'rb') as fh:
            raw = zstd.ZstdDecompressor().decompress(fh.read(), max_output_size=512*1024*1024)
            for line in raw.decode('utf-8', 'ignore').splitlines():
                if made >= a.n6b: break
                try: r = json.loads(line)
                except Exception: continue
                ins = (r.get("instruction") or "").strip()
                inp = (r.get("input") or "").strip()
                out = (r.get("output") or "").strip()
                q = ins + (("\n" + inp) if inp else "")
                if len(q) < 20 or len(out) < 40 or cyr_frac(q + out) < 0.5: continue
                body = f"Пользователь: {q}\nАссистент: {out}"
                em.emit(6, [STATE[6] + body], {"src": "turbo_alpaca", "q": q[:100]})
                made += 1
    except Exception as e:
        print(f"turbo_alpaca: пропуск ({e})", flush=True)
    # ru_sharegpt_cleaned: conversations-формат
    try:
        p = f"{T3}/data/hf/IlyaGusev__ru_sharegpt_cleaned/ru_sharegpt_cleaned.jsonl"
        with open(p, encoding='utf-8', errors='ignore') as fh:
            for line in fh:
                if made >= a.n6b: break
                try: r = json.loads(line)
                except Exception: continue
                msgs = r.get("conversations") or r.get("messages") or []
                if len(msgs) < 2: continue
                parts = []
                ok = True
                for m in msgs[:6]:
                    role = m.get("from") or m.get("role") or ""
                    txt = (m.get("value") or m.get("content") or "").strip()
                    if not txt or len(txt) > 8000: ok = False; break
                    who = "Пользователь" if role.lower() in ("user","human") else "Ассистент"
                    parts.append(f"{who}: {txt}")
                if not ok or len(parts) < 2: continue
                body = "\n".join(parts)
                if cyr_frac(body) < 0.5: continue
                em.emit(6, [STATE[6] + body], {"src": "sharegpt_ru", "q": parts[0][:100]})
                made += 1
    except Exception as e:
        print(f"sharegpt: пропуск ({e})", flush=True)
    print(f"P6 turbo/sharegpt: {made} трасс", flush=True)

def gen_p2_grounded(em):
    import pyarrow.parquet as pq
    if not a.n_ground: return
    made = 0
    for f in sorted(glob.glob(f"{T3}/data/hf/Vikhrmodels__Grounded-RAG-RU-v2/**/*.parquet", recursive=True)):
        if made >= a.n_ground: break
        for r in pq.read_table(f).to_pylist():
            if made >= a.n_ground: break
            conv = r.get("conversation") or []
            if len(conv) < 3: continue
            sys_txt = (conv[0].get("content") or "")
            q = (conv[1].get("content") or "").strip()
            ans = (conv[2].get("content") or "").strip()
            if len(q) < 20 or len(ans) < 40: continue
            # документы из системного сообщения: берём тело после инструкции
            docs = sys_txt
            low = sys_txt.lower()
            for marker in ("documents:", "документ", "контекст"):
                i = low.find(marker)
                if i >= 0:
                    docs = sys_txt[i + len(marker):].strip(" :\n")
                    break
            docs = docs.strip()
            if len(docs) < 100 or len(enc(docs)) > 900: continue
            # оракул-запрос: первая фраза ответа (как в wiki P2)
            qfetch = ans.split(".")[0][:120]
            pieces = [STATE[2] + f"Восстановите факт: {q}",
                      [FETCH] + enc(qfetch) + [FETCH_E],
                      [MEMORY] + enc(docs) + [MEMORY_E],
                      f"Ответ: {ans}"]
            em.emit(2, pieces, {"src": "grounded_rag", "q": q[:100]})
            made += 1
    print(f"P2 Grounded-RAG: {made} трасс", flush=True)
print("П1 логика EN (numina):", flush=True);      gen_p1(em)
print("П1 логика RU (ru_reason):", flush=True);   gen_p1_ru(em)
print("П1 логика RU (реальные датасеты):", flush=True); gen_p1_ru_real(em)
print("П1 логика RU (синтетика):", flush=True);   gen_p1_syn(em)
print("П2-П4 трассы:", flush=True);               gen_chunk_patterns(em, load_wiki())
print("П5 литература:", flush=True);              gen_p5(em)
print("П6 диалоги:", flush=True);                 gen_p6(em)

def gen_p1_mccme(em):
    if not a.n_mccme: return
    import re
    p = f"{T3}/data/corpus/zzz8_mccme.txt"
    try:
        text = open(p, encoding="utf-8", errors="ignore").read()
    except FileNotFoundError:
        print("МЦНМО: zzz8_mccme.txt нет — пропуск", flush=True)
        return
    ARTIFACTS = ("/greaterorequalslant", "/lessorequalslant", "⁄", "˛", "P i=", "P j=")
    made = 0
    # блоки вида "N.M. текст ..." до следующего маркера
    blocks = re.split(r"(?=\n\s*\d{1,2}\.\d{1,3}\.\s)", text)
    rng.shuffle(blocks)
    for b in blocks:
        if made >= a.n_mccme: break
        b = b.strip()
        if len(b) < 250 or len(b) > 3200: continue
        if cyr_frac(b) < 0.6: continue
        if sum(b.count(x) for x in ARTIFACTS) > 1: continue
        # отрезаем хвост оглавлений/указателей
        if "Оглавление" in b[:60] or "Указатель" in b[:60]: continue
        q_end = b.find(".", 20)
        q = b[:q_end + 1].strip() if q_end > 20 else b[:120]
        em.emit(1, [STATE[1] + b], {"src": "mccme", "q": q[:100]})
        made += 1
    print(f"P1-RU МЦНМО: {made} трасс", flush=True)

print("П1-RU orca (добивка):", flush=True);         gen_p1_orca_ru(em)
print("П1 EN OpenMathReasoning (добивка):", flush=True); gen_p1_omr(em)
print("П6 turbo/sharegpt (добивка):", flush=True);  gen_p6_turbo(em)
print("П2 Grounded-RAG (добивка):", flush=True);    gen_p2_grounded(em)

def gen_p5b_classics(em):
    if not a.n5b: return
    path = f"{T3}/data/corpus/zzz2_ru_classics.txt"
    buf = []
    made = 0
    CTX, CONT, STEP = 170, 110, a.lit_step
    NEED = CTX + CONT + 100
    try:
        f = open(path, encoding="utf-8", errors="ignore")
    except FileNotFoundError:
        print("ru_classics: файла нет — пропуск", flush=True)
        return
    with f:
        for line in f:
            w = line.split()
            if not w: continue
            buf.extend(w)
            if len(buf) >= NEED:
                i = rng.randrange(0, len(buf) - CTX - CONT)
                ctx = " ".join(buf[i:i + CTX]); cont = " ".join(buf[i + CTX:i + CTX + CONT])
                if len(ctx) > 400 and len(cont) > 200 and cyr_frac(ctx) > 0.5:
                    em.emit(5, [STATE[5] + "Продолжите текст.\n" + ctx, cont],
                            {"src": "ru_classics", "q": ctx[:100]})
                    made += 1
                    if made >= a.n5b: break
                del buf[:STEP]
    print(f"P5 ru_classics: {made} трасс", flush=True)

print("П1-RU МЦНМО (добивка):", flush=True);      gen_p1_mccme(em)
print("P5 ru_classics (добивка):", flush=True);     gen_p5b_classics(em)
em.ids.close(); em.sizes.close(); em.meta.close()
print(f"ГОТОВО: {em.n} трасс, {em.tok_total/1e9:.2f} млрд токенов -> {a.out}, {time.time()-T00:.0f}с", flush=True)
