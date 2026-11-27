#!/usr/bin/env python3
"""law_traces.py — цепной синтез по НПА: акт A ссылается на акт B (ref nd в тексте) ->
вопрос, требующий ОБА: fetch(A), fetch(B), склейка. Формат traces_v2, APPEND к файлам.
Вопрос строится из предложения A, содержащего ссылку; ответ = суть A + норма из B."""
import glob, json, os, re, html, time
import numpy as np
from tokenizers import Tokenizer

T3 = os.path.expanduser("~/проекты/t3")
SRC = f"{T3}/data/rulaw/unpacked/corpus_xml_full"
OUT = f"{T3}/data/traces_v2"
LIMIT = int(os.environ.get("LAW_SCAN", "80000"))
TARGET = int(os.environ.get("LAW_N", "40000"))

tok = Tokenizer.from_file(f"{T3}/tokenizers/bpe_117k/tokenizer.json")
FETCH, FETCH_E, MEMORY, MEMORY_E, SEP = 3, 4, 5, 6, 7
def enc(s): return tok.encode(s, add_special_tokens=False).ids
STATE = "[ст: тип=факт; опора=диск; риск=сред] "

REF = re.compile(r"ref\s+nd=&quot;(\d+)&quot;")            # в сыром XML (экранировано)
REF_PLACE = re.compile(r"\[норма\s+(\d+):")                  # плейсхолдер после text_of
RE_FACT = re.compile(r"(стать[яеёий]\s+\d+|\d+\s*г\.|№\s*\d+|пункт|процент|размер|срок)")
def text_of(path):
    raw = open(path, encoding="utf-8", errors="ignore").read()
    m = re.search(r"<textIPS>(.*?)</textIPS>", raw, re.S)
    t = html.unescape(m.group(1) if m else raw)
    # ref-разметку НЕ резать как тег: превратить в плейсхолдер с ID и меткой
    t = re.sub(r"<ref\s+nd=[\"'](\d+)[\"']>(.*?)</ref>", r"[норма \1: \2]", t, flags=re.S)
    t = re.sub(r"<[^>]+>", " ", t)
    return re.sub(r"[ \t]+", " ", t).strip()

def ref_sentence(t):
    """предложение с плейсхолдером [норма ID: метка] внутри"""
    for s in re.split(r"(?<=[.!?])\s+", t):
        s = s.strip()
        if 60 < len(s) < 340 and REF_PLACE.search(s) and RE_FACT.search(s):
            return s
    return None

def clean_q(s):
    s = re.sub(r"\[норма\s+\d+:[^\]]*\]", "[ норма из другого акта ]", s)
    return re.sub(r"\s+", " ", s).strip()

files = sorted(glob.glob(f"{SRC}/*.xml"))[:LIMIT]
print(f"сканирую {len(files)} актов...", flush=True)
t0 = time.time()
meta_lines = open(f"{OUT}/traces.meta.jsonl").readlines()
tid0 = len(meta_lines)
ids_f = open(f"{OUT}/traces.ids", "ab")
sizes_f = open(f"{OUT}/traces.sizes", "ab")
meta_f = open(f"{OUT}/traces.meta.jsonl", "a")
kept, tid = 0, tid0

for i, f in enumerate(files):
    if kept >= TARGET: break
    aid = os.path.basename(f)[:-4]
    try:
        refs = set(REF.findall(open(f, encoding="utf-8", errors="ignore").read()))
    except Exception:
        continue
    refs = [r for r in refs if r != aid and os.path.exists(f"{SRC}/{r}.xml")][:2]
    if not refs: continue
    try:
        ta = text_of(f)
    except Exception:
        continue
    sent_a = ref_sentence(ta)
    if not sent_a: continue
    sent_a_clean = clean_q(sent_a)
    if len(sent_a_clean) < 40: continue
    for bid in refs:
        try:
            tb = text_of(f"{SRC}/{bid}.xml")
        except Exception:
            continue
        sent_b = None
        for s in re.split(r"(?<=[.!?])\s+", tb):
            s = s.strip()
            if 60 < len(s) < 320 and RE_FACT.search(s):
                sent_b = s; break
        if not sent_b: continue
        # даты для provenance-строк
        ya = re.search(r"(19|20)\d{2}", ta); yb = re.search(r"(19|20)\d{2}", tb)
        qa = f"Акт {aid}" + (f" ({ya.group(0)})" if ya else "") + " отсылает к другому акту. "
        qb = f"Норма из акта {bid}" + (f" ({yb.group(0)})" if yb else "")
        pieces = [
            STATE + qa + "Вопрос: " + sent_a_clean,
            [FETCH] + enc(f"акт {aid}") + [FETCH_E],
            [MEMORY] + enc(ta[:900]) + [MEMORY_E],
            [FETCH] + enc(f"акт {bid} норма") + [FETCH_E],
            [MEMORY] + enc(tb[:900]) + [MEMORY_E],
            f"Сопоставление: согласно акту {aid}, {sent_a_clean[:180]} Применяемая норма (акт {bid}): {sent_b[:220]}",
        ]
        stream = []
        for pc in pieces:
            stream += enc(pc) if isinstance(pc, str) else pc
            stream.append(SEP)
        arr = np.asarray(stream, dtype=np.uint32)
        ids_f.write(arr.tobytes()); sizes_f.write(np.int32(arr.size).tobytes())
        meta_f.write(json.dumps({"tid": tid, "pattern": 3, "src": "law_chain",
                                 "a": aid, "b": bid, "q": sent_a_clean[:120]}, ensure_ascii=False) + "\n")
        tid += 1; kept += 1
    if i % 5000 == 0 and i:
        print(f"  {i} актов, трасс {kept}, {time.time()-t0:.0f}с", flush=True)
ids_f.close(); sizes_f.close(); meta_f.close()
print(f"ГОТОВО: +{kept} юр-трасс цепного синтеза (всего в полосе {tid0 + kept}), {time.time()-t0:.0f}с", flush=True)
