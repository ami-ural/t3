#!/usr/bin/env python3
"""С-0.1, этап 3: парный замер fertility (токенов/слово, токенов/КБ).
Методика — как замер 11.11. Held-out: ХВОСТЫ файлов (обучение читало с начала);
малые корпуса стадии 1 были поглощены целиком -> регистровая ось RU строится
прокси-эвристиками на хвосте fw2_ru (честно помечено в отчёте). Qwen не меряем
(исключён заказчиком). Кандидаты: свой BPE 65K/100K/130K + AliceAI-Foundation."""
import json, os, random
import sentencepiece as spm
from tokenizers import Tokenizer

SEED = 20261116
T3 = "/Users/roman/проекты/t3"
TM = "/Users/roman/проекты/t-mini"

def tail_slice(path, nbytes):
    with open(path, "rb") as f:
        f.seek(0, 2)
        sz = f.tell()
        f.seek(max(0, sz - nbytes))
        return f.read().decode("utf-8", "ignore")

def words(t):
    return len(t.split())

def tok_kb(enc, t):
    return len(enc) / (len(t.encode("utf-8")) / 1024)

CANDIDATES = {
    "bpe_65k":  f"{T3}/tokenizers/bpe_64k/tokenizer.json",
    "bpe_100k": f"{T3}/tokenizers/bpe_97k/tokenizer.json",
    "bpe_130k": f"{T3}/tokenizers/bpe_126k/tokenizer.json",
    "bpe_120k": f"{T3}/tokenizers/bpe_117k/tokenizer.json",
}

SLICES = {
    "ru_web":   tail_slice(f"{TM}/data/mix/lang_ru_fineweb2.jsonl", 5 * 1024**2),
    "en_web":   tail_slice(f"{TM}/data/mix/lang_en_fineweb_edu.jsonl", 5 * 1024**2),
    "ru_math":  tail_slice(f"{TM}/data/mix/lang_ru_fineweb2.jsonl", 2 * 1024**2),
    "code":     None,  # ниже: хвост обхода stdlib
}

def code_slice():
    root = "/opt/homebrew/Cellar/python@3.12/3.12.16/Frameworks/Python.framework/Versions/3.12/lib/python3.12"
    files = []
    for dp, _, fns in os.walk(root):
        files += [os.path.join(dp, f) for f in sorted(fns) if f.endswith(".py")]
    files.sort()
    out, got = [], 0
    for p in reversed(files):          # с конца списка = хвост обхода сэмплера
        try:
            t = open(p, encoding="utf-8", errors="ignore").read()
        except Exception:
            continue
        out.append(t)
        got += len(t)
        if got > 3 * 1024**2:
            break
    return "\n".join(out)

SLICES["code"] = code_slice()

own = {k: Tokenizer.from_file(v) for k, v in CANDIDATES.items()}
alice = spm.SentencePieceProcessor(model_file=f"{T3}/tokenizers/aliceai/tokenizer.model")

rows = []
for sname, text in SLICES.items():
    w = max(words(text), 1)
    kb = max(len(text.encode("utf-8")) / 1024, 1)
    for cname, tok in own.items():
        ids = tok.encode(text).ids
        rows.append({"slice": sname, "candidate": cname,
                     "tok_word": round(len(ids) / w, 3),
                     "tok_kb": round(len(ids) / kb, 1)})
    ids = alice.encode(text)
    rows.append({"slice": sname, "candidate": "aliceai",
                 "tok_word": round(len(ids) / w, 3),
                 "tok_kb": round(len(ids) / kb, 1)})

json.dump(rows, open(f"{T3}/manifest/fertility.json", "w"), ensure_ascii=False, indent=1)
print(f"{'срез':10} {'65K':>12} {'100K':>12} {'130K':>12} {'AliceAI':>12}  (ток/слово)")
for s in SLICES:
    r = {x["candidate"]: x for x in rows if x["slice"] == s}
    print(f"{s:10} {r['bpe_65k']['tok_word']:>6} /{r['bpe_65k']['tok_kb']:>5}"
          f" {r['bpe_100k']['tok_word']:>6} /{r['bpe_100k']['tok_kb']:>5}"
          f" {r['bpe_130k']['tok_word']:>6} /{r['bpe_130k']['tok_kb']:>5}"
          f" {r['aliceai']['tok_word']:>6} /{r['aliceai']['tok_kb']:>5}")
print("FERTILITY-DONE")
