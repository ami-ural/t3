#!/usr/bin/env python3
"""human_dialog_v0.py — человеко-корпус v0: добыча философско-диалоговых блоков
из ЛОКАЛЬНЫХ источников (librusec zzz4) по маркерам сократического диалога.
Полнота не гарантируется (нет жанровой разметки) — v0-сырец для фазы Б3;
уточнение — после докачки ru-philosophy (зеркало душит, ждём VPN)."""
import json, re, hashlib, os, random

T3 = "/Users/roman/проекты/t3"
SRC = f"{T3}/data/corpus/zzz4_librusec.txt"
OUT = f"{T3}/data/corpus_add/human_dialog_v0.jsonl"
CAP = 60_000_000  # байт выхода

MARKERS = re.compile(
    r"(Сократ|Платон|Аристотель|диалог|беседа о|спросил[аи]?\s|отвечал[аи]?\s|"
    r"—\s*[А-Я][а-я]+\s*—|душ[аеи]|совесть|добродетел|свобод[аеы] воли|смысл жизни|"
    r"познай сам|самопознани|экзистенц|бытие|истина|добро и зло|нравствен)",
    re.I)
FANTASY = re.compile(r"(маги[яюч]|эльф|дракон|орк|гоблин|заклина|зелье|волшебн|"
                     r"фэнтези|колдун|ведьмак|тролль|единорог)", re.I)
NEG = re.compile(r"(http|www\.|©|ISBN|оглавление|глава \d|телефон|заказать|скидк)", re.I)
def norm(s): return re.sub(r"\W+", " ", s.lower())[:256]

seen, out_b, n_in, n_kept = set(), 0, 0, 0
random.seed(5)
with open(SRC, encoding="utf-8", errors="ignore") as f, open(OUT, "w", encoding="utf-8") as out:
    block = []
    for line in f:
        if line.strip():
            block.append(line)
            continue
        if not block: continue
        n_in += 1
        if n_in % 7:  # прореживание 1/7 для скорости на v0
            block = []; continue
        txt = " ".join(x.strip() for x in block)
        block = []
        if len(txt) < 400 or len(txt) > 20000: continue
        if not MARKERS.search(txt): continue
        if FANTASY.search(txt[:1200]): continue
        if NEG.search(txt[:500]): continue
        h = hashlib.md5(norm(txt).encode()).hexdigest()
        if h in seen: continue
        seen.add(h)
        out.write(json.dumps({"text": txt, "src": "librusec_human_v0"}, ensure_ascii=False) + "\n")
        out_b += len(txt); n_kept += 1
        if out_b > CAP: break
print(f"просмотрено блоков: {n_in} (прореж. 1/7), взято: {n_kept}, объём: {out_b/1e6:.0f} МБ -> {OUT}")
