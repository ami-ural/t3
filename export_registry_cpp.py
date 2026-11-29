#!/usr/bin/env python3
# export_registry_cpp.py — deltas/registry.json -> registry.bin для тритон-сервера (guided-поиск доменов).
# Формат: "T3RG01", u32 n_domains, per domain:
#   u32 name_len + name | u32 cap_len + capsule_path (.npz -> .t3cap) | u32 n_terms + terms blob (NUL-sep)
# Термы карточки = tokens(name+desc) + terms + vocab (как domains.py::_corpus).
import json, os, re, struct, sys

WORD = re.compile(r"[а-яА-Яa-zA-Z0-9ёЁ]+")

def main(reg_path, out_path):
    reg = json.load(open(reg_path))
    with open(out_path, "wb") as f:
        f.write(b"T3RG01")
        f.write(struct.pack("<I", len(reg)))
        for did, card in reg.items():
            # отсекаем односимвольные слова: "К" из "902-К" матчил предлог "к" запроса и
            # выигрывал у правильного домена по норме BM25 (короче карточка).
            # terms/vocab тоже прогоняем через WORD: строки с пробелами ("№ 417-ПР") иначе
            # ложатся в blob неделимыми и никогда не матчат токены запроса.
            toks = {t for t in WORD.findall((card.get("name", "") + " " + card.get("desc", "")).lower()) if len(t) >= 2}
            for src in (card.get("terms", []), card.get("vocab", [])):
                for t in WORD.findall(str(src).lower()):
                    if len(t) >= 2:
                        toks.add(t)
            delta = card.get("delta", "")
            # delta в registry.json уже содержит относительный путь от корня проекта
            # (напр. "deltas/pr417_v2l.npz") — сервер стартует с cwd=проект, join не нужен:
            # он давал "deltas/deltas/..." и сервер не находил файл.
            cap = delta[:-4] + ".t3cap" if delta.endswith(".npz") else delta + ".t3cap"
            nb = did.encode(); cb = cap.encode()
            blob = "\x00".join(sorted(toks)).encode()
            f.write(struct.pack("<I", len(nb))); f.write(nb)
            f.write(struct.pack("<I", len(cb))); f.write(cb)
            f.write(struct.pack("<II", len(toks), len(blob))); f.write(blob)
    print(f"registry.bin: {len(reg)} доменов -> {out_path}")

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
