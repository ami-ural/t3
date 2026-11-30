#!/usr/bin/env python3
# mccme_extract.py — PDF-библиотека МЦНМО -> текст (data/corpus/zzz8_mccme.txt).
# Извлечение по главам: страницы сливаем, формулы/переносы остаются как есть (сырец под трассы).
import glob, os, sys
from pypdf import PdfReader

SRC = sorted(glob.glob("/Users/roman/проекты/t3/data/mccme/*.pdf"))
OUT = "/Users/roman/проекты/t3/data/corpus/zzz8_mccme.txt"
TMP = OUT + ".part"

def main():
    done = 0
    with open(TMP, "w", encoding="utf-8") as out:
        for p in SRC:
            name = os.path.basename(p)
            try:
                r = PdfReader(p)
                parts = []
                for pg in r.pages:
                    try:
                        parts.append(pg.extract_text() or "")
                    except Exception:
                        parts.append("")
                text = "\n".join(parts)
                if len(text) < 2000:
                    print(f"skip {name} (мало текста {len(text)})", flush=True)
                    continue
                out.write(f"\n\n=== {name} ===\n\n")
                out.write(text)
                done += 1
                print(f"ok {name}: {len(text)} знаков", flush=True)
            except Exception as e:
                print(f"FAIL {name}: {e}", flush=True)
    os.replace(TMP, OUT)
    print(f"ГОТОВО: {done} книг -> {OUT}", flush=True)

if __name__ == "__main__":
    main()
