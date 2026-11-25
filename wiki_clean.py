#!/usr/bin/env python3
"""Чистка wikitext -> проза. Вход: jsonl {"title","text"} (wiki-30K).
Выход: data/store/ru_wiki_clean.jsonl {"title","text","chars"} — готов к storage-чанкам."""
import json, re, sys

INP = "/Users/roman/Резонанс/data/corpus/wiki_texts.jsonl"
OUT = "/Users/roman/проекты/t3/data/store/ru_wiki_clean.jsonl"

def strip_wikitext(t: str) -> str:
    t = re.sub(r"<!--.*?-->", " ", t, flags=re.S)
    t = re.sub(r"<ref[^>]*?/>", " ", t, flags=re.I)
    t = re.sub(r"<ref[^>]*?>.*?</ref>", " ", t, flags=re.S | re.I)
    t = re.sub(r"\{\{[^{}]*\}\}", " ", t)                      # простые шаблоны
    for _ in range(6):                                         # вложенные шаблоны
        t = re.sub(r"\{\{[^{}]*\}\}", " ", t)
    t = re.sub(r"\{\|.*?\|\}", " ", t, flags=re.S)             # таблицы
    t = re.sub(r"\[\[([^|\]]*\|)?([^\]]+)\]\]", r"\2", t)      # [[a|b]] -> b
    t = re.sub(r"\[https?://[^\s\]]+\s*([^\]]*)\]", r"\1", t)  # внешние ссылки
    t = re.sub(r"<[^>]+>", " ", t)                             # html
    t = re.sub(r"'{2,}", "", t)                                # '''жирный'''
    t = re.sub(r"^\s*[=]+\s*.*?\s*[=]+\s*$", " ", t, flags=re.M)  # ==заголовки==
    t = re.sub(r"(Категория|Файл|Изображение|Image|File):[^\]\|]*", " ", t)
    t = re.sub(r"\n{3,}", "\n\n", t)
    t = re.sub(r"[ \t]{2,}", " ", t)
    return t.strip()

kept = dropped = 0
chars_kept = 0
with open(INP, encoding="utf-8") as f, open(OUT, "w", encoding="utf-8") as out:
    for line in f:
        d = json.loads(line)
        txt = strip_wikitext(d["text"])
        # режем строки-остатки разметки и пустые строки
        lines = [l.strip() for l in txt.split("\n") if len(l.strip()) > 40
                 and not re.search(r"[{}|\[\]<>]{3,}", l)
                 and not re.match(r"^\s*\|", l)              # остатки инфобоксов
                 and not re.match(r"^\s*(Категория|Файл):", l)]
        txt = "\n".join(lines)
        if len(txt) < 300:
            dropped += 1
            continue
        kept += 1
        chars_kept += len(txt)
        out.write(json.dumps({"title": d["title"], "text": txt}, ensure_ascii=False) + "\n")
print(f"статей: {kept} (отброшено {dropped}), чистого текста: {chars_kept/1e6:.0f} МБ символов")
print(f"оценка токенов: ~{chars_kept/4.2/1e6:.0f}M")
