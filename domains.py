#!/usr/bin/env python3
# domains.py — реестр доменов дельт (п.48/49): карточки, авто-экстрактор сущностей, поиск.
# Прод-бандл: ствол + deltas/*.npz + deltas/registry.json. Тексты — build-time, не шипятся.
#
# Карточка домена (registry.json):
#   id, name, desc, src, docs, tokens, delta, version, created, layers, rank, base_step, terms
# Поиск: python domains.py --query "приказ 417-ПР" [--topk 3]
import argparse, json, math, os, re, time
import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
# Реестр: T3_REGISTRY (data-dir пользователя) > рядом с domains.py (бандл/dev).
REG = os.environ.get("T3_REGISTRY", f"{BASE}/deltas/registry.json")

WORD = re.compile(r"[а-яА-Яa-zA-Z0-9ёЁ]+")
# сущности-якоря: номера документов (417-ПР, 105 УК РФ), имена, даты, код-идентификаторы
ENT = re.compile(r"[«\"]([^«»\"]{2,60})[»\"]"                    # «...»
                 r"|№\s*[\d]+[-–][А-ЯA-ZРФ]+"                     # № 417-ПР
                 r"|ст\.?\s*\d+[\s\d]*[А-ЯA-Z]*"                # ст. 105 УК
                 r"|[А-ЯЁ][а-яё]+(?:\s[А-ЯЁ][а-яё]+){1,3}"      # Имена Примерные
                 r"|[a-z_][a-z0-9_]*\("                          # вызов функции
                 r"|\d{1,2}\s+(?:января|февраля|марта|апреля|мая|июня|июля|августа|сентября|октября|ноября|декабря)\s+\d{4}")

STOP = set("""и в во не что он на я с со как а то все она так его но да ты к у же вы за бы по
мне еще нет о из ему теперь когда даже ну вдруг ли если уже или ни быть был него до вас нибудь
опять уж вам ведь там потом себя ничего ей может они тут где есть надо ней для мы тебя их
чем сам была вон кто да этот потому этого какой совсем ним здесь этом один почти мой тем
чтобы нее сейчас были куда зачем всех никогда сегодня можно при наконец два об другой хоть
после над больше тот через эти нас про всего них какая много разве тогда будь чего причем
эта оба кроме туда этот потом она сами сих четыре свой туда этих дальше которых мимо кругом
оно сюда между тобой кем вдоль всем сразу теперь же куда нельзя кстати времени примеру
""".split())

def tokens(s):
    return [w for w in WORD.findall(s.lower()) if w not in STOP and len(w) > 2]

def entities(text, cap=40):
    """Якоря из текста: номера актов, имена, даты, идентификаторы. Для карточки домена."""
    out, seen = [], set()
    for m in ENT.finditer(text[:20000]):
        e = m.group(0).strip("«»\" ")
        if 2 < len(e) < 60 and e.lower() not in seen:
            seen.add(e.lower()); out.append(e)
        if len(out) >= cap:
            break
    return out

def card_terms(text, cap_ent=40, cap_terms=80):
    """Карточка домена = сущности-якоря + характерный словарь домена.
    Словарь закрывает обобщённые запросы ('срок рассмотрения') без якоря-документа."""
    ent = entities(text, cap_ent)
    freq = {}
    for w in tokens(text[:60000]):
        freq[w] = freq.get(w, 0) + 1
    top = [w for w, _ in sorted(freq.items(), key=lambda x: -x[1])[:cap_terms]]
    return ent, top

def load():
    return json.load(open(REG)) if os.path.exists(REG) else {}

def save(reg):
    os.makedirs(os.path.dirname(REG), exist_ok=True)
    json.dump(reg, open(REG, "w"), ensure_ascii=False, indent=1)

def add_card(reg, card):
    card.setdefault("id", card["name"])
    card["created"] = time.strftime("%F %T")
    old = reg.get(card["id"])
    card["version"] = (old.get("version", 0) + 1) if old else 1
    reg[card["id"]] = card
    return card

# ---------- BM25 по карточкам (термины + имя + описание) ----------
STOP = set("""и в во не что он на я с со как а то все она так его но да ты к у же вы за бы по
только ее мне было вот от меня еще нет о из ему теперь когда даже ну вдруг ли если уже или ни
быть был него до вас нибудь опять уж вам ведь там потом себя ничего ей может они тут где есть
надо ней для мы тебя их чем была сам чтоб без будто чего раз тоже себе под будет ж тогда кто
этот того потому этого какой совсем ним здесь этом один почти мой тем чтобы нее сейчас были
куда зачем всех никогда сегодня можно при наконец два об другой хоть после над больше тот через
эти нас про всего них какая много разве которую этого часто еще давай где же сколько там
год года году лет время работа работы срок сроки дело дела деле статья статьи пункт пункта
настоящего настоящий также который которые которые-либо лицо лицом качестве порядке порядок
соответствии соответствовать согласно""".split())
ANCHOR = re.compile(r"\d")

def _corpus(reg):
    # фильтр 30.11 (как export_registry_cpp.py): стоп-слова и фоновые термы (в половине+ карточек)
    # вырезаем; остаются якоря домена. Якоря (номера/даты с цифрами) не режем никогда.
    ids, docs = [], []
    raw = []
    for did, c in reg.items():
        ids.append(did)
        tset = set(tokens(c.get("name", "") + " " + c.get("desc", "")) +
                   [t.lower() for t in c.get("terms", [])] + c.get("vocab", []))
        raw.append(set(tset))
    N = len(raw)
    df = {}
    for tset in raw:
        for t in tset:
            df[t] = df.get(t, 0) + 1
    for tset in raw:
        docs.append(sorted(t for t in tset
                           if (t not in STOP or ANCHOR.search(t)) and (ANCHOR.search(t) or df.get(t, 0) <= max(1, N // 2))))
    return ids, docs

def search(reg, query, topk=3):
    ids, docs = _corpus(reg)
    if not ids:
        return []
    q = tokens(query)
    N = len(docs)
    df = {}
    for d in docs:
        for t in set(d):
            df[t] = df.get(t, 0) + 1
    avg = sum(len(d) for d in docs) / N
    scores = []
    for did, d in zip(ids, docs):
        tf = {}
        for t in d:
            tf[t] = tf.get(t, 0) + 1
        s = 0.0
        for t in q:
            if t not in tf:
                continue
            idf = math.log(1 + (N - df[t] + 0.5) / (df[t] + 0.5))
            s += idf * tf[t] * 2.2 / (tf[t] + 1.2 * (1 - 0.75 + 0.75 * len(d) / avg))
        scores.append((s, did))
    scores.sort(key=lambda x: -x[0])
    return [(did, s, reg[did].get("delta")) for s, did in scores[:topk] if s > 0]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--query", default=None)
    ap.add_argument("--topk", type=int, default=3)
    a = ap.parse_args()
    reg = load()
    print(f"доменов в реестре: {len(reg)}")
    if a.query:
        for did, s, dpath in search(reg, a.query, a.topk):
            print(f"  {s:6.2f}  {did}  -> {dpath}")
