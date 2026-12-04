#!/usr/bin/env python3
# export_registry_cpp.py — deltas/registry.json -> registry.bin для тритон-сервера (guided-поиск доменов).
# Формат: "T3RG01", u32 n_domains, per domain:
#   u32 name_len + name | u32 cap_len + capsule_path (.npz -> .t3cap) | u32 n_terms + terms blob (NUL-sep)
# Термы карточки = tokens(name+desc) + terms + vocab (как domains.py::_corpus).
# Фильтр 30.11 (решение заказчика): стоп-слова + IDF-отсечка — в vocab карточки остаются
# только якорные термины домена; общеязыковой фон ("дела", "срок", "год") не перехватывает роутер.
import json, os, re, struct, sys

WORD = re.compile(r"[а-яА-Яa-zA-Z0-9ёЁ]+")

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

# якоря не режем никогда: номера актов, даты, идентификаторы
ANCHOR = re.compile(r"\d")

def card_tokens(card):
    toks = set()
    for t in WORD.findall((card.get("name", "") + " " + card.get("desc", "")).lower()):
        if len(t) >= 2:
            toks.add(t)
    for src in (card.get("terms", []), card.get("vocab", [])):
        for t in WORD.findall(str(src).lower()):
            if len(t) >= 2:
                toks.add(t)
    return toks

def main(reg_path, out_path):
    reg = json.load(open(reg_path))
    cards = {did: card_tokens(c) for did, c in reg.items()}
    N = len(cards)
    # глобальный DF по карточкам: терм везде — общеязыковой фон, не маркер домена
    df = {}
    for toks in cards.values():
        for t in toks:
            df[t] = df.get(t, 0) + 1
    def idf(t):
        return (1.0 + (N - df[t] + 0.5) / (df[t] + 0.5)) ** 0.5 - 1.0  # log-независимая мера: 0..~1
    def keep(t):
        if t in STOP and not ANCHOR.search(t):
            return False
        if ANCHOR.search(t):
            return True                       # номера/даты/ид — всегда якоря
        return df.get(t, 0) <= max(1, N // 2)  # терм не в половине+ карточек
    with open(out_path, "wb") as f:
        f.write(b"T3RG01")
        f.write(struct.pack("<I", len(reg)))
        for did, card in reg.items():
            toks = sorted(t for t in cards[did] if keep(t))
            delta = card.get("delta", "")
            cap = delta[:-4] + ".t3cap" if delta.endswith(".npz") else delta + ".t3cap"
            nb = did.encode(); cb = cap.encode()
            blob = "\x00".join(toks).encode()
            f.write(struct.pack("<I", len(nb))); f.write(nb)
            f.write(struct.pack("<I", len(cb))); f.write(cb)
            f.write(struct.pack("<II", len(toks), len(blob))); f.write(blob)
    print(f"registry.bin: {len(reg)} доменов -> {out_path}")

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
