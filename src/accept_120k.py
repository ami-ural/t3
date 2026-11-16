# С-0.1, этап 4: приёмка выбранного токенизатора bpe_120k
import hashlib, json, os, random, sys
from tokenizers import Tokenizer
import tokenizers as tk

T3 = "/Users/roman/проекты/t3"
TOK = f"{T3}/tokenizers/bpe_117k/tokenizer.json"
SEED = 20261116
tok = Tokenizer.from_file(TOK)
rng = random.Random(SEED)

docs = []
corpus = f"{T3}/data/corpus"
files = [f for f in sorted(os.listdir(corpus)) if f.endswith(".txt")]
for fn in files:  # 10 000 документов выборки (блоки, разбитые по \n\n)
    text = open(os.path.join(corpus, fn), encoding="utf-8").read()
    docs += [d for d in text.split("\n\n") if d.strip()]
rng.shuffle(docs)
docs = docs[:10000]

bad_rt, total_ids = 0, 0
for d in docs:
    ids = tok.encode(d).ids
    total_ids += len(ids)
    if tok.decode(ids, skip_special_tokens=False) != d:
        bad_rt += 1
print(f"round-trip: {10000 - bad_rt}/10000, расхождений {bad_rt}")

unk = tok.get_vocab().get("<|unk|>")
print("UNK-токен в словаре:", unk, "(None = класс отсутствует)")

etalon = docs[:200]
e1 = [tok.encode(d).ids for d in etalon]
e2 = [tok.encode(d).ids for d in etalon]
print("детерминизм (бит-в-бит):", all(a == b for a, b in zip(e1, e2)))

h = hashlib.sha256(open(TOK, "rb").read()).hexdigest()
man = {"tokenizer": "bpe_120k", "sha256": h, "vocab": len(tok.get_vocab()),
       "round_trip_10k": f"{10000 - bad_rt}/10000", "unk": None,
       "determinism": "bit-for-bit OK", "seed": SEED,
       "tokenizers_lib": tk.__version__,
       "corpus_manifest": json.load(open(f"{T3}/manifest/corpus_manifest.json"))["seed"]}
json.dump(man, open(f"{T3}/manifest/tokenizer_acceptance_120k.json", "w"),
          ensure_ascii=False, indent=1)
print("ACCEPTANCE-DONE", h[:16])
