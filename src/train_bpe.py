#!/usr/bin/env python3
"""С-0.1, этап 2: обучение собственного byte-level BPE (три размера, ОДИН тренер).
Спецификация задания:
- byte-level + byte fallback: UNK запрещён как класс (initial_alphabet = байты);
- цифры посимвольно (regex ByteLevel с \\p{N}{1});
- нормализация юникода НЕ применяется (normalizer отсутствует);
- ~256 служебных строк в конце словаря: BOS/EOS/PAD + fetch-протокол
  (<|fetch|>, <|/fetch|>, <|memory|>, <|/memory|>, <|chunk_sep|>) + резерв;
- размеры 65K/100K/130K — кривая fertility; сравнимость: один тренер, один корпус.
Корпус: t3/data/corpus/*.txt (манифест corpus_manifest.json).
Выход: t3/tokenizers/bpe_<size>/tokenizer.json + манифест."""
import json, os, time

from tokenizers import Tokenizer, pre_tokenizers, decoders, models, trainers

BASE = "/Users/roman/проекты/t3"
CORPUS = f"{BASE}/data/corpus"
OUT = f"{BASE}/tokenizers"
SIZES = [65536, 100000, 130000]
N_SPECIALS = 256

SPECIALS = (["<|bos|>", "<|eos|>", "<|pad|>",
             "<|fetch|>", "<|/fetch|>", "<|memory|>", "<|/memory|>",
             "<|chunk_sep|>"] +
            [f"<|reserved_{i}|>" for i in range(N_SPECIALS - 8)])

def corpus_iter():
    for fn in sorted(os.listdir(CORPUS)):
        if fn.endswith(".txt"):
            with open(os.path.join(CORPUS, fn), encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        yield line

def build():
    tok = Tokenizer(models.BPE(unk_token=None))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False,
                                                 use_regex=True)  # цифры по символам
    tok.decoder = decoders.ByteLevel()
    # normalizer НЕ устанавливаем — нормализация запрещена спецификацией
    return tok

man = {"trainer": "HF tokenizers", "version": None, "sizes": {}}
import tokenizers as tk
man["version"] = tk.__version__
os.makedirs(OUT, exist_ok=True)

for size in SIZES:
    t0 = time.time()
    tok = build()
    trainer = trainers.BpeTrainer(
        vocab_size=size,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        special_tokens=SPECIALS,
        show_progress=False,
        min_frequency=2,
    )
    tok.train_from_iterator(corpus_iter(), trainer=trainer)
    d = f"{OUT}/bpe_{size//1024}k"
    os.makedirs(d, exist_ok=True)
    tok.save(f"{d}/tokenizer.json")
    vocab = tok.get_vocab()
    n = len(vocab)
    man["sizes"][size] = {"sec": round(time.time() - t0), "vocab_actual": n,
                          "path": f"tokenizers/bpe_{size//1024}k/tokenizer.json"}
    print(f"BPE {size}: словарь {n}, {time.time()-t0:.0f}с", flush=True)
    # мини-стекляшка сразу (полная приёмка — этап 4)
    s = "Тест 12345: молекула AsH3 и дата 14.09.2026!\n<|fetch|>запрос к памяти</fetch|>"
    enc = tok.encode(s)
    rt = tok.decode(enc.ids, skip_special_tokens=False)
    assert rt == s, f"round-trip сломан: {rt!r}"
    assert enc.ids.count(vocab.get("<|unk|>", -1)) == 0
    print(f"  стекляшка: round-trip OK, токенов {len(enc.ids)}", flush=True)

json.dump(man, open(f"{BASE}/manifest/tokenizers_manifest.json", "w"),
          ensure_ascii=False, indent=1)
print("BPE-TRAIN-DONE", json.dumps({k: v["vocab_actual"] for k, v in man["sizes"].items()}))
