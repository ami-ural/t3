import sys, os, time
sys.path.insert(0, "src")
from tokenizers import Tokenizer, pre_tokenizers, decoders, models, trainers
size = int(sys.argv[1])
SEED = 20261116
CORPUS = "data/corpus"
SPECIALS = (["<|bos|>", "<|eos|>", "<|pad|>", "<|fetch|>", "<|/fetch|>",
             "<|memory|>", "<|/memory|>", "<|chunk_sep|>"] +
            [f"<|reserved_{i}|>" for i in range(256 - 8)])
def corpus_iter():
    for fn in sorted(os.listdir(CORPUS)):
        if fn.endswith(".txt"):
            for line in open(os.path.join(CORPUS, fn), encoding="utf-8"):
                if line.strip():
                    yield line
tok = Tokenizer(models.BPE(unk_token=None))
tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)
tok.decoder = decoders.ByteLevel()
t0 = time.time()
tok.train_from_iterator(corpus_iter(), trainer=trainers.BpeTrainer(
    vocab_size=size, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    special_tokens=SPECIALS, show_progress=False, min_frequency=2))
d = f"tokenizers/bpe_{size//1024}k"
os.makedirs(d, exist_ok=True)
tok.save(f"{d}/tokenizer.json")
s = "Тест 12345: молекула AsH3 и дата 14.09.2026!\n<|fetch|>запрос к памяти</fetch|>"
enc = tok.encode(s)
assert tok.decode(enc.ids, skip_special_tokens=False) == s
print(f"BPE {size}: словарь {len(tok.get_vocab())}, {time.time()-t0:.0f}с, round-trip OK", flush=True)
