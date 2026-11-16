#!/usr/bin/env python3
"""С-0.1, этап 1: стратифицированная корпусная выборка для обучения BPE.
Источники (все локальные, лицензионно чистые):
  ru_lang   — колодец mix.json FW2-RU (ODC-BY)         ~62%
  en_lang   — колодец mix.json FineWeb-Edu (ODC-BY)    ~20%
  math      — MetaMathQA/AQuA/MATH (MIT/Apache)          ~5%
  ru_reason — GSM8K-RU пара (MIT)                        ~1%
  code      — stdlib CPython из Homebrew (PSF-2.0)       ~4%
  traces    — fetch-трассы Т-мини (CC0/CC-BY-SA-дерив.)  ~8%
RU >= 60% ✓ (62% + ru_reason). Seed пинится, ломти — sha256 в манифест.
CPU-only: nice, один поток, стриминг строк."""
import hashlib, json, os, random, sys, time

SEED = 20261116
TARGET = 15 * 1024**3   # ~15 ГБ
TMINI = "/Users/roman/проекты/t-mini"
OUT = "/Users/roman/проекты/t3/data/corpus"
os.makedirs(OUT, exist_ok=True)
rng = random.Random(SEED)

STRATA = {
    "ru_lang":   {"file": f"{TMINI}/data/mix/lang_ru_fineweb2.jsonl", "frac": 0.62,
                  "kind": "jsonl_text"},
    "en_lang":   {"file": f"{TMINI}/data/mix/lang_en_fineweb_edu.jsonl", "frac": 0.20,
                  "kind": "jsonl_text"},
    "math":      {"files": [f"{TMINI}/data/mix/reason_metamathqa_en.jsonl",
                            f"{TMINI}/data/mix/logic_aqua_rat_en.jsonl",
                            f"{TMINI}/data/mix/logic_math_en.jsonl"],
                  "frac": 0.05, "kind": "qa"},
    "ru_reason": {"files": [f"{TMINI}/data/mix/reason_gsm8k_ru.jsonl"],
                   "frac": 0.01, "kind": "qa"},
    "traces":    {"files": [f"{TMINI}/data/traces_wd.jsonl",
                            f"{TMINI}/data/traces_mass.jsonl",
                            f"{TMINI}/data/traces_teacher.jsonl"],
                  "frac": 0.08, "kind": "trace"},
    "code":      {"root": "/opt/homebrew/Cellar/python@3.12/3.12.16/Frameworks/"
                          "Python.framework/Versions/3.12/lib/python3.12",
                  "frac": 0.04, "kind": "py"},
}

def sha_head(p, n=1 << 24):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        h.update(f.read(n))
    return h.hexdigest()[:16]

def quota_bytes(frac):
    return int(TARGET * frac)

def iter_jsonl_text(path):
    for line in open(path, encoding="utf-8"):
        try:
            yield json.loads(line).get("text") or ""
        except Exception:
            continue

def iter_qa(path):
    for line in open(path, encoding="utf-8"):
        try:
            r = json.loads(line)
            q = r.get("q") or r.get("question") or ""
            a = r.get("a") or r.get("answer") or ""
            if q:
                yield f"Вопрос: {q}\nРешение: {a}"
        except Exception:
            continue

def iter_trace(path):
    for line in open(path, encoding="utf-8"):
        try:
            yield json.loads(line)["dialog"]
        except Exception:
            continue

def iter_py(root):
    for dp, _, fns in os.walk(root):
        for fn in sorted(fns):
            if fn.endswith(".py"):
                p = os.path.join(dp, fn)
                try:
                    yield f"# === {fn} ===\n" + open(p, encoding="utf-8",
                                                    errors="ignore").read()
                except Exception:
                    continue

def iters_for(spec):
    files = spec.get("files") or ([spec["file"]] if "file" in spec else [])
    kind = spec["kind"]
    for f in files:
        if kind == "jsonl_text":
            yield f, iter_jsonl_text(f)
        elif kind == "qa":
            yield f, iter_qa(f)
        elif kind == "trace":
            yield f, iter_trace(f)
    if kind == "py":
        yield spec["root"], iter_py(spec["root"])

manifest = {"seed": SEED, "target_GB": 15, "strata": {}}
t0 = time.time()
for name, spec in STRATA.items():
    quota = quota_bytes(spec["frac"])
    got, lines_kept = 0, 0
    out_path = os.path.join(OUT, f"{name}.txt")
    srcs = []
    with open(out_path, "w", encoding="utf-8", newline="\n") as out:
        for f, it in iters_for(spec):
            for text in it:
                if got >= quota:
                    break
                if not text.strip():
                    continue
                out.write(text + "\n\n")
                got += len(text) + 2
                lines_kept += 1
            srcs.append({"file": f, "sha256_head": sha_head(f) if os.path.isfile(f) else "dir"})
            if got >= quota:
                break
    manifest["strata"][name] = {"quota_frac": spec["frac"], "bytes": got,
                                "units": lines_kept, "sources": srcs}
    print(f"{name}: {got/1e9:.2f} ГБ ({lines_kept} единиц), "
          f"{time.time()-t0:.0f}с", flush=True)

manifest["total_bytes"] = sum(s["bytes"] for s in manifest["strata"].values())
manifest["sec"] = round(time.time() - t0)
json.dump(manifest, open("/Users/roman/проекты/t3/manifest/corpus_manifest.json", "w"),
          ensure_ascii=False, indent=1)
print("CORPUS-DONE", manifest["total_bytes"] / 1e9, "ГБ")
