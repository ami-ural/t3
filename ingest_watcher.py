#!/usr/bin/env python3
"""ingest_watcher.py — приёмная новых знаний агентского слоя (Б6).
Зона сброса: data/ingest_inbox/ (кинул файл — забыл). Обработчик (cron/руками):
  распаковать (zip/tar.gz) -> антимусор-фильтр -> чанкинг в store data/store/ingest_<имя> ->
  BM25-индекс -> манифест доменов data/store/domains.json -> файл в ingest_done/ ->
  строка в журнал. Форматы: .jsonl({"text"})/.txt/.md/.zip/.tar.gz.
Запуск: python ingest_watcher.py [--once]  (по умолчанию --once; цикл через cron).
"""
import argparse, hashlib, json, os, re, subprocess, sys, time

T3 = os.path.expanduser("~/проекты/t3")
INBOX, DONE, ERR = f"{T3}/data/ingest_inbox", f"{T3}/data/ingest_done", f"{T3}/data/ingest_errors"
DOMAINS = f"{T3}/data/store/domains.json"
PY = "/Users/roman/Резонанс/.venv312/bin/python"
for d in (INBOX, DONE, ERR): os.makedirs(d, exist_ok=True)

MIN_CHARS, MAX_CHARS = 300, 200000
BOILER = re.compile(r"(cookie|javascript|user agreement|подпишитесь на|© 20)", re.I)
def norm(s): return re.sub(r"\W+", " ", s.lower())[:256]
def ok(t):
    n = len(t)
    if not (MIN_CHARS <= n <= MAX_CHARS): return False
    if sum(c.isalpha() or c.isspace() for c in t) / n < 0.6: return False
    if BOILER.search(t[:1500]) and n < 30000: return False
    return True

def extract_texts(path):
    """Возвращает список текстов из файла любого поддерживаемого формата."""
    low = path.lower()
    tmp = f"/tmp/ingest_w_{int(time.time())}"
    if low.endswith((".zip", ".tar.gz", ".tgz")):
        os.makedirs(tmp, exist_ok=True)
        subprocess.run(["tar", "-xf", path, "-C", tmp] if not low.endswith(".zip")
                       else ["unzip", "-o", "-q", path, "-d", tmp], check=True)
        out = []
        for root, _, files in os.walk(tmp):
            for f in sorted(files):
                if f.lower().endswith((".jsonl", ".json", ".txt", ".md")):
                    out += extract_texts(os.path.join(root, f))
        subprocess.run(["rm", "-rf", tmp])
        return out
    if low.endswith((".jsonl", ".json")):
        texts = []
        for line in open(path, encoding="utf-8", errors="ignore"):
            try:
                d = json.loads(line)
                texts.append(d.get("text") or d.get("content") or "")
            except Exception: pass
        return texts
    if low.endswith((".txt", ".md")):
        return [open(path, encoding="utf-8", errors="ignore").read()]
    raise ValueError(f"неподдерживаемый формат: {path}")

def process(path, data_dir=None):
    dd = data_dir or T3
    name = os.path.basename(path)
    stem = re.sub(r"[^\w]+", "_", name)[:40]
    texts = extract_texts(path)
    seen, kept = set(), []
    for t in texts:
        t = (t or "").strip()
        if not ok(t): continue
        h = hashlib.md5(norm(t).encode()).hexdigest()
        if h in seen: continue
        seen.add(h); kept.append(t)
    if not kept:
        raise ValueError("после фильтра не осталось документов")
    raw = f"{dd}/data/corpus_add/ingested_{stem}.jsonl"
    with open(raw, "w", encoding="utf-8") as f:
        for t in kept:
            f.write(json.dumps({"text": t}, ensure_ascii=False) + "\n")
    store = f"{dd}/data/store/ingest_{stem}"
    subprocess.run([PY, f"{T3}/storage.py", "--in", raw, "--out", store], check=True,
                   cwd=T3, capture_output=True)
    subprocess.run([PY, f"{T3}/index.py", "--store", store], check=True,
                   cwd=T3, capture_output=True)
    meta = json.load(open(f"{store}/manifest.json"))
    dom_path = f"{dd}/data/store/domains.json"
    man = json.load(open(dom_path)) if os.path.exists(dom_path) else {}
    man[stem] = {"store": os.path.basename(store), "src": name, "docs": meta.get("docs"),
                 "chunks": meta.get("chunks"), "tokens": meta.get("tokens"),
                 "added": time.strftime("%F %T")}
    json.dump(man, open(dom_path, "w"), ensure_ascii=False, indent=1)
    os.rename(path, f"{DONE}/{name}") if not data_dir else None
    line = (f"[{time.strftime('%F %T')}] ИНЖЕСТ (Б6): {name} -> store {os.path.basename(store)}: "
            f"{meta.get('docs')} док, {meta.get('chunks')} чанков, {meta.get('tokens')} ток. Домен зарегистрирован.")
    (open(f"{T3}/Журнал.md", "a").write(line + "\n") if not data_dir else None)
    print(line, flush=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--once", action="store_true")
    a = ap.parse_args()
    files = [os.path.join(INBOX, f) for f in sorted(os.listdir(INBOX))
             if not f.startswith(".")]
    files = [f for f in files if os.path.isfile(f)]
    if not files:
        print("inbox пуст"); return
    for f in files:
        try:
            process(f)
        except Exception as e:
            os.rename(f, f"{ERR}/{os.path.basename(f)}")
            print(f"ОШИБКА {f}: {e}", flush=True)

if __name__ == "__main__":
    main()
