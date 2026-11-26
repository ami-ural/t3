#!/usr/bin/env python3
"""Универсальная качалка HF-датасетов: по repo_id тянет data-файлы в data/hf/<repo>/."""
import json, os, sys, time, urllib.request
def get(url, retries=4):
    for i in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "T250/0.1"})
            return urllib.request.urlopen(req, timeout=60).read()
        except Exception:
            time.sleep(5 * (i + 1))
    return None
def fetch(repo, patterns=("parquet", "jsonl", "json.gz", ".zst", ".txt")):
    out = f"data/hf/{repo.replace('/', '__')}"
    os.makedirs(out, exist_ok=True)
    meta = json.loads(get(f"https://huggingface.co/api/datasets/{repo}") or b"{}")
    files = [s["rfilename"] for s in meta.get("siblings", [])
             if any(p in s["rfilename"] for p in patterns) and "README" not in s["rfilename"]]
    print(f"{repo}: файлов {len(files)}", flush=True)
    if not files:
        print(f"ERROR {repo}: пустой список файлов (API-блок/гео-фильтр) — качка НЕ выполнена", flush=True)
        return
    for i, fn in enumerate(files):
        dst = os.path.join(out, fn.replace("/", "__"))
        if os.path.exists(dst):
            continue
        data = get(f"https://huggingface.co/datasets/{repo}/resolve/main/{fn}")
        if data:
            open(dst, "wb").write(data)
            print(f"  [{i+1}/{len(files)}] {fn} {len(data)/1e6:.0f}MB", flush=True)
    print(f"DONE {repo}", flush=True)
if __name__ == "__main__":
    for repo in sys.argv[1:]:
        fetch(repo)
