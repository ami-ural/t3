#!/usr/bin/env python3
# bake_queue.py — мост «ингест → печка домена» (п.4): срез документов из стора
# -> печка дельты (STE, луп ×3, упаковка) -> карточка -> регресс-гейт.
# Запуск: python bake_queue.py --store data/store/ru_laws --domain test_pravo --n 300 --steps 400
import argparse, json, os, random, subprocess, sys, time
BASE = os.path.dirname(os.path.abspath(__file__))
PY = "/Users/roman/Резонанс/.venv312/bin/python"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", default=f"{BASE}/data/store/ru_laws")
    ap.add_argument("--domain", required=True)
    ap.add_argument("--desc", default=None)
    ap.add_argument("--n", type=int, default=300, help="документов в срез")
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--skip-gate", action="store_true")
    a = ap.parse_args()
    meta = f"{a.store}/chunks.meta.jsonl"
    docs = []
    with open(meta, encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i < a.offset:
                continue
            r = json.loads(line).get("raw", "")
            if len(r) > 200:
                docs.append(r)
            if len(docs) >= a.n:
                break
    rng = random.Random(a.seed)
    rng.shuffle(docs)
    tmp = f"{BASE}/delta_docs/_queue_{a.domain}.txt"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write("\n\n".join(docs[:a.n]))
    out = f"{BASE}/deltas/{a.domain}.npz"
    print(f"срез: {len(docs[:a.n])} док из {a.store} -> {tmp}", flush=True)
    t0 = time.time()
    cmd = [PY, f"{BASE}/delta_lab.py", "bake", "--doc", tmp, "--steps", str(a.steps),
           "--rank", "16", "--lr", "1e-3", "--layers", "15-28",
           "--ste", "--loop3", "--pack", "--maxratio", "0.15",
           "--domain", a.domain, "--desc", a.desc or a.domain, "--out", out]
    r = subprocess.run(cmd, capture_output=True, text=True)
    tail = [l for l in (r.stdout + r.stderr).splitlines() if l.strip()][-8:]
    print("\n".join(tail), flush=True)
    if r.returncode != 0:
        print("ПЕЧКА ПРОВАЛИЛАСЬ", flush=True)
        sys.exit(1)
    mb = os.path.getsize(out) / 1e6
    print(f"печка {time.time()-t0:.0f}с, файл {mb:.1f} МБ", flush=True)
    cap = f"{BASE}/deltas/{a.domain}.bin"
    subprocess.run([PY, f"{BASE}/export_capsule.py", out, cap], capture_output=True, text=True)
    print(f"капсула рантайма: {cap}", flush=True)
    if not a.skip_gate:
        g = subprocess.run([PY, f"{BASE}/delta_gate.py", "--delta", out, "--apply"],
                           capture_output=True, text=True)
        print(g.stdout, flush=True)

if __name__ == "__main__":
    main()
