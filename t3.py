#!/usr/bin/env python3
# t3.py — продуктовый CLI (трек упаковки): один вход, конфиг уровня ollama.
#   Конфиг (приоритет): флаг CLI > переменная окружения > ~/.t3/config.json > встроенный дефолт.
#   t3 serve [--port N] [--engine auto|mlx|cpu]  — сервер (контур+движки)
#   t3 chat  [--engine ...]                      — чат в терминале (REPL поверх движка)
#   t3 ingest <файл|каталог> [--domain ИМЯ]      — сырые тексты -> store+индекс (приёмная)
#   t3 bake <store> --domain ИМЯ [--steps N]     — запечь домен (печка -> капсула+гейт)
#   t3 domains                                   — список зарегистрированных доменов
#   t3 pull                                      — скачать веса (pack) из релиза
# Пути данных: --data-dir / T3_DATA / config / ~/проекты/t3 (dev-дефолт).
import argparse, json, os, sys

T3 = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DATA = os.path.join(T3, "data")


def data_dir(cli_val):
    if cli_val:
        return os.path.abspath(cli_val)
    if os.environ.get("T3_DATA"):
        return os.environ["T3_DATA"]
    cfg = os.path.expanduser("~/.t3/config.json")
    if os.path.exists(cfg):
        try:
            d = json.load(open(cfg)).get("data_dir")
            if d:
                return d
        except Exception:
            pass
    return DEFAULT_DATA


def cmd_serve(a):
    import t3_cpu_server as srv
    srv.init(bin_path=a.bin, engine=a.engine)
    from http.server import ThreadingHTTPServer
    print(f"t3 serve :{a.port} (engine={srv.STATE.get('engine_kind')})", flush=True)
    ThreadingHTTPServer((a.host, a.port), srv.H).serve_forever()


def cmd_chat(a):
    from t3_engines import make_engine
    eng, kind = make_engine(a.engine, a.bin)
    print(f"t3 chat (движок {kind}). Пустой ввод — выход.")
    import numpy as np
    rng = np.random.default_rng()
    while True:
        try:
            q = input("ты> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q:
            break
        eng.prefill(eng.tok.encode(q).ids)
        out, n = [], 0
        while n < a.max_tok:
            t = eng.sample(a.temp, a.top_k, rng)
            if t == 1:
                break
            out.append(t)
            n += 1
            eng.step(t)
        print("т3>", eng.tok.decode(out).strip()[:2000], "\n")


def cmd_ingest(a):
    from ingest_watcher import process
    dd = data_dir(a.data_dir)
    for d in (f"{dd}/data/corpus_add", f"{dd}/data/store"):
        os.makedirs(d, exist_ok=True)
    paths = []
    if os.path.isdir(a.path):
        paths = [os.path.join(a.path, f) for f in sorted(os.listdir(a.path)) if not f.startswith(".")]
    else:
        paths = [a.path]
    for p in paths:
        if not os.path.isfile(p):
            continue
        try:
            process(p, data_dir=dd)
        except Exception as e:
            print(f"ОШИБКА {p}: {e}", file=sys.stderr)


def _frozen():
    return not os.path.exists(os.path.join(T3, "bake_queue.py"))

def cmd_bake(a):
    import subprocess
    if _frozen():
        print("bake требует GPU+MLX окружения (обучение дельты).\n"
              "Запеките на машине с исходниками: python bake_queue.py --store ... --domain ...\n"
              "Готовую капсулу положите в <data-dir>/deltas/ — рантайм подхватит.", file=sys.stderr)
        sys.exit(2)
    dd = data_dir(a.data_dir)
    cmd = ["/Users/roman/Резонанс/.venv312/bin/python", f"{T3}/bake_queue.py",
           "--store", a.store if os.path.isabs(a.store) else f"{dd}/data/store/{a.store}",
           "--domain", a.domain, "--steps", str(a.steps)]
    subprocess.run(cmd, cwd=T3)


def cmd_domains(a):
    dd = data_dir(a.data_dir)
    reg = f"{T3}/deltas/registry.json"
    if os.path.exists(reg):
        print("== капсулы (дельты доменов) ==")
        for k, v in json.load(open(reg)).items():
            gate = (v.get("gate") or {}).get("status", "?")
            print(f"{k}: rank={v.get('rank')} docs={v.get('docs')} gate={gate} store={v.get('store', '-')}")
    man = f"{dd}/data/store/domains.json"
    if os.path.exists(man):
        print("== инжест-сторы ==")
        for k, v in json.load(open(man)).items():
            print(f"{k}: store={v.get('store')} docs={v.get('docs')} chunks={v.get('chunks')}")


def cmd_pull(a):
    import urllib.request
    dd = data_dir(a.data_dir)
    os.makedirs(f"{dd}/weights", exist_ok=True)
    out = f"{dd}/weights/t3_cpu_pack.bin"
    if os.path.exists(out) and not a.force:
        print(f"веса уже есть: {out}"); return
    print(f"скачивание {a.url} -> {out}")
    urllib.request.urlretrieve(a.url, out)
    print("готово. t3 serve --bin", out)


def main():
    ap = argparse.ArgumentParser(prog="t3", description="Т-3 рантайм: свой bitnet.cpp")
    ap.add_argument("--data-dir", default=None, help="каталог данных (store/inbox/weights)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("serve", help="сервер :8377")
    s.add_argument("--port", type=int, default=8377)
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--bin", default=None)
    s.add_argument("--engine", default="auto", choices=["auto", "mlx", "cpu"])
    s.set_defaults(fn=cmd_serve)

    c = sub.add_parser("chat", help="чат в терминале")
    c.add_argument("--bin", default=None)
    c.add_argument("--engine", default="auto", choices=["auto", "mlx", "cpu"])
    c.add_argument("--temp", type=float, default=0.0)
    c.add_argument("--top-k", type=int, default=0)
    c.add_argument("--max-tok", type=int, default=200)
    c.set_defaults(fn=cmd_chat)

    i = sub.add_parser("ingest", help="сырые тексты -> store (зона сброса)")
    i.add_argument("path", help="файл или каталог (.jsonl/.txt/.md/.zip/.tar.gz)")
    i.add_argument("--domain", default=None, help="имя домена (по умолчанию — от имени файла)")
    i.set_defaults(fn=cmd_ingest)

    b = sub.add_parser("bake", help="запечь домен из store")
    b.add_argument("store", help="имя или путь store")
    b.add_argument("--domain", required=True)
    b.add_argument("--steps", type=int, default=400)
    b.set_defaults(fn=cmd_bake)

    d = sub.add_parser("domains", help="список доменов")
    d.set_defaults(fn=cmd_domains)

    p = sub.add_parser("pull", help="скачать веса (pack)")
    p.add_argument("--url", default="https://github.com/ami-ural/t3/releases/latest/download/t3_cpu_pack.bin")
    p.add_argument("--force", action="store_true")
    p.set_defaults(fn=cmd_pull)

    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
