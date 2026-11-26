#!/usr/bin/env python3
"""Шелл-слой Т-250 (пакет 4, 'руки' v2.2): исполнитель команд ядра.
НЕ произвольный шелл — только allowlist-операции. Песочница: пути внутри ROOT.
Аудит: каждый вызов -> data/store/audit.jsonl. Контракт ядра: memory-блок."""
import argparse, json, os, re, time, urllib.request

ROOT = os.path.expanduser("~/проекты")
AUDIT = os.path.expanduser("~/проекты/t3/data/store/audit.jsonl")
MAX_READ = 1 << 20          # 1 МБ на чтение
MAX_WRITE = 1 << 20
ALLOWED_HOSTS = None        # None = любые http(s); задать список для закрытого режима

def _audit(rec):
    os.makedirs(os.path.dirname(AUDIT), exist_ok=True)
    rec = dict(rec); rec["t"] = time.strftime("%F %T")
    with open(AUDIT, "a") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")

def _inside(path):
    p = os.path.realpath(os.path.expanduser(path))
    return p.startswith(ROOT + os.sep) and p, p

def cmd_read(path, offset=0, limit=MAX_READ):
    ok, p = _inside(path)
    if not ok: return {"ok": False, "error": "вне песочницы"}
    if not os.path.isfile(p): return {"ok": False, "error": "нет файла"}
    with open(p, "rb") as f:
        f.seek(offset); data = f.read(limit)
    return {"ok": True, "path": p, "offset": offset, "text": data.decode("utf-8", "ignore")}

def cmd_write(path, text, mode="w"):
    ok, p = _inside(path)
    if not ok: return {"ok": False, "error": "вне песочницы"}
    if len(text.encode()) > MAX_WRITE: return {"ok": False, "error": "слишком большой write"}
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "a" if mode == "a" else "w") as f:
        f.write(text)
    return {"ok": True, "path": p, "bytes": len(text.encode())}

def cmd_grep(pattern, path, max_hits=20):
    ok, p = _inside(path)
    if not ok or not os.path.isdir(p): return {"ok": False, "error": "каталог вне песочницы"}
    rx = re.compile(pattern)
    hits = []
    for dirp, _, files in os.walk(p):
        if len(hits) >= max_hits: break
        for fn in files:
            if len(hits) >= max_hits: break
            if not fn.endswith((".txt", ".jsonl", ".md", ".log", ".json")): continue
            fp = os.path.join(dirp, fn)
            try:
                with open(fp, encoding="utf-8", errors="ignore") as f:
                    for ln, line in enumerate(f):
                        if rx.search(line):
                            hits.append({"file": fp, "line": ln + 1, "text": line.strip()[:300]})
                            break
            except Exception: pass
    return {"ok": True, "hits": hits}

def cmd_web(url, max_bytes=1 << 19):
    if not url.startswith(("http://", "https://")): return {"ok": False, "error": "только http(s)"}
    if ALLOWED_HOSTS is not None:
        host = url.split("/")[2]
        if host not in ALLOWED_HOSTS: return {"ok": False, "error": "хост не в allowlist"}
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "T250-agent/0.1"})
        data = urllib.request.urlopen(req, timeout=20).read(max_bytes)
        return {"ok": True, "url": url, "text": data.decode("utf-8", "ignore")}
    except Exception as e:
        return {"ok": False, "error": f"{type(e).__name__}: {e}"}

def _resolve(path):
    """Относительные пути — внутрь песочницы; абсолютные — проверка _inside."""
    if not os.path.isabs(os.path.expanduser(path)):
        path = os.path.join(ROOT, path)
    return path

def _echo(text="", path="last_echo.txt", **kw):
    return cmd_write(_resolve(path), text + "\n")

def _write(path, text, **kw):
    return cmd_write(_resolve(path), text)

def _read(path, **kw):
    return cmd_read(_resolve(path), **kw)

CMDS = {"read_file": cmd_read, "write_file": cmd_write, "grep": cmd_grep, "web_fetch": cmd_web,
        # алиасы под естественные обращения модели (проба 26.11: coder пытался echo)
        "echo": _echo, "write": _write, "read": _read}

def execute(cmd, **kw):
    fn = CMDS.get(cmd)
    rec = {"cmd": cmd, "args": {k: (v[:200] if isinstance(v, str) else v) for k, v in kw.items()}}
    if fn is None:
        out = {"ok": False, "error": f"неизвестная команда: {cmd}; доступно: {list(CMDS)}"}
    else:
        try: out = fn(**kw)
        except Exception as e: out = {"ok": False, "error": f"{type(e).__name__}: {e}"}
    rec["ok"] = out.get("ok"); rec["result_keys"] = list(out.keys())
    if not out.get("ok"): rec["error"] = out.get("error")
    _audit(rec)
    return out

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--demo", action="store_true")
    a = p.parse_args()
    if a.demo:
        print(execute("grep", pattern="STORAGE-DONE", path="~/проекты/t3/logs")["hits"][:1])
        print(execute("read_file", path="~/проекты/t3/data/store/ru_fineweb/manifest.json")["text"][:120])
        print(execute("write_file", path="~/проекты/t3/data/store/shell_test.txt", text="песочница ок\n"))
        print(execute("read_file", path="/etc/passwd"))
        print(execute("web_fetch", url="https://huggingface.co/api/models?limit=1")["ok"])
    else:
        print("shell_rt: импортируйте execute() или используйте --demo")
