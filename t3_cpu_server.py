#!/usr/bin/env python3
# t3_cpu_server.py — контур рантайма Т-3 на C-ядре (libt3cpu). Замена bitnet.cpp:
# луп ×3, капсулы (виртуальные слои), fetch-протокол, дуэт «капсула+fetch».
# Каркас (поиск доменов, сборка memory, provenance, think) — Python; вычисление — C.
#   POST /answer  {"question": "...", "temp": 0.0, "top_k": 0} -> {"answer","provenance","sec"}
#   GET  /health                                 -> {"ok","step","domains","engine":"cpu"}
#   POST /domain  {"name": "..."} / {"unload": true}
import json, os, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import domains as dm
import store_search

BASE = os.path.dirname(os.path.abspath(__file__))
from t3_engine import FETCH, FETCH_END, EOS
import numpy as np
from t3_engines import make_engine

PORT = 8377
STATE = {"engine": None, "step": None, "registry": {}, "lock": threading.Lock(), "rng": None}


def init(bin_path=None, tok_path=None, engine="auto"):
    eng, kind = make_engine(engine, bin_path)
    STATE["engine"] = eng
    STATE["engine_kind"] = kind
    STATE["rng"] = np.random.default_rng()
    STATE["step"] = "575" if "mlx" in kind else "575(cpu-экспорт)"
    STATE["registry"] = dm.load()
    print(f"[runtime] движок {kind}, доменов {len(STATE['registry'])}, луп ×3", flush=True)


def answer(question, guided=True, max_tok=200, temp=0.0, top_k=0):
    eng = STATE["engine"]
    tok = eng.tok
    ids0 = tok.encode(question).ids
    provenance, out, active, i = [], [], None, 0
    if guided:  # пре-фетч: домен до генерации, капсула активна с первого токена
        hits = dm.search(STATE["registry"], question, topk=1)
        if hits:
            did, score, dpath = hits[0]
            with STATE["lock"]:
                eng.swap(os.path.join(BASE, dpath))
            active = did
            provenance.append({"query": question, "domain": did, "score": round(score, 2), "guided": True})
            card = STATE["registry"].get(did) or {}
            store = card.get("store")
            if store:
                try:
                    ch = store_search.search(os.path.join(BASE, store), question, topk=1)
                    if ch:
                        inj = tok.encode(f"\n\n[источник {ch[0]['cid']}]: {ch[0]['raw']}\n\nОтвет: ").ids
                        ids0 = ids0 + inj
                        provenance.append({"fetch": ch[0]["cid"], "score": ch[0]["score"],
                                           "prov": ch[0]["prov"], "store": store})
                except Exception as e:
                    provenance.append({"fetch_error": str(e)[:100]})
    eng.prefill(ids0)
    while i < max_tok:
        t = eng.sample(temp, top_k, STATE["rng"])
        if t == FETCH:
            eng.step(FETCH)
            q = []
            while len(q) < 64:
                qt = eng.sample(temp, top_k, STATE["rng"])
                if qt == FETCH_END:
                    break
                q.append(qt)
                eng.step(qt)
            query = tok.decode(q).strip()
            hits = dm.search(STATE["registry"], query, topk=1)
            if hits:
                did, score, dpath = hits[0]
                if active != did:
                    with STATE["lock"]:
                        eng.swap(os.path.join(BASE, dpath))   # внутри: ре-префилл под капсулой
                    active = did
                provenance.append({"query": query, "domain": did, "score": round(score, 2)})
            continue
        if t == EOS:
            break
        out.append(t)
        i += 1
        eng.step(t)
    return tok.decode(out).strip(), provenance


ACT_RE = None


def think(context, max_tok=160, temp=0.0):
    """Контракт T3Model: контекст -> действие {"say","fetch","shell","plan","done"}."""
    import re as _re
    global ACT_RE
    if ACT_RE is None:
        ACT_RE = _re.compile(r"\{.*\}", _re.S)
    prompt = (context + "\n\nДействие (JSON {\"say\": str|null, \"fetch\": str|null, "
              "\"shell\": object|null, \"plan\": [str], \"done\": bool}): ")
    text, prov = answer(prompt, guided=True, max_tok=max_tok, temp=temp)
    act = {"say": None, "fetch": None, "shell": None, "plan": [], "done": False}
    m = ACT_RE.search(text)
    if m:
        try:
            parsed = json.loads(m.group(0))
            for k in act:
                if k in parsed:
                    act[k] = parsed[k]
        except Exception:
            pass
    if act["say"] is None and not act["fetch"] and not act["shell"] and not act["done"]:
        act["say"] = text.strip()[:300] or "..."
    act["_provenance"] = prov
    return act


class H(BaseHTTPRequestHandler):
    def _send(self, code, obj):
        b = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        if self.path == "/health":
            self._send(200, {"ok": True, "step": STATE["step"], "domains": len(STATE["registry"]), "engine": STATE.get("engine_kind", "?")})
        else:
            self._send(404, {"error": "nf"})

    def do_POST(self):
        ln = int(self.headers.get("Content-Length", 0))
        try:
            req = json.loads(self.rfile.read(ln) or b"{}")
        except Exception:
            self._send(400, {"error": "json"}); return
        if self.path == "/answer":
            q = req.get("question", "")
            t0 = time.time()
            a, prov = answer(q, guided=req.get("guided", True),
                             max_tok=int(req.get("max_tok", 200)),
                             temp=float(req.get("temp", 0.0)), top_k=int(req.get("top_k", 0)))
            self._send(200, {"answer": a, "provenance": prov, "sec": round(time.time() - t0, 1)})
        elif self.path == "/think":
            # контракт мозга каркаса: контекст -> структурированное действие агента
            ctx = (req.get("context") or "").strip()
            if not ctx:
                self._send(400, {"error": "empty context"}); return
            act = think(ctx, max_tok=min(int(req.get("max_tokens", 160)), 128))
            self._send(200, act)
        elif self.path == "/domain":
            if req.get("unload"):
                with STATE["lock"]:
                    STATE["engine"].unload()
                self._send(200, {"unloaded": True})
            else:
                self._send(200, {"error": "use /answer guided for domain selection"})
        else:
            self._send(404, {"error": "nf"})

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default=None)
    ap.add_argument("--port", type=int, default=PORT)
    ap.add_argument("--engine", default="auto", choices=["auto", "mlx", "cpu"])
    a = ap.parse_args()
    init(a.bin, engine=a.engine)
    print(f"[runtime-cpu] :{a.port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", a.port), H).serve_forever()
