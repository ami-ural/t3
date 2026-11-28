#!/usr/bin/env python3
# t3_server.py — сервер ядра Т-3 :8377 (первый класс мозг каркаса, ам. агентского слоя).
# Модель грузится один раз; конвейер: генерация -> <|fetch|> -> домен -> swap ->
# ответ с provenance. v1: пересчёт полного forward на токен (KV-кэш — v2).
#   POST /answer  {"question": "..."}            -> {"answer","provenance","sec"}
#   GET  /health                                 -> {"ok","step","domains"}
#   POST /domain  {"name": "..."} / {"unload": true}
import json, os, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import mlx.core as mx
from tokenizers import Tokenizer
import delta_lab as dl
import domains as dm

PORT = 8377
STATE = {"model": None, "step": None, "tok": None, "registry": {}, "lock": threading.Lock()}

def init(device="gpu"):
    dl.LOOP.update(passes=3)   # боевой режим: слои 8–30 ×3 (печка совпадает)
    if device == "cpu":
        mx.set_default_device(mx.cpu)   # инференс на CPU: рядом с GPU-тренировкой без дележки
    STATE["device"] = device
    STATE["tok"] = Tokenizer.from_file(dl.TOK)
    STATE["model"], STATE["step"], tag = dl.load_trunk()
    STATE["registry"] = dm.load()
    print(f"[server] створ step {STATE['step']}, доменов {len(STATE['registry'])}, луп ×3, устройство {device}", flush=True)

def answer(question, guided=True, max_tok=200):
    model, tok = STATE["model"], STATE["tok"]
    ids0 = tok.encode(question).ids
    deltas, active, provenance, out, i = None, None, [], [], 0
    if guided:  # пре-фетч: домен ищем ДО генерации, дельта активна с первого токена
        hits = dm.search(STATE["registry"], question, topk=1)
        if hits:
            did, score, dpath = hits[0]
            with STATE["lock"]:
                deltas = dl.load_delta(f"{dl.BASE}/{dpath}")
            active = did
            provenance.append({"query": question, "domain": did, "score": round(score, 2), "guided": True})
            # ДУЭТ: точный факт — fetch по канону домена (стор), инъекция чанка с provenance
            card = STATE["registry"].get(did) or {}
            store = card.get("store")
            if store:
                try:
                    import store_search
                    ch = store_search.search(f"{dl.BASE}/{store}", question, topk=1)
                    if ch:
                        inj = tok.encode(f"\n\n[источник {ch[0]['cid']}]: {ch[0]['raw']}\n\nОтвет: ").ids
                        ids0 = ids0 + inj
                        provenance.append({"fetch": ch[0]["cid"], "score": ch[0]["score"],
                                           "prov": ch[0]["prov"], "store": store})
                except Exception as e:
                    provenance.append({"fetch_error": str(e)[:100]})
    # генерация через KV-сессию (инкрементальный декодинг; swap при mid-generation fetch)
    sess = dl.KVSession(model, deltas)
    h = sess.prefill(mx.array([ids0]))
    lg = (h[:, -1] @ mx.transpose(model.head_w)).astype(mx.float32)
    while i < max_tok:
        t = int(mx.argmax(lg, axis=-1)[0])
        if t == dl_FETCH:
            q = []
            lg2 = sess.step(dl_FETCH)   # прогон fetch-токена; дальше запрос собираем с подачей обратно
            while len(q) < 64:
                qt = int(mx.argmax(lg2, axis=-1)[0])
                if qt == dl_FETCH_END:
                    break
                q.append(qt)
                lg2 = sess.step(qt)
            query = tok.decode(q).strip()
            hits = dm.search(STATE["registry"], query, topk=1)
            if hits:
                did, score, dpath = hits[0]
                if active != did:
                    with STATE["lock"]:
                        sess.swap(dl.load_delta(f"{dl.BASE}/{dpath}"))
                    active = did
                provenance.append({"query": query, "domain": did, "score": round(score, 2)})
            lg = lg2   # продолжаем с состояния после запроса
            continue
        if t == dl_EOS:
            break
        out.append(t)
        i += 1
        lg = sess.step(t)
    return tok.decode(out).strip(), provenance

dl_FETCH, dl_FETCH_END, dl_EOS = 3, 4, 1

ACT_RE = None

def think(context, max_tok=160):
    """Контракт T3Model: контекст -> действие {"say","fetch","shell","plan","done"}.
    Генерация с пре-фетчем домена; JSON вырезаем из выдачи, при провале — дефолт-наблюдение."""
    import re as _re
    global ACT_RE
    if ACT_RE is None:
        ACT_RE = _re.compile(r"\{.*\}", _re.S)
    prompt = (context + "\n\nДействие (JSON {\"say\": str|null, \"fetch\": str|null, "
              "\"shell\": object|null, \"plan\": [str], \"done\": bool}): ")
    text, prov = answer(prompt, guided=True, max_tok=max_tok)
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
            self._send(200, {"ok": True, "step": STATE["step"], "domains": len(STATE["registry"])})
        else:
            self._send(404, {"error": "unknown"})

    def do_POST(self):
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        except Exception:
            return self._send(400, {"error": "bad json"})
        if self.path == "/answer":
            q = (body.get("question") or "").strip()
            if not q:
                return self._send(400, {"error": "empty question"})
            t0 = time.time()
            ans, prov = answer(q, guided=body.get("guided", True), max_tok=int(body.get("max_tok", 200)))
            self._send(200, {"answer": ans, "provenance": prov, "sec": round(time.time() - t0, 1)})
        elif self.path == "/think":
            # контракт мозга каркаса: контекст -> структурированное действие агента
            ctx = (body.get("context") or "").strip()
            if not ctx:
                return self._send(400, {"error": "empty context"})
            # v1-сервер без KV-кэша: бюджет режем, чтобы уложиться в таймауты каркаса
            act = think(ctx, max_tok=min(int(body.get("max_tokens", 160)), 128))
            self._send(200, act)
        elif self.path == "/domain":
            if body.get("unload"):
                self._send(200, {"ok": True, "note": "v1: выгрузка автоматическая после ответа"})
            else:
                STATE["registry"] = dm.load()
                name = body.get("name", "")
                hit = STATE["registry"].get(name)
                self._send(200, {"ok": bool(hit), "card": hit})
        else:
            self._send(404, {"error": "unknown"})

    def log_message(self, *a):
        pass

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="gpu", choices=["gpu", "cpu"])
    a = ap.parse_args()
    init(a.device)
    srv = ThreadingHTTPServer(("127.0.0.1", PORT), H)
    print(f"[server] :{PORT} слушает", flush=True)
    srv.serve_forever()
