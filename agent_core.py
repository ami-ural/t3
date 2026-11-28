#!/usr/bin/env python3
"""АГЕНТСКИЙ КАРКАС (архитектура заказчика 26.11): модель ТОЛЬКО думает;
каркас владеет циклом, контекстом, песочницей, сбоями и ночной памятью.
Смысл: предскажи мир -> предскажи действие -> спланируй шаги -> достигни цели.
Устойчивость: сессия = JSON-состояние на диске; сбой -> журнал -> ретрай с места.
Ночь: дайджестер логов -> чанки в storage + трассы в обучение (файл B).
Интерфейс модели: think(context) -> действие-JSON; v1: StubModel (тесты) + OllamaModel
(локальный qwen3.8 через ollama serve — реальное мышление, пока Т-3 взрослеет).
"""
import json, os, re, time, uuid, hashlib

T3 = os.path.expanduser("~/проекты/t3")
AGENT = f"{T3}/data/agent"
MAX_STEP_ATTEMPTS = 3
CTX_BUDGET = 3500  # служебные токены контекста каркаса (не путать с ctx модели)

ACTION_SCHEMA = {
    "say": "текст пользователю (может быть пустым)",
    "fetch": "запрос в память (или null)",
    "shell": {"cmd": "read|write|grep|web", "**kw": "аргументы"} or None,
    "plan": ["следующие шаги..."],
    "unknown": "чего модель НЕ знает -> дыра для пополнения знаний (или null)",
    "done": "bool: цель достигнута",
}

HOLES = f"{T3}/data/store/holes.jsonl"
def log_hole(q, kind, sid):
    """ЖУРНАЛ ДЫР: модель не знает / память пуста -> задание на пополнение диска."""
    os.makedirs(os.path.dirname(HOLES), exist_ok=True)
    with open(HOLES, "a") as f:
        f.write(json.dumps({"q": q, "kind": kind, "sid": sid, "t": time.time()},
                           ensure_ascii=False) + "\n")

UNK_RE = re.compile(r"(не знаю|неизвестн|нет данных|не могу найти|без понятия)", re.I)

def _sid():
    return time.strftime("%Y%m%d") + "-" + uuid.uuid4().hex[:6]

class PlanGraph:
    """ГРАФ УПРАВЛЕНИЯ (не граф знаний — тот по канону НЕ нужен: Замысел гл.8).
    План = узлы {id, text, deps[], status: pending|running|done|failed, attempts}.
    Каркас исполняет в топологическом порядке; ретрай узла — по месту сбоя."""
    def __init__(self, steps=None):
        self.nodes = {}
        for s in steps or []:
            self.add(s)
    def add(self, text, deps=None, nid=None):
        nid = nid or f"n{len(self.nodes)}"
        self.nodes[nid] = {"id": nid, "text": text, "deps": deps or [],
                           "status": "pending", "attempts": 0}
        return nid
    def ready(self):
        """Узлы, чьи зависимости done — кандидаты на исполнение."""
        return [n for n in self.nodes.values()
                if n["status"] == "pending" and all(self.nodes[d]["status"] == "done"
                                                    for d in n["deps"] if d in self.nodes)]
    def next(self):
        r = self.ready()
        return r[0] if r else None
    def mark(self, nid, status):
        if status == "failed":
            self.nodes[nid]["attempts"] += 1
            status = "pending" if self.nodes[nid]["attempts"] < MAX_STEP_ATTEMPTS else "failed"
        self.nodes[nid]["status"] = status
    @property
    def done(self):
        return all(n["status"] == "done" for n in self.nodes.values())
    def to_list(self):
        return list(self.nodes.values())

class State:
    """Состояние сессии на диске: продолжение с места сбоя = перезапуск цикла."""
    def __init__(self, sid=None):
        os.makedirs(f"{AGENT}/sessions", exist_ok=True)
        self.sid = sid or _sid()
        self.path = f"{AGENT}/sessions/{self.sid}.json"
        if os.path.exists(self.path):
            self.d = json.load(open(self.path))
        else:
            self.d = {"sid": self.sid, "goal": None, "plan": [], "steps": [],
                      "ctx": [], "status": "new", "created": time.time()}
    def save(self):
        tmp = self.path + ".tmp"
        json.dump(self.d, open(tmp, "w"), ensure_ascii=False, indent=1)
        os.replace(tmp, self.path)
    @property
    def done(self):
        return self.d["status"] == "done"
    def step_failed(self, idx):
        return idx < len(self.d["steps"]) and self.d["steps"][idx].get("status") == "failed"

class ContextManager:
    """Контекст собирает КАРКАС: цель, план, память (fetch), история, бюджет."""
    def __init__(self, fetch_rt=None, budget=CTX_BUDGET):
        self.fetch = fetch_rt
        self.budget = budget
    def build(self, st: State, user_msg=None):
        parts = [f"ЦЕЛЬ: {st.d['goal']}"]
        if st.d["plan"]:
            parts.append("ПЛАН:\n" + "\n".join(f"  {i+1}. {p}" for i, p in enumerate(st.d["plan"])))
        hist = st.d["ctx"][-6:]
        if hist:
            parts.append("КОНТЕКСТ (последнее):\n" + "\n".join(hist))
        if user_msg:
            parts.append(f"ПОЛЬЗОВАТЕЛЬ: {user_msg}")
        if self.fetch and user_msg:
            hits = self.fetch.search(user_msg, topk=2)
            for _i, _s, m in hits:
                raw = m.get("raw", "")[:600]
                parts.append(f"[память:{m.get('provenance',{}).get('src','?')}] {raw}")
        text = "\n\n".join(parts)
        return text[: self.budget * 4]  # грубый байт-бюджет

class StubModel:
    """Детерминированный двойник для тестов цикла (не думает, проигрывает сценарий)."""
    def __init__(self, script=None):
        self.script = list(script or [])
    def think(self, context):
        if self.script:
            return self.script.pop(0)
        return {"say": "stub", "fetch": None, "shell": None, "plan": [], "done": True}

class T3Model:
    """ШАТАЮЩИЙСЯ МОЗГ КАРКАСА = Т-3. Инференс через сервер ядра (MLX, fetch-протокол,
    луп средних слоёв по конфигу). Активируется, когда Т-3 пройдёт ворота
    (fetch-пилот >=70%): каркас переключается одной строкой brain='t3'."""
    def __init__(self, host="127.0.0.1:8377", model_dir=None):
        self.host, self.model_dir = host, model_dir
    def think(self, context):
        import urllib.request
        req = {"context": context, "max_tokens": 512, "loop_passes": 3,
               "format": "json"}
        r = urllib.request.urlopen(f"http://{self.host}/think",
                                   data=json.dumps(req).encode(), timeout=300)
        return json.loads(r.read())

class OllamaModel:
    """ВРЕМЕННЫЙ ДЕВ-КОСТЫЛЬ (только отладка каркаса, НЕ архитектура).
    Дев-мозг = qwen2.5-coder:32b (ЛЕЖИТ на диске, ничего не качаем; 14.5 ток/с —
    для проверки ВЗАИМОДЕЙСТВИЯ умность/скорость некритичны). Тяжёлые BF16
    запрещены: не отнимать GPU/RAM у тренировки Т-3. Удаляется при заживании T3Model."""
    def __init__(self, model="qwen2.5-coder:32b", host="127.0.0.1:11434"):
        self.model, self.host = model, host
    def think(self, context):
        import urllib.request
        req = {"model": self.model, "stream": False,
               "messages": [
                   {"role": "system", "content": "Ты — ядро агента Резонанс. Отвечай СТРОГО JSON по схеме: "
                    "{\"say\": str| null, \"fetch\": str| null, \"shell\": {\"cmd\": ..., **kw} | null, "
                    "\"plan\": [str], \"done\": bool}. Думай о мире, действии и плане."},
                   {"role": "user", "content": context + "\n\nВерни только JSON действия."}],
               "format": "json"}
        r = urllib.request.urlopen(f"http://{self.host}/api/chat",
                                   data=json.dumps(req).encode(), timeout=180)
        msg = json.loads(r.read())["message"]["content"]
        return json.loads(re.sub(r"^```(json)?|```$", "", msg.strip(), flags=re.M))

def _audit_step(rec):
    os.makedirs(f"{AGENT}/logs", exist_ok=True)
    with open(f"{AGENT}/logs/steps.jsonl", "a") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")

class Loop:
    """Цикл: контекст -> мысль -> действие (песочница) -> наблюдение -> следующий шаг.
    Мозг по умолчанию — двойник; 't3' включается после ворот."""
    def __init__(self, model=None, ctx_mgr=None, sandbox_root=f"{AGENT}/sandbox", brain="stub"):
        if model is None:
            model = T3Model() if brain == "t3" else StubModel()
        self.model, self.ctx = model, ctx_mgr or ContextManager()
        import shell_rt
        shell_rt.ROOT = sandbox_root
        self.shell = shell_rt
        self.fetch = self.ctx.fetch
    def run(self, goal, st=None, user_msg=None, max_steps=30):
        st = st or State()
        self._sid = st.sid
        st.d["goal"] = st.d["goal"] or goal
        st.d["status"] = "running"
        g = PlanGraph(st.d.get("plan_graph"))
        if not g.nodes:                       # бутстрап: первый узел отдаёт планирование модели
            g.add("понять цель и предложить план")
        for i in range(max_steps * 3):          # ходим по графу, а не по счётчику
            node = g.next()
            if node is None:
                if g.done:
                    st.d["status"] = "done"
                break
            step = {"i": i, "node": node["id"], "t": time.time(), "status": "running"}
            st.d["steps"].append(step)
            try:
                context = self.ctx.build(st, user_msg if i == 0 else None)
                context += f"\n\nТЕКУЩИЙ ШАГ: {node['text']}"
                act = self.model.think(context)
                step["action"] = act
                out = self._do(act)
                step["obs"], step["status"] = out, "done"
                st.d["ctx"].append(f"{node['id']}:{json.dumps(act, ensure_ascii=False)[:300]} -> {str(out)[:300]}")
                if act.get("plan"):
                    for p in act["plan"]:
                        if not any(n["text"] == p for n in g.nodes.values()):
                            g.add(p)
                if act.get("done") and not g.ready():
                    pass
                g.mark(node["id"], "done")
            except Exception as e:
                step["status"], step["err"] = "failed", f"{type(e).__name__}: {e}"
                g.mark(node["id"], "failed")
                if g.nodes[node["id"]]["status"] == "failed":
                    st.d["status"] = "failed"
            st.d["plan_graph"] = g.to_list()
            _audit_step({"sid": st.sid, "goal": st.d["goal"], **step})
            st.save()
            if st.d["status"] == "failed":
                break
        return st
    def _do(self, act):
        outs = []
        if act.get("unknown"):                      # явная дыра от модели
            log_hole(act["unknown"], "model_unknown", getattr(self, "_sid", "?"))
            outs.append(f"(дыра записана: {act['unknown'][:80]})")
        if act.get("fetch") and self.fetch:
            hits = self.fetch.search(act["fetch"], topk=3)
            if not hits or all(s < 1e-9 for _i, s, _m in hits):
                log_hole(act["fetch"], "empty_fetch", getattr(self, "_sid", "?"))
                outs.append("(память пуста по запросу — дыра записана)")
            for _i, _s, m in hits:
                outs.append(f"[{m.get('provenance',{}).get('src')}] {m.get('raw','')[:400]}")
        if act.get("say") and UNK_RE.search(act["say"]):   # «не знаю» в речи
            log_hole(act["say"][:200], "say_unknown", getattr(self, "_sid", "?"))
        if act.get("shell"):
            sh = act["shell"]
            out_s = self.shell.execute(sh["cmd"], **sh.get("kw", {}))
            if isinstance(out_s, dict) and out_s.get("ok") is False:
                raise SandboxError(out_s.get("error", "sandbox ok:False"))
            outs.append(out_s)
        return "\n".join(str(o) for o in outs)[:1500] or "(нет наблюдения)"

class SandboxError(RuntimeError):
    """Песочница вернула ok:False — шаг считается сорванным (ретрай по месту)."""

class Digest:
    """НОЧНОЕ ПИЩЕВАРЕНИЕ: логи шагов + диалоги -> (а) опыт в corpus_add ->
    storage.py --out data/store/ru_agent + index.py -> fetchable-память;
    (б) трассы (цель->действие->наблюдение) -> data/agent/digest для trace_gen."""
    def __init__(self, out_dir=f"{AGENT}/digest"):
        self.out = out_dir
        os.makedirs(self.out, exist_ok=True)
    def run(self, logs=f"{AGENT}/logs/steps.jsonl"):
        if not os.path.exists(logs):
            return "пусто"
        exp_f = f"{T3}/data/corpus_add/agent_experience_{time.strftime('%Y%m%d')}.jsonl"
        traces, n_exp = [], 0
        with open(exp_f, "a") as ef:
            for line in open(logs):
                r = json.loads(line)
                if r.get("status") != "done":
                    continue
                act = r.get("action", {})
                parts = [(act.get("say") or "").strip()]
                sh = act.get("shell") or {}
                if sh.get("cmd") in ("write", "write_file", "echo") and sh.get("kw", {}).get("text"):
                    parts.append(str(sh["kw"]["text"])[:2000])
                obs = (r.get("obs") or "").strip()
                if obs and obs != "(нет наблюдения)":
                    parts.append("наблюдение: " + obs[:600])
                txt = "\n".join(p for p in parts if p)
                if len(txt) > 60:
                    ef.write(json.dumps({"text": txt[:4000]}, ensure_ascii=False) + "\n")
                    n_exp += 1
                traces.append({"goal": r.get("goal"), "action": act, "obs": (r.get("obs") or "")[:500]})
        dig = f"{self.out}/digest-{time.strftime('%Y%m%d-%H%M')}.jsonl"
        with open(dig, "w") as f:
            for t in traces:
                f.write(json.dumps(t, ensure_ascii=False) + "\n")
        return (f"опыт: {n_exp} записей -> {exp_f}; трасс: {len(traces)} -> {dig}. "
                f"Дальше: storage.py --in {exp_f} --out data/store/ru_agent && index.py")

def demo():
    """Сквозной тест каркаса на двойнике: цель -> план -> действие -> дыра -> сбой-ретрай -> done."""
    fetch = None
    try:
        from fetch_rt import FetchRT
        store = f"{T3}/data/store/ru_classics"
        if os.path.exists(store):
            fetch = FetchRT(store)
    except Exception as e:
        print("fetch недоступен, демо без памяти:", e)
    script = [
        {"say": "начинаю", "fetch": "охота на мамонта в древней Руси",
         "shell": None, "plan": ["найти", "записать"], "done": False, "unknown": None},
        {"say": "этого я не знаю: когда изобрели порох в Азии", "fetch": None,
         "shell": {"cmd": "write", "kw": {"path": "note.txt", "text": "итог: ..."}},
         "plan": [], "done": False, "unknown": "дата изобретения пороха в Азии"},
        {"say": "готово", "fetch": None, "shell": None, "plan": [], "done": True, "unknown": None},
    ]
    loop = Loop(StubModel(script), ContextManager(fetch))
    st = loop.run("проверить каркас агента")
    print("статус:", st.d["status"], "| шагов:", len(st.d["steps"]), "| сессия:", st.sid)
    d = Digest()
    print("дайджест:", d.run())
    if os.path.exists(HOLES):
        print("дыр записано:", sum(1 for _ in open(HOLES)))

if __name__ == "__main__":
    demo()
