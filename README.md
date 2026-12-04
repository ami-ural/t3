# Т-3 — нативно-тернарная LLM 3B (умения в весах, знания в капсулах/на диске)

Тернарная модель 3.00B (38×2560, GQA 20/4, окно 4096, словарь 120K) + рантайм.
Факты хранятся не в весах, а в сменных **капсулах** (2.2 МБ, ранг 16, слои 15–28) и на диске (fetch/BM25).

## Что где лежит (рабочее ядро)

**Обучение (тренер):**
- `src/train_t3.py` — тренер (MLX, Muon+AdamW, WSD, луп-зона 8–30).
- `manifest/t3_v2.json` — конфиг прогона. `checkpoints/t3_v2/` — чекпоинты (resume_a/b), экспорты.
- `start_train.sh` / `stop_train.sh` / `restart_train.sh` — управление тренером.
- `data/` — корпус, traces_v3, шарды, сторы. `tokenizers/bpe_117k/` — словарь.

**Экспорт модели в GGUF (рабочий):**
- `export_model.sh` — **одна команда**: чекпоинт → GGUF (внутри гоняет export_ternary + export_gguf, CPU, ~35с).
- `export_ternary.py` — чекпоинт (латенты) → `ternary_export.npz` (тернарные веса fp16).
- `export_gguf.py` — npz → GGUF (arch=t3, нативный луп, BOS+токенизатор). Аргумент 2 = passes (3 = боевой луп, 1 = однопроходный).
- `export_capsule_packed.py` — капсула npz → `.t3cap` (T3CAP02, 2 бит/вес).
- `export_registry_cpp.py` — `registry.json` → `registry.bin` (BM25-роутинг доменов).
- `export_store_cpp.py` — стор → `store.bin` (для тритона).

**Рантайм Тритон (C++/llama.cpp форк, один бинарник = каркас+движок):**
- `vendor/llama.cpp/` — форк (arch=t3, капсульные слоты, луп). Сборка: `cmake --build build2 --target triton-server`.
- `vendor/llama.cpp/build2/bin/triton-server` — сервер. `logits-dump` — паритет-проба.
- `triton/` — патч форка + README.

**Рантайм MLX (эталонная арифметика обучения):**
- `delta_lab.py` — печка капсул (`bake`), пробы, KVSession (инференс).
- `t3_cpu_server.py` (+`t3_engines.py`, `t3_engine.py`) — сервер MLX/C, движки auto|mlx|cpu.
- `domains.py`, `store_search.py` — реестр доменов, BM25.
- `probe_logits_mlx.py`, `probe_reference_np.py` — паритет-инструменты (Политика §5).

**CPU-рантайм (C, без GPU):** `t3_cpu_infer.c`, `tern_neon.c`/`tern_x86.c`, `t3_*.h`, `Makefile`, `export_cpu.py`.

**Агентский каркас:** `agent_core.py`, `storage.py`, `index.py`, `fetch_rt.py`, `shell_rt.py`, `ingest.py`, `ingest_watcher.py`.

**Капсулы:** `deltas/` (registry + .npz + .t3cap), `delta_docs/` (исходники документов).

**Документация:** `Журнал.md` (хроника), `ДОКУМЕНТ_ПЕРЕДАЧИ.md`, `Т3_Архитектура_полная.md`, `Т-3_спецификация_v2.1.md`, `Политика_обучения_Т3.md`, `Инструменты.md` (реестр решений), `Замысел_Т250_архитектура.md`.

`Временное/` — архив старых экспериментов/скриптов (в git не идёт).

## Рабочий цикл (за что хвататься)

```bash
PY=/Users/roman/Резонанс/.venv312/bin/python

# 1. Экспорт модели (свежий чекпоинт -> GGUF) ОДНОЙ командой
./export_model.sh          # -> checkpoints/t3_v2/t3-native.gguf (passes=3, боевой луп)
./export_model.sh 1        # passes=1 (однопроходный); второй аргумент = свой путь
# (внутри: export_ternary.py -> export_gguf.py, CPU-форсированно, тренер не трогает)

# 2. Запечь капсулу домена
$PY delta_lab.py bake --doc delta_docs/doc417.txt --steps 250 --ste --pack --maxratio 0 \
    --probes 417 --out deltas/pr417.npz
$PY export_capsule_packed.py deltas/pr417.npz deltas/pr417.t3cap
$PY export_registry_cpp.py deltas/registry.json deltas/registry.bin

# 3. Сервинг (Тритон)
vendor/llama.cpp/build2/bin/triton-server -m checkpoints/t3_v2/t3-native.gguf \
    --port 8476 -ngl 99 -c 4096 --registry deltas/registry.bin --store data/store_slice_lenta_dir
curl -X POST localhost:8476/answer -d '{"question":"...","temp":0}'

# 3б. Сервинг (MLX, эталон)
$PY t3_cpu_server.py --engine mlx --port 8377

# 4. Тренер
./start_train.sh   # / ./stop_train.sh
```

## Паритет (перед поставкой, Политика §5)
```bash
$PY probe_logits_mlx.py "0,2043,..."                     # логиты MLX
vendor/llama.cpp/build2/bin/logits-dump -m checkpoints/t3_v2/t3-native.gguf \
    --ids 0,2043,... --out /tmp/g.f32 -ngl 0             # логиты ggml -> сравнить cos >= 0.9999
```
