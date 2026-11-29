# Тритон-рантайм (triton-rt)

Нативная интеграция Т-3 в llama.cpp (движок ollama). Один бинарник = вычислитель (ggml, все бэкенды: Metal/CUDA/ROCm/Vulkan/CPU-SIMD) + каркас (fetch, домены, эпистемика) на C++ + модель (GGUF). Никакого Python в проде.

## Архитектура (решение заказчика 29.11)

**Сервер = каркас.** `triton-server` — один процесс: принимает HTTP-запрос, сам внутри дёргает вычислитель, исполняет fetch-контур, swap'ит домены. Не надстройка над ollama — ollama как продукт не участвует; взят llama.cpp (её движок) и допилен.

```
скачал triton-server + model.gguf → запустил → встало всё разом
```

## Компоненты

| Файл | Что |
|---|---|
| `triton-server.cpp` | Сервер-каркас на llama.cpp API: /answer /think /capsule /health, fetch-контур (детект `<|fetch|>` id 3, сбор запроса до id 4, хук BM25), swap капсулы |
| `t3.cpp` | Модель t3 в llama.cpp: луп из конфига GGUF + **нативные тернарные капсулы** (слоты A/B в графе) |
| `llama-cpp-t3.patch` | Патч форка: регистрация arch t3 (enum/имя/класс/фабрика/rope NEOX), reuse-колбэк KV, запас узлов графа, C API капсулы |

## Модель t3 (в `src/models/t3.cpp` форка)

- Стандартный llama-блок (RMSNorm, SwiGLU, GQA, RoPE-NEOX), параметризован размером (любая Т-3: 3B/30B из конфига GGUF).
- **Луп из конфига**: `t3.loop.z0/z1/passes` в метаданных. Веса 38 физ. слоёв переиспользуются, n_layer_all=84 логических проходов, КАЖДЫЙ проход со СВОИМ независимым KV (точная семантика боевого лупа).
- **Капсулы нативно**: загрузчик T3CAP02, тензоры A{K,r}/B{r,N} f16 (alpha вшиты), применение в графе `y += B@(A@x)` на gate/up/down слоёв 15–28 (физ. слой, все проходы лупа).

## Капсулы T3CAP02 (наши, 2.2 МБ — не LoRA)

llama.cpp LoRA хранит A/B в fp16 → капсула 13 МБ (×8 раздувание). Мы сделали **свой формат**:
- `export_capsule_packed.py`: дельта npz → T3CAP02 (2 бит/вес, 4/байт, alpha fp16). pr417 = **2.11 МБ**.
- Файл: `"T3CAP02"` + u32 rank + u32 nlayers + per (слой, mat 0=gate 1=up 2=down): A pk2 [r,K/4], Aα [r], B pk2 [r,N/4], Bα [N].
- Swap в сервере: `llama_t3_capsule_load/clear` (публичный C API) — мс, без пересоздания контекста, KV диалога жив.

## Сборка

```bash
git clone --depth 1 https://github.com/ggml-org/llama.cpp && cd llama.cpp
git apply /path/to/triton/llama-cpp-t3.patch
cp /path/to/triton/t3.cpp src/models/
cp -r /path/to/triton/triton-server.cpp examples/triton-server/  # + CMakeLists (в README форка)
cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=ON   # или CUDA/ROCm
cmake --build build -j --target triton-server
```

## Замеры (M5 Max, Metal)

| Конфиг | Файл | Decode |
|---|---|---|
| llama-arch, 84 физ. блока, TQ2_0 | 1.8 ГБ | 124 ток/с |
| t3-arch, 38 весов, луп из конфига | 6 ГБ | 38 ток/с |
| t3 + капсула pr417 (swap) | +2.11 МБ | работает |

## Открыто (порядок)

1. **BM25 внутри сервера** (порт index.py на C++): загрузка стора при старте, поиск при fetch, подстановка `<|memory|>`-чанка с provenance.
2. Сэмплер temp/top-k через llama_sampler_chain (сейчас greedy).
3. Паритет логитов t3-vs-MLX на зрелом стволе.
4. Квант TQ2_0 нативного t3.gguf.
5. Кросс-платформенные прогоны (CUDA/ROCm — не тестированы на железе).
