# Тритон-рантайм (triton-rt)

Нативная интеграция Т-3 в llama.cpp (движок ollama). Все бэкенды из коробки: Metal (Apple), CUDA (NVIDIA), ROCm (AMD), Vulkan, CPU-SIMD (NEON/AVX2).

## Что есть

- **Архитектура t3** (`src/models/t3.cpp`): стандартный llama-блок (RMSNorm, SwiGLU, GQA, RoPE-NEOX), но:
  - **луп из конфига GGUF** — слои [z0,z1) проходят `passes` раз с переиспользованием ВЕСОВ (не копий), каждый проход со СВОИМ независимым KV-слотом (точная семантика боевого лупа);
  - **параметризована размером** — любая Т-3 (1B/3B/30B) из конфига block_count и т.д.
- **Конфиг в метаданных GGUF** (export_gguf.py пишет):
  - `t3.loop.z0=8, t3.loop.z1=31, t3.loop.passes=3`
  - `t3.capsule.z0=15, t3.capsule.z1=28, t3.capsule.rank=16` (слоты капсул — резерв, см. TODO)
- **Файл 6 ГБ вместо 12.5** (38 весов, не 84 копии).

## Сборка

```bash
git clone --depth 1 https://github.com/ggml-org/llama.cpp
cd llama.cpp
git apply /path/to/t3/triton/llama-cpp-t3.patch   # arch t3 + rope + reuse в llama-model.cpp
cp /path/to/t3/triton/t3.cpp src/models/          # модель t3
cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=ON   # или CUDA/ROCm на других ОС
cmake --build build -j --target llama-cli
```

## Патч (4 точки)

1. `src/llama-arch.h` — enum `LLM_ARCH_T3`
2. `src/llama-arch.cpp` — имя "t3"
3. `src/models/models.h` — класс `llama_model_t3`
4. `src/llama-model.cpp` — фабрика + rope NEOX для T3
5. `src/models/t3.cpp` — сама модель

## Экспорт весов

```bash
python export_gguf.py <out.gguf>   # arch=t3, 38 блоков, t3.loop/capsule в метаданных
llama-cli -m out.gguf -ngl 99      # Metal; на NVIDIA/AMD тот же файл
```

## Замеры (M5 Max, Metal)

| Версия | Файл | Decode |
|---|---|---|
| llama arch, 84 физ. блока, TQ2_0 | 1.8 ГБ | 124 ток/с |
| **t3 arch, 38 весов, луп из конфига** | 6 ГБ | **38 ток/с** |

## TODO

- **Нативные капсулы**: слоты A/B (ранг 16) в графе `build_ffn` слоёв 15-28, загрузка из отдельного GGUF-файла (как LoRA-adapter), swap без перезагрузки ствола. Конфиг уже в метаданных.
- Паритет логитов t3-vs-MLX на зрелом стволе (критерий как у C-декода).
- Квантование TQ2_0 нативного t3.gguf.
