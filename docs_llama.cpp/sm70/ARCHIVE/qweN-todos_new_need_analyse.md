# ⚠️ Анализ 2026-12-03 (составлен ПО КОДУ v1.1.0-порта `7dir__llama.cpp_v1.1.0.git`, read-only-аудит)

> Статус файла: **исходный чат-план (2026-11-30, под старый форк). Полезное вынесено в SPEC —
> задачи T27/T28 (START/SPEC-sm70.md, Layer 10); задачи ПЛАНА, не выполнялись.**
> Вывод: ~70% предложений уже закрыто портом/стоком. Живое — только два пункта.

| Блок чат-плана | Статус по коду v1.1.0-порта |
|---|---|
| Блок 1: GQA для D256 {2,4,6,8,16} | **Уже работает (prefill)**: `ggml_cuda_sm70_d256_supported()` принимает любой делимый ratio (`Q->ne[2] % K->ne[2]==0`). Ограничен только **decode-TC гейт `gqa_d==6||gqa_d==8`** (`fattn-sm70-d256.cu`). → **T27** |
| Блок 2: D128 WMMA | **Не нужен**: стоковый `fattn-mma-f16` v1.1.0 поддерживает Volta (`fattn.cu` `cc==GGML_CUDA_CC_VOLTA` + GQA-тайлинг; `fattn-mma-f16.cuh` `__CUDA_ARCH__==GGML_CUDA_CC_TURING`). Проверка perf на D128-моделях = зона HUMAN-гейтов G03/G05 |
| Блок 3: кратность 256 MoE | **Премисса неверна**: блок Q4_K/Q5_K = 32 elem (QK_K), не 256; сток падает громко (GGML_ASSERT), не «тихий NaN». Ваши n_ff (1536/1024) делятся. Опц. — pre-flight warning (низкий приоритет, в T27 warn) |
| Блок 4: гибридная выгрузка | **Сток уже на месте**: `-ot "exps=CPU"` (`common/arg.cpp parse_tensor_buffer_overrides`), `MAP_POPULATE` + lazy-диапазоны (`llama-mmap.cpp:719`). pinned-WC — микро-оптимизация (опц., низкий приоритет) |
| Блок 5: SM70_DUMP + тесты | Диагностика **уже есть и богаче**: `SM70_DUMP` (8 мест) + `sm70_d256_probe()` (ACCEPT/REJECT + причина на каждом гейте) + `LLAMA_SM70_D256_DEBUG`. **Реальный пробел — harness**: `verify/sm70_verify.cu:156` хардкодит Qwen3.8-27B (hkv=4, heads_q=24, gqa=6, D=256); gqa=8/16 не верифицированы. → **T28** |
| CMake-секция | **Реализовано**: `build/CMakeCache.txt` — `CMAKE_CUDA_ARCHITECTURES=70-real`, Release, GRAPHS=ON, FA_QUANTS=all (70-real точнее, чем предложено) |
| NUMA-секция | Информационная (1920X = одна NUMA-зона), кода нет |

**Итог — что реально осталось (приоритеты):**
1. **T28**: кейсы gqa=8/16 в `verify/sm70_verify.cu` (prefill; опц. decode) — **перед** запуском Qwen3.6-35B / GLM-4 / Gemma-3.
2. **T27**: `|| gqa_d == 16` в decode-TC гейте (1 строка) — только если TC-decode gqa=16 моделей в планах.
3. HUMAN: прогон qwen3.6-35b + qwen3-8b `-sm tensor` (pp512/tg128, NaN-скан) — территория G03/G05 из SPEC.

---

# Исходный чат-план (2026-11-30) — ниже без изменений (пометки «УСТАРЕЛО» добавлены 2026-12-03)

TODO
Отлично, что уточнили — это снимает один блок проблем и добавляет нюанс по компиляции. Разбираю по пунктам.

## 📌 Уточнение по NUMA на Threadripper 1920X

Вы правы: у 1920X **единый memory controller и единая NUMA-зона** (в отличие от 2990WX или EPYC). Все 12 ядер и 32 ГБ DDR4-2400 — в одном пуле, PCIe-lanes тоже идут через единый корневой комплекс. Поэтому:

- **Блок 4.1 упрощается**: `cudaHostAllocPortable` достаточно, никакой `numactl`-биндинг не нужен. Pinned memory будет равнодоступна обоим V100 через NVLink/PCIe.
- **6 потоков (`-t 6` / `-tb 6`)** — оптимально для вашей конфигурации. Оставшиеся 6 ядер (12 потоков из 24) свободны для ОС, NVLink-демонов и фоновых задач. Для MoE-routing на CPU этого более чем хватает.

---

## ⚠️ Про блок "обрезка > sm_70" — НЕ РЕКОМЕНДУЮ резать руками

**Короткий ответ:** не добавляйте такой блок в ТЗ. Используйте CMake-флаги.

**Почему:**
1. В `llama.cpp v1.1.0` диспетчер внимания и GGML-ядра используют **общие utility-функции** (reduce, transpose, warp shuffle), которые могут неявно опираться на SM80+ инструкции (например, `__shfl_sync` с расширенной семантикой). Ручное вырезание сломает фолбэки.
2. Вы потеряете возможность мерджить апстрим-коммиты — каждый pull будет конфликтовать.
3. V100 (SM70) всё равно не исполнит SM80+ код — драйвер просто не загрузит эти ядра. Экономия времени компиляции минимальна.

**Правильный путь — через CMake-флаги:**
```bash
cmake -DGGML_CUDA=ON \
      -DGGML_CUDA_NO_SM80=ON \
      -DGGML_CUDA_NO_SM86=ON \
      -DGGML_CUDA_NO_SM89=ON \
      -DCMAKE_CUDA_ARCHITECTURES="70" \
      ...
```
Это безопасно, официально поддерживается и даёт тот же эффект: компилируются только ядра для SM70, бинарник легче, сборка быстрее.

Если агент настаивает на "обрезке кода" — пусть сначала проверит, что после удаления файлов из `ggml/src/ggml-cuda/` (например, `fattn-sm80-*.cu`) проект всё ещё собирается и проходит `verify/sm70_verify.cu` без NaN. В 90% случаев это **не работает**.

---

## 📋 ИТОГОВЫЙ TODO (финальная версия)

### 🔹 БЛОК 1: Расширение GQA для D256
> ⚠️ УСТАРЕЛО (2026-12-03): prefill D256 уже принимает любой делимый ratio; живое — только decode-TC гейт → вынесено в **T27** (SPEC Layer 10).

**Файлы:**
- `ggml/src/ggml-cuda/fattn.cu` (диспетчер)
- `ggml/src/ggml-cuda/fattn-sm70-d256.cu`
- `ggml/src/ggml-cuda/fattn-sm70-d256-decode.cuh`
- `ggml/src/ggml-cuda/fattn-sm70-d256-kernel.cuh`

**Логика:**
```cpp
// В fattn.cu, функция ggml_cuda_flash_attn_ext_sm70():
int gqa_ratio = hparams.n_head / hparams.n_head_kv;
// БЫЛО: if (gqa_ratio != 6) return fallback;
// СТАЛО:
static const int allowed_ratios[] = {2, 4, 6, 8, 16};
bool supported = false;
for (int r : allowed_ratios) if (gqa_ratio == r) { supported = true; break; }
if (!supported) {
    if (getenv("SM70_DUMP")) 
        fprintf(stderr, "[SM70] skip D256: gqa_ratio=%d not in {2,4,6,8,16}\n", gqa_ratio);
    return fallback;
}
// + проверка: n_head_kv % n_devices == 0 (для tensor split)
```

**Примеры моделей:**
| Модель | head_dim | n_head_kv | gqa_ratio | Ожидание |
|---|---|---|---|---|
| Qwen3.8-27B | 256 | 4 | 6 | ✅ уже работает |
| Qwen3.6-35B-A3B | 256 | 8 | 16 | ✅ после патча |
| GLM-4-32B | 256 | 4 | 8 | ✅ после патча |
| Gemma 3 27B (global) | 256 | 4 | 8 | ✅ после патча |

**Проверка:**
```bash
SM70_DUMP=1 ./llama-server -m qwen3.6-35b-a3b-q4_k_m.gguf -sm tensor -ngl 99
# В логе должно быть: "[SM70] using D256 kernel, gqa_ratio=16"
# НЕ должно быть: "skip D256"
```

---

### 🔹 БЛОК 2: Поддержка D128 на SM70 (WMMA)
> ⚠️ УСТАРЕЛО (2026-12-03): D128 покрывает стоковый `fattn-mma-f16` v1.1.0 (есть путь для Volta). Патч не нужен; осталась HUMAN-проверка perf (G03/G05).

**Файлы:**
- `ggml/src/ggml-cuda/fattn.cu`
- `ggml/src/ggml-cuda/fattn-wmma-f16.cu` (или `fattn-sm70-wmma.cu` в вашей ревизии)
- `src/llama-model.cpp` (диагностика KV-голов)

**Логика:**
```cpp
// В диспетчере fattn.cu:
if (cc == 700 && head_dim == 128) {
    // Убедиться, что вызывается WMMA-путь, а не fattn-vec
    // WMMA требует head_dim % 16 == 0 (для V100 это всегда true при D=128)
    return ggml_cuda_flash_attn_ext_wmma_f16(...);
}

// В llama-model.cpp, при LLAMA_SPLIT_MODE_TENSOR:
if (hparams.n_head_kv % n_devices != 0) {
    fprintf(stderr, "[WARN] n_head_kv=%d not divisible by n_devices=%d. "
                    "Tensor split may degrade or fallback.\n",
            hparams.n_head_kv, n_devices);
    // НЕ GGML_ASSERT — просто warning
}
```

**Примеры моделей:**
| Модель | head_dim | n_head_kv | Делимость на 2 |
|---|---|---|---|
| Qwen3-4B | 128 | 8 | ✅ (4+4) |
| Qwen3-8B | 128 | 8 | ✅ (4+4) |
| Mistral Small 24B | 128 | 8 | ✅ (4+4) |
| Nemotron 3.5 30B-A3B | 128 | 8 | ✅ (4+4) |

**Проверка:**
```bash
./llama-server -m qwen3-8b-q4_k_m.gguf -sm tensor -ngl 99 -ctk q4_0 -ctv q4_0
# Проверить pp512 и tg128 — должны быть на уровне WMMA, не vec-fallback
```

---

### 🔹 БЛОК 3: Защита кратности 256 для MoE в tensor split
> ⚠️ УСТАРЕЛО (2026-12-03): блок Q4_K/Q5_K = 32 elem (не 256); сток падает громко (assert), не тихий NaN. Осталось опц.: pre-flight warning (низкий приоритет, учтено в T27).

**Файлы:**
- `ggml/src/ggml-cuda/ggml-cuda.cu` (функция разделения тензоров)
- `src/llama-model.cpp` (логика `LLAMA_SPLIT_MODE_TENSOR`)

**Формула безопасного сплита:**
```cpp
// Для 3D-тензоров MoE: ffn_gate_exps, ffn_up_exps, ffn_down_exps
// shape: [n_embd, n_ff, n_experts] или [n_experts, n_ff, n_embd]

size_t blck_size = 256;  // QK_K для Q4_K / Q5_K / IQ4_XS
if (tensor->type == GGML_TYPE_Q4_0 || tensor->type == GGML_TYPE_Q8_0) {
    blck_size = 32;
}

// Делим по оси ne[1] (обычно n_ff):
size_t total = tensor->ne[1];
size_t per_device = total / n_devices;
size_t aligned = (per_device / blck_size) * blck_size;

if (aligned == 0) {
    // Ось слишком мала — не режем, реплицируем или режем по другой оси
    if (getenv("SM70_DUMP"))
        fprintf(stderr, "[SM70] tensor %s axis=1 size=%zu < blck=%zu, replicating\n",
                tensor->name, total, blck_size);
    return REPLICATE_MODE;
}

// Проверяем остаток:
if (total % blck_size != 0) {
    fprintf(stderr, "[WARN] tensor %s axis=1 size=%zu not aligned to %zu. "
                    "MoE may produce NaN. Consider re-quantizing.\n",
            tensor->name, total, blck_size);
}
```

**Примеры моделей с потенциальной проблемой:**
| Модель | n_ff | Делится на 256? | Риск |
|---|---|---|---|
| Qwen3.6-35B-A3B | 1536 | ✅ (6×256) | Низкий |
| Nemotron 3.5 30B-A3B | 1024 | ✅ (4×256) | Низкий |
| Gemma 4 MoE | 2048 | ✅ (8×256) | Низкий |
| Кастомные UD-Q4_K_XL | varies | ⚠️ может не делиться | Высокий |

**Проверка:**
```bash
./llama-server -m qwen3.6-35b-a3b-ud-q4_k_xl.gguf -sm tensor -ngl 99
# НЕ должно быть: CUDA error: misaligned address
# НЕ должно быть: GGML_ASSERT failed at ggml-cuda.cu:XXXX
# Прогнать 100 токенов, проверить отсутствие NaN в выводе
```

---

### 🔹 БЛОК 4: Гибридная выгрузка (упрощённый, без NUMA)
> ⚠️ УСТАРЕЛО (2026-12-03): `-ot "exps=CPU"` и MAP_POPULATE-логика — сток v1.1.0 уже на месте. pinned-WC — микро-оптимизация (опц., низкий приоритет).

**Файлы:**
- `ggml/src/ggml-cuda/ggml-cuda.cu` (выделение pinned memory)
- `src/llama-mmap.cpp`
- `src/llama-model-loader.cpp`

**Логика:**
```cpp
// При выгрузке MoE-экспертов в CPU (-ot "exps=CPU"):
void* host_ptr;
cudaError_t err = cudaHostAlloc(&host_ptr, size, 
    cudaHostAllocPortable | cudaHostAllocWriteCombined);
// cudaHostAllocWriteCombined — ускоряет чтение GPU→CPU (для весов, не для активаций)

if (err != cudaSuccess) {
    fprintf(stderr, "[WARN] cudaHostAlloc failed, falling back to malloc\n");
    host_ptr = malloc(size);
}
```

**Для mmap N-gram таблиц:**
```cpp
// В llama-mmap.cpp, функция llama_mmap::llama_mmap():
// Убедиться, что используется MAP_POPULATE только для малых файлов,
// для крупных таблиц — ленивая загрузка (page fault on access)
int flags = MAP_SHARED;
if (file_size < 2ULL * 1024 * 1024 * 1024) {  // < 2 ГБ
    flags |= MAP_POPULATE;  // предзагрузка в RAM
}
// Иначе — без MAP_POPULATE, пусть ядро грузит страницы по требованию
```

**Проверка:**
```bash
# Запустить Qwen3.6-35B с частичной выгрузкой:
./llama-server -m qwen3.6-35b-a3b-q4_k_m.gguf \
    -sm tensor -ngl 30 -ot "exps=CPU" \
    -t 6
# Мониторить:
watch -n 1 nvidia-smi  # VRAM ~28 ГБ
watch -n 1 free -h     # RAM ~8-12 ГБ
# pp512 должен быть > 50 tok/s (PCIe 3.0 x8 + NVLink)
```

---

### 🔹 БЛОК 5: Диагностика и тесты
> ⚠️ ЧАСТИЧНО УСТАРЕЛО (2026-12-03): SM70_DUMP + probe уже есть (богаче). Живое — только кейсы gqa=8/16 в harness → вынесено в **T28** (SPEC Layer 10).

**Файлы:**
- `ggml/src/ggml-cuda/fattn.cu` (SM70_DUMP)
- `verify/sm70_verify.cu`
- `verify/run.sh`

**Расширение SM70_DUMP:**
```cpp
// В fattn.cu, перед каждым return fallback:
if (getenv("SM70_DUMP")) {
    fprintf(stderr, "[SM70] skip D256: head_dim=%d, gqa_ratio=%d, "
                    "window_size=%d, cc=%d\n",
            head_dim, gqa_ratio, window_size, cc);
}
```

**Добавить в `verify/sm70_verify.cu`:**
```cpp
// Тест-кейсы для новых gqa_ratio:
struct TestCase {
    int head_dim, n_head, n_head_kv, gqa_ratio;
};
TestCase cases[] = {
    {256, 32, 16, 2},
    {256, 32, 8,  4},
    {256, 24, 4,  6},  // Qwen3.8-27B
    {256, 32, 4,  8},
    {256, 32, 2,  16}, // Qwen3.6-35B-A3B
    {128, 32, 8,  4},  // Qwen3-8B
};

for (auto& tc : cases) {
    run_flash_attn_test(tc.head_dim, tc.n_head, tc.n_head_kv);
    // Проверить: abs(output - ref) < 1e-3, нет NaN
}
```

**Проверка:**
```bash
cd verify && ./run.sh
# Все тесты должны пройти без NaN, расхождение с CPU f32 < 1e-3
```

---

## 🎯 ФИНАЛЬНЫЙ ПЛАН ПЕРЕДАЧИ АГЕНТУ
> ⚠️ УСТАРЕЛО (2026-12-03): порядок больше не действует — актуальный план: **T27/T28** (START/SPEC-sm70.md, Layer 10).

**Порядок (строго по одному блоку):**

1. **Блок 5.1** (SM70_DUMP) — 15 минут, даёт видимость
2. **Блок 1** (GQA для D256) — самый быстрый выигрыш для Qwen3.6-35B и Gemma 3
3. **Блок 3** (кратность 256) — критично для MoE, без этого UD-кванты падают
4. **Блок 2** (D128) — проверка, что ничего не сломалось для Qwen3-8B
5. **Блок 4** (гибридная выгрузка) — опционально, если нужна `-ot "exps=CPU"`

**Промпт для агента (добавить в начало):**
> "Внимание: целевое железо — 2×Tesla V100 SXM2 16GB (SM70, WMMA), Threadripper 1920X (единая NUMA), 32 ГБ DDR4. Компиляция через `-DCMAKE_CUDA_ARCHITECTURES=70`. НЕ резать код для sm_80+ вручную — использовать CMake-флаги. Все патчи должны проходить `verify/sm70_verify.cu` без NaN. При работе с MoE в tensor split использовать формулу `(total / blck_size) * blck_size` для выравнивания, где `blck_size=256` для Q4_K/Q5_K и `blck_size=32` для Q4_0."

**Финальная проверка после всех блоков:**
```bash
# 1. Сборка
cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=70 \
      -DGGML_CUDA_NO_SM80=ON -DGGML_CUDA_NO_SM86=ON -DGGML_CUDA_NO_SM89=ON
cmake --build build --config Release -j 24

# 2. Тесты
cd verify && ./run.sh

# 3. Реальные модели
SM70_DUMP=1 ./build/bin/llama-server \
    -m /models/qwen3.6-35b-a3b-ud-q4_k_xl.gguf \
    -sm tensor -ngl 99 -t 6 -c 8192 \
    -ctk q4_0 -ctv q4_0

# Ожидание:
# - В логе: "[SM70] using D256 kernel, gqa_ratio=16"
# - pp512 > 100 tok/s
# - tg128 > 40 tok/s
# - Нет NaN, нет GGML_ASSERT, нет CUDA errors
```

Если агент сделает всё по этому плану — вы получите стабильный инференс всех современных MoE и плотных моделей на ваших V100 без единого краша.
