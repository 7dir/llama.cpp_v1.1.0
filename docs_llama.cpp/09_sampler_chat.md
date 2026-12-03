# 09. Функциональный слой 1: сэмплирование, chat-шаблоны, грамматики

Файлы (Pass 4a):

| Файл | Строк | Назначение |
|------|-------|------------|
| `src/llama-sampler.h` | 46 | внутренний API: `llama_sampler_chain`, backend-хелперы |
| `src/llama-sampler.cpp` | 4381 | все встроенные сэмплеры + цепочка + backend-инфраструктура |
| `src/llama-grammar.h` | 213 | структура грамматик, PEG-элементы, триггеры |
| `src/llama-grammar.cpp` | 1857 | парсер GBNF, оптимизации, рантайм (стэки), accept/apply |
| `common/sampling.h` | 134 | `common_sampler` (обёртка для примеров/сервера) |
| `common/sampling.cpp` | 1099 | фабрика цепочки из параметров, sample + grammar-резервация |
| `common/reasoning-budget.cpp` | 315 | сэмплер бюджета reasoning (state machine) |
| `common/json-schema-to-grammar.cpp` | 1097 | JSON Schema -> GBNF |
| `common/llguidance.cpp` | ~260 | опциональный бэкенд LLGuidance (lark-грамматики) |
| `common/chat.h` / `chat.cpp` | 543 / 2075 | chat-шаблоны: jinja, parser, session, tool-calls |
| `common/jinja/` | 10 файлов | собственный Jinja-движок (lexer/parser/runtime/value/caps) |
| `common/parsers/*.cpp` | 20 файлов | "ручные" парсеры вывода под конкретные модели |
| `common/chat-auto-parser*.{h,cpp}` | ~1.5k | дифференциальный автогенератор PEG-парсера |
| `common/peg-parser.{h,cpp}`, `common/chat-peg-parser.*` | ~3k | PEG-машинка инкрементального парсинга вывода |
| `common/arg.cpp` (sampling-часть) | - | CLI-флаги -> `common_params_sampling` |

Этот документ закрывает раздел **`sampling params`** из `llama-server--help.md`
(раздел B) и часть **`example-specific params`** (chat: `--jinja`,
`--chat-template*`, `--reasoning-*`). Серверную обвязку (слоты, HTTP) см. в 11.

---

## 1. Общая схема: три уровня сэмплирования

Сэмплирование в llama.cpp построено на трёх уровнях:

1. **`llama_sampler`** (`src/llama-sampler.cpp`) - низкоуровневая C++-библиотека
   в ядре: интерфейс `llama_sampler_i` + встроенные сэмплеры + цепочка.
   Работает с `llama_token_data_array` (массив `{id, logit, p}`).
2. **`common_sampler`** (`common/sampling.cpp`) - слой для инструментов
   (server/cli/completion): собирает цепочку из `common_params_sampling`,
   добавляет grammar + reasoning-budget и реализует "быстрый/медленный"
   путь с проверкой грамматикой.
3. **Backend sampling** (экспериментально, `--backend-sampling`) - та же цепочка
   выполняется на устройстве (CUDA) как часть ggml-графа, а не на CPU.

```mermaid
flowchart LR
    subgraph CPU["CPU-путь (основной)"]
        L[logits из llama_decode<br/>llama_get_logits_ith] --> A[llama_token_data_array<br/>id, logit, p]
        A --> RB[reasoning-budget<br/>apply/accept]
        RB --> GRM[grammar<br/>apply (опц.)]
        GRM --> CH[chain: penalties dry ... temp]
        CH --> DT[dist / greedy / mirostat<br/>выбирает token]
        DT --> VER{"token проходит<br/>grammar?"}
        VER -- да --> TOK[token]
        VER -- нет, resample --> CH
    end
    subgraph GPU["GPU-путь (--backend-sampling)"]
        L2[logits на устройстве] --> BG[граф сэмплирования<br/>в llama-graph.cpp]
        BG --> BSEL[ggml_build_forward_select<br/>per seq_id / per output]
        BSEL --> BT[sampled token на устройстве]
    end
    TOK --> ACC[llama_sampler_accept<br/>для каждого сэмплера]
    BT -.-> ACC
```

Ключевая идея: **каждый сэмплер = объект с интерфейсом** `llama_sampler_i`.
Цепочка (chain) применяет их по порядку. Большинство сэмплеров только
**фильтруют/трансформируют** массив кандидатов (`logit = -inf` или пересчёт);
последний в цепочке - **терминальный** (`dist`, `greedy`, `mirostat`) -
выбирает конкретный токен (`cur_p->selected`).

После выбора токена вызывается `llama_sampler_accept(chain, token)` -
каждый сэмплер с состоянием обновляет его (история для penalties, стэки
для grammar, EMA для adaptive-p и т.д.).

---

## 2. `llama_sampler`: интерфейс и цепочка

### 2.1 Базовые структуры (`include/llama.h` ~line 241, 1386)

```c
typedef struct llama_token_data {
    llama_token id;   // токен
    float logit;      // log-odds (или -INFINITY = запрещён)
    float p;          // вероятность (заполняется softmax-сэмплерами)
} llama_token_data;

typedef struct llama_token_data_array {
    llama_token_data * data;   // УКАЗАТЕЛЬ: сэмплеры могут двигать указатель
    size_t size;               // (top-k: size = k; top-p: size = last_idx)
    int64_t selected;          // индекс выбранного (ставит терминальный сэмплер)
    bool sorted;               // флаг отсортированности по logit desc
} llama_token_data_array;
```

Служебные примитивы (`llama-sampler.cpp` ~line 136-340):

- `llama_token_data_array_partial_sort(_inplace)` - частичная сортировка.
  Для `npartial > 128` - гистограмма по 128 корзинам на отрезке logits
  [-10, +10]: токены вне корзин, попавших в топ, не сортируются вообще.
  Это основной приём ускорения top-k/top-p на больших словарях (128k+).
- `llama_sampler_softmax_impl(cur_p, do_sort)` - стабильный softmax
  (вычитание max) + опциональная полная сортировка.
- `llama_sample_dist` - выбор по вероятностям через
  `std::discrete_distribution` (итератор по `p`).
- `llama_sampler_temp_impl` - `temp <= 0` -> жадность (остальной словарь -inf);
  иначе `logit /= temp`.
- `ring_buffer<T>` - фиксированная кольцевая буфер (история токенов).
- `get_rng_seed` - `LLAMA_DEFAULT_SEED (-1)` -> `random_device`
  (или системное время, если entropy == 0).

### 2.2 Интерфейс `llama_sampler_i` (`llama.h` ~line 1421)

```c
struct llama_sampler_i {
    // базовые (CPU)
    const char * (*name)  (const struct llama_sampler *);   // может быть NULL
    void         (*accept)(struct llama_sampler *, llama_token);        // NULL ок
    void         (*apply) (struct llama_sampler *, llama_token_data_array *); // ОБЯЗАТЕЛЕН
    void         (*reset) (struct llama_sampler *);                 // NULL ок
    struct llama_sampler * (*clone)(const struct llama_sampler *);  // NULL если ctx==NULL
    void         (*free)  (struct llama_sampler *);                 // NULL если ctx==NULL
    // [EXPERIMENTAL] backend sampling
    bool  (*backend_init)(smpl, buft, n_outputs_max_per_seq);
    void  (*backend_accept)(smpl, ctx, gf, selected_token);
    void  (*backend_apply)(smpl, ctx, gf, llama_sampler_data *);
    void  (*backend_set_input)(smpl);
    void  (*backend_reset)(smpl);
    void  (*copy_state)(const smpl *src, smpl *dst);
};
struct llama_sampler { struct llama_sampler_i * iface; void * ctx; };
```

Обёртка `llama_sampler` = просто `(iface, ctx)`: вся логика в free-функциях
+ struct-контекст. `llama_sampler_init(iface, ctx)` / `llama_sampler_free`
- фабрика/уничтожитель. `llama_sampler_clone` - обязательная операция
(используется при клонировании слотов/цепочек).

### 2.3 Цепочка (`llama_sampler_chain`, `llama-sampler.h`)

```c
struct llama_sampler_chain {
    llama_sampler_chain_params params;   // { bool no_perf }
    bool is_init;                        // вызван ли backend_init (GPU-путь)
    uint32_t n_nodes;                    // размер графа сэмплирования (probe)
    std::vector<info> samplers;          // { bool is_backend; llama_sampler * ptr }
    std::vector<llama_token_data> cur;   // преаллоцированный буфер
    int64_t t_sample_us; int32_t n_sample; // тайминги
};
```

- `llama_sampler_chain_add(chain, smpl)` - допуск только в конец.
- `apply` по цепочке: если `is_init` (backend-режим) - пропускаются все
  `is_backend == true` сэмплеры (они уже в графе); остальные выполняются
  на CPU после графа.
- `llama_sampler_sample(smpl, ctx, idx)` (`llama-sampler.cpp` ~line 912):
  1) если backend-сэмплер уже выбрал токен
  (`llama_get_sampled_token_ith != NULL`) - сразу accept и возврат;
  2) иначе собрать `cur_p` из logits (или из sampled_probs/candidates,
  если backend вернул их) и прогнать `llama_sampler_apply`.
- `clone/free/get/remove/n` - управление элементами цепочки.

```mermaid
flowchart TB
    subgraph chain["llama_sampler_chain (CPU apply)"]
        S0["logit-bias<br/>(фильтр)"] --> S1["penalties<br/>(фильтр+состояние)"]
        S1 --> S2["dry<br/>(фильтр+состояние)"]
        S2 --> S3["top_n_sigma / top_k / typ_p / top_p / min_p<br/>(уменьшение size)"]
        S3 --> S4["xtc<br/>(условное обнуление хвоста)"]
        S4 --> S5["temperature / temp-ext<br/>(трансформ logits)"]
        S5 --> S6["dist (терминальный)<br/>cur_p->selected = i"]
    end
    chain -->|llama_sampler_accept| ACC["каждый сэмплер:<br/>обновить историю/стэки/EMA"]
```

`llama_sampler_empty` - заглушка (no-op): фабрики возвращают её, когда
параметр сэмплера означает "выключено" (например `top_k <= 0`). Так цепочка
остается единообразной, а отключённые сэмплеры не создаются вовсе.

---

## 3. Каталог встроенных сэмплеров

Все - в `src/llama-sampler.cpp`. Фабрики: `llama_sampler_init_*`.
"Backend" = умеет выполняться на устройстве (реализован `backend_apply`).

| Сэмплер | Роль | Состояние | Backend | Ключевые параметры |
|---------|------|-----------|---------|--------------------|
| `logit_bias` | фильтр: bias по списку `(token, bias)`; -inf = ban | нет | да | список пар |
| `penalties` | фильтр: repeat/freq/present по истории | ring_buffer + count | да (1 вывод/seq) | last_n, 3 penalty |
| `dry` | фильтр: штраф за продолжение повтора | ring_buffer, breakers | нет | mult, base, allowed_len, last_n |
| `grammar` | фильтр: маска допустимых токенов (PDA) | стэки, partial UTF-8 | нет | BNF-строка, root |
| `top_k` | обрезка: k первых по logit | нет | да | k |
| `top_p` | обрезка: накопленная вероятн. до p | sort-буфер | да | p, min_keep |
| `min_p` | обрезка: p_i >= p * p_max | нет | да | p, min_keep |
| `typical` | обрезка: локальная энтропия | нет | нет | p, min_keep |
| `top_n_sigma` | фильтр: logit >= max - n*std | нет | нет | n |
| `xtc` | фильтр: с вероятн. p отбросить всё после первого токена с p < threshold | rng | нет | p, t, min_keep, seed |
| `temperature` | трансформ: logit /= temp | нет | да | temp (<=0 -> жадность) |
| `temp_ext` | трансформ: dynatemp по энтропии | нет | да | temp, delta, exponent |
| `adaptive_p` | терминальный: выбор токена с вероятностью ~target (EMA) | EMA, pending token | нет | target, decay, seed |
| `mirostat` | терминальный: контроль surprise (с оценкой s_hat) | mu, rng | нет | tau, eta, m |
| `mirostat_v2` | терминальный: контроль surprise (простой) | mu, rng | нет | tau, eta |
| `greedy` | терминальный: argmax | нет | да | - |
| `dist` | терминальный: выбор по softmax-распределению | rng (+транзакции) | да | seed |
| `infill` | фильтр: EOG-логика + слияние префиксов токенов | нет | нет | vocab |
| `empty` | no-op (заглушка) | нет | да (trivial) | - |

### 3.1 `dist` (терминальный, основной)

`llama_sampler_dist_apply` (line 1157):
- softmax (стабильный, по max), затем в **одном проходе** ищет
  `sum_run >= sum_cum * rnd` (rnd - `uniform_real_distribution<double>`
  из `mt19937`) и нормализует `p`. Комментарий в коде: ~3x быстрее, чем
  `std::discrete_distribution` на gpt-oss.
- `size == 1`: всё равно берёт число из RNG - чтобы состояние RNG совпадало
  с backend-сэмплированием (там ровно 1 выбор на вывод).
- `seed == LLAMA_DEFAULT_SEED` -> `random_device`.

### 3.2 `penalties` (line 2829)

- `accept`: `token_count[token]++`; если кольцо (размер `penalty_last_n`)
  полное - вычитаем старейший. Кольцо + map дают O(1) на токен.
- `apply` для каждого кандидата с `count > 0`:
  ```
  logit <= 0 ? logit *= repeat : logit /= repeat   // повтор: "научно" делят,
  logit -= count * freq + (count > 0) * present     // но для отрицательных это эквивалентно умножению
  ```
- Отключён при `last_n == 0 || (repeat == 1 && freq == 0 && present == 0)`.
- Backend: работает только для `n_outputs_max_per_seq == 1`; граф строит
  `inp_token_ids/inp_counts` как входы и применяет те же формулы ops-ами.

### 3.3 `dry` (line 3290, ported from Koboldcpp)

Цель - борьба с циклами ("...abc abc abc..."). Параметры:
`dry_multiplier` (0 = off), `dry_base` (>= 1), `dry_allowed_length`
(повторы короче - не штрафуем), `dry_penalty_last_n` (окно сканирования),
`dry_sequence_breakers` (строки-разделители, например "\n", ":", "*",
по умолчанию).

Алгоритм `apply` (4 шага):
1. **Restart sequences**: ищем в последних N токенах начало "разделителя"
   (breakers предварительно токенизуются в head+tail пары через
   `get_overlapping_token_sequences`: токен, содержащий строку + токенизация
   хвоста). Найденный разделитель ограничивает максимальную длину повтора
   `rep_limit` (повтор, начинающийся после разделителя, не считается).
2. **Z-алгоритм** (в обратную сторону, line ~3450): линейно вычисляет
   `dry_repeat_count[i]` - длину суффикса контекста, который повторяется
   на позиции i (ограничение `rep_limit`).
3. Для каждого ненулевого счёта смотрим на "следующий" токен: если он
   продолжит повтор до `dry_allowed_length`+, запоминаем максимум для него
   (`dry_max_token_repeat`).
4. Штраф: `logit -= mult * base^(repeat_len - allowed_len)` (экспонента
   ограничена против overflow float). Токены, являющиеся одно-токенными
   разделителями, штрафуем не запрещаем.

### 3.4 `xtc` (line 2300)

"eXtreme Truncation Control": с вероятностью `probability` (rnd) срезает
хвост: находит последний токен подряд с `p >= threshold` (после softmax)
и обнуляет всё после него, если остаётся `min_keep`. Порог > 0.5 отключает
(иначе срезался бы сам топ). Используется, чтобы изредка "выбрасывать"
неуверенные хвосты распределения.

### 3.5 `typical` (line 1908)

Locally Typical Sampling: считает энтропию `H` распределения, сортирует
кандидаты по `| -log(p_i) - H |` (отклонение от "типичного" surprise),
берёт накопленную вероятность до `p` (с учётом `min_keep`).

### 3.6 `top_n_sigma` (line 3202)

`logit >= max_logit - n * std(logits)`, иначе -inf. `n <= 0` = off.
(Считается по логитам, а не по вероятностям.)

### 3.7 `temperature` и `temp_ext` (dynatemp)

- `temperature`: `logit /= temp`; `temp <= 0` -> жадность. Backend:
  `ggml_scale(logits, 1/temp)`; при `temp <= 0` - `argmax` + `get_rows`.
- `temp_ext` (line ~2100, "dynatemp"):
  `dyn_temp = min_temp + (max_temp - min_temp) * norm_entropy^exponent`,
  где `min/max_temp = temp -/+ delta`, `norm_entropy = H / log(n_vocab)`.
  Высокая энтропия (модель "в раздумьях") -> более высокая температура.
  Backend-граф строит это из `soft_max -> clamp -> log -> mul -> sum ->
  scale -> log -> scale -> exp -> scale_bias`.

### 3.8 `adaptive_p` (line 3723)

Терминальный сэмплер, "выбирает токены с вероятностью около target":
- `target < 0` = off (тогда просто `dist`).
- Поддерживает **адаптацию**: `adapted_target = clamp(2*target - EMA, 0, 1)`,
  где EMA - экспоненциальное среднее (decay) **исходных** вероятностей
  выбранных токенов (обновляется в `accept` только если токен принят).
- Трансформация: `logit' = 5.0 - 10.0 * d^2 / (1 + d)`,
  `d = |p_i - adapted_target| / 0.3` - пик у target, квадратичное затухание,
  в хвостах стремится к -inf.
- `-INFINITY` логиты (запрещённые min-p/top-p на backend) не трогает.

### 3.9 `mirostat` / `mirostat_v2` (line 2447/2564)

Управление "surprise" (`-log2 p`) целевого значения `tau` (ent):
- **mirostat v1**: оценивает параметр `s_hat` Zipf по m первым токенам,
  вычисляет `k` (размер top-k), sample, `mu -= eta * (surprise - tau)`.
- **mirostat v2**: просто обрезает `p < 2^(-mu)`, sample, `mu -= eta * (surprise - tau)`.
- Начальное `mu = 2*tau`. В `common_sampler_init` при `mirostat != 0`
  цепочка = `[temp, mirostat]` (остальные сэмплеры игнорируются - см. help).

### 3.10 `logit_bias` (line 3882)

Список `(token, bias)`: `logit += bias` (bias = -inf -> бан).
CPU-apply умён: если `idx == id` (не было обрезок) - прямое обращение
`cur_p->data[lb.token]`, иначе поиск по массиву (два прохода, `to_search`).
`common_sampler_init` сам добавляет сюда `suppress_tokens` словаря
(токены, которые модель не должна печатать) со значением -inf.
Backend: входы `inp_logit_bias`/`inp_logit_idxs`, ops `fill -> set_rows -> add`.

### 3.11 `infill` (line 4066)

Спецсэмплер для fill-in-the-middle:
- если `3 * p_eog_sum * n > p_txt_sum` - "модель хочет закончить":
  оставляем только EOG-токены;
- иначе: объединяем токены с общим строковым префиксом (вероятности
  складываются в более вероятный), отбрасываем не-EOG токены с `p < 0.2`
  (EOG всегда остаётся), затем второй порог `1/(n+1)`. Если не осталось
  не-EOG - единственный EOT/EOS.

### 3.12 `greedy` (line 1022)

`selected = argmax(logit)` по `cur_p` (без softmax). Backend: `argmax` +
`get_rows` (см. `llama_sampler_backend_temp_sampling` при `temp <= 0`).

---

## 4. Backend sampling (экспериментально)

Цель: не копировать logits на CPU и не прогонять цепочку на CPU -
выполнять часть цепочки на устройстве как ops ggml внутри того же графа
decode. Флаг `--backend-sampling` (`cparams`, `LLAMA_ARG_BACKEND_SAMPLING`).

### 4.1 Протокол

`llama_context_params.samplers` - массив `llama_sampler_seq_config
{ seq_id, sampler }` (сэмплер **обязан** быть цепочкой). В
`llama_context::set_sampler` (llama-context.cpp line 1711):

```
can_offload = sampler && backend_init && backend_apply && n_samplers > 0
             && split_mode != TENSOR
sampler->iface->backend_init(sampler, buft, cparams.n_outputs_max_per_seq)
```

`llama_sampler_chain_backend_init` (line 734) идёт по цепочке и помечает
**префикс** сэмплеров как `is_backend`: сэмплер попадает в префикс, если
(а) у него есть `backend_init`, (б) она вернула true (устройство поддерживает
все нужные ops и лимит `n_outputs_max_per_seq`), (в) все предыдущие тоже в
префиксе. Первый "неподдерживаемый" разрывает префикс - дальше CPU.

Поддержку проверяет `llama_sampler_backend_support` (line 639):
строится **probe-граф** (no_alloc-контекст ggml, фиктивный logits 128k),
каждый нод проверяется `ggml_backend_dev_supports_op`. Имя сэмплера в логах:
`+name` (на устройстве) / `-name` (CPU).

### 4.2 Граф сэмплирования (`llm_graph_context::build_sampling()`, llama-graph.cpp line 4695)

```mermaid
flowchart TB
    LG[t_logits из графа модели<br/>rows = output-позиции ubatch] --> PAD[ggml_pad row]
    PAD --> ROWS["per seq_id, per i < n_outputs_max_per_seq:<br/>ggml_view_1d(row) -> data.logits"]
    ROWS --> BA["sampler->backend_apply(ctx, gf, &data)<br/>каждый is_backend сэмплер цепляет ops"]
    BA --> SEL["ggml_build_forward_select(out, n, i_out)<br/>i_out = 1 если строка активна, 0 иначе"]
    SEL --> BUF["res->t_sampled / t_sampled_probs /<br/>t_sampled_logits / t_candidates per row"]
    BUF --> COPY[async copy rows на host<br/>llama-context.cpp line 2526]
    COPY --> API["llama_get_sampled_*_ith(ctx, idx)"]
```

Важные детали:
- Граф строится **фиксированной топологии**: для каждого seq_id ровно
  `n_outputs_max_per_seq` цепочек; неактивные работают по первой строке
  с `i_out = 0` (select не выбирает их) - граф переиспользуется без
  пересборки при другом числе выходов.
- `llama_sampler_backend_begin` (line 1406) - "транзакция": для
  multi-output сэмплирования (draft!) отложенные RNG-выборы `dist`
  не сдвигают общее состояние до `accept` (`backend_transactional`,
  `n_backend_draws_generated/committed`).
- `backend_set_input` вызывается перед execute (llama-graph.cpp line 1540):
  `dist` кладёт туда `uniform_*` (однажды на вывод, double-прецизионные,
  чтобы совпасть с CPU-потоком чисел).
- Результат: `data->sampled/probs/logits/candidates` - тензоры; context
  асинхронно копирует нужные строки и отдаёт через
  `llama_get_sampled_token/probs/logits/candidates_ith`.

### 4.3 `dist` на устройстве (line 1281)

Классический inverse-CDF трюк ggml-опсами:

```
probs  = soft_max(logits)
cumsum = cumsum(probs)
diff   = cumsum - uniform            # broadcast
mask   = step(diff)                  # 1 после пересечения порога
idx_f  = sum(mask) -> clamp(1, n)
idx    = i32(scale_bias(idx_f, -1, n))
token  = get_rows(candidates, idx)   # если есть candidates
```

### 4.4 Ограничения

- grammar и reasoning-budget **не совместимы** с backend sampling
  (`common_sampler_init` принудительно отключает, `common_sampler_sample`
  имеет assert).
- `penalties` - только `n_outputs_max_per_seq == 1`.
- Не работает с `split_mode == TENSOR`.
- В `common_sampler_sample` при backend-выборе CPU-цепочка не запускается
  (токен уже известен).

---

## 5. `common_sampler` (common/sampling.cpp)

Обёртка, которую используют все инструменты. Структура (line 118):

```c
struct common_sampler {
    common_params_sampling params;
    struct llama_sampler * grmr;     // grammar (отдельно от chain!)
    struct llama_sampler * rbudget;  // reasoning budget (отдельно)
    struct llama_sampler * chain;    // основная цепочка
    ring_buffer<llama_token> prev;   // история принятых токенов
    std::vector<llama_token_data> cur;
    llama_token_data_array cur_p;
    std::mt19937 rng;                // для rejection sampling
};
```

### 5.1 Фабрика `common_sampler_init` (line ~190)

Порядок сборки цепочки (mirostat == 0):

```
[logit_bias?]                      <- user biases + suppress_tokens
для каждого cnstr в params.samplers (порядок из CLI/defaults):
    PENALTIES, DRY, TOP_N_SIGMA, TOP_K, TYPICAL_P, TOP_P, MIN_P, XTC,
    TEMPERATURE(=temp_ext), INFILL
[adaptive_p? -> в конец : greedy|dist]
```

- Терминальный: `greedy`, если (`n_probs == 0` && последним TEMPERATURE с
  `temp == 0` && dynatemp off) или (последним TOP_K с `k == 1`), иначе `dist`.
- `mirostat == 1/2` -> цепочка `[temp, mirostat(_v2)]` (остальные игнор).
- `params.samplers` (порядок по умолчанию в `common.h` line 268):
  `{PENALTIES, DRY, TOP_N_SIGMA, TOP_K, TYPICAL_P, TOP_P, MIN_P, XTC, TEMPERATURE}`
  (help: `penalties;dry;top_n_sigma;top_k;typ_p;top_p;min_p;xtc;temperature`,
  сокращённо `edskypmxt`).

Grammar:
- строка `%llguidance...` -> LLGuidance (если собрано `LLAMA_USE_LLGUIDANCE`);
- иначе GBNF: `llama_sampler_init_grammar` (eager) или
  `llama_sampler_init_grammar_lazy_patterns` (lazy, нужны triggers).
- grammar + generation_prompt: токены prefill-части подсчётываются
  grammar-сэмплеру (`llama_sampler_accept`) - только для
  `COMMON_GRAMMAR_TYPE_OUTPUT_FORMAT / TOOL_CALLS` (user-грамматики не
  prefill'ятся).

Reasoning budget: создаётся, если заданы start/end теги И
(`grammar_lazy || budget_tokens >= 0 || reasoning_control`); prefill-токены
тоже принимаются.

### 5.2 `common_sampler_sample` (line ~595)

```
1. set_logits(ctx, idx)        # cur_p из logits / sampled_probs / candidates
2. если backend-токен готов     # вернуть его (CPU-цепочка не гонится)
3. rbudget.apply(cur_p)        # только в FORCING состоянии что-то делает
4. if grammar_first: grmr.apply(cur_p)        # медленный путь
5. chain.apply(cur_p)
6. token = cur_p[selected]
7. if !grammar_first && grammar должен применяться:
      проверить одиночный token через grmr.apply
      если не проходит -> RESAMPLE: set_logits, rbudget, grmr, chain
```

"Быстрый путь" (grammar_first == false, стандарт): сначала сэмплируем
как обычно, **затем** проверяем один токен грамматикой (дёшево - один
токен). Непрошедший токен -> полный повтор с грамматикой впереди
(дорого). Это главный перформанс-приём: маска по всему словарю строится
лишь при конфликте.

### 5.3 `common_sampler_accept` (line ~465)

Порядок: `rbudget.accept` (только `is_generated`) -> если rbudget
перешёл в DONE и grammar не применялся - проигрываем end-секвенцию
(grammar может содержать триггер) -> `grmr.accept` (если должен
применяться: не lazy-ожидание, не budget-active) -> `chain.accept`
-> `prev.push_back`.

### 5.4 `sample_and_accept_n` / `_rejection` (line ~670)

Для спекулятивного декодирования (doc 10): принимает `idxs` (позиции в
контексте) и draft-токены; сэмплирует target-токены на каждой позиции и
принимает draft, пока они совпадают. `_rejection`-вариант - rejection
sampling по вероятностям draft (`min(1, p/q)`, остаток `max(0, p-q)`) -
сохраняет точное target-распределение и принимает чаще, чем точное
совпадение.

---

## 6. CLI: маппинг флагов (раздел `sampling params`)

Флаги обрабатываются в `common/arg.cpp` (список `common_sampling_args`),
пишут в `common_params_sampling` (`common/common.h` line 231).
`user_sampling_config` (bitfield) помечает, что именно задано пользователем
(используется сервером, чтобы preset'ы не затирали явные флаги).

| Флаг | Поле | Сэмплер |
|------|------|---------|
| `--samplers A;B;C` | `samplers` (порядок) | выбор/перестановка цепочки |
| `--sampler-seq edskypmxt` | `samplers` | короткие коды: `d`ry `k` `y`typ `p` `s`top_n_sigma `m`in_p `t`emp `x`tc `i`nfill `e`penalties `a`daptive_p |
| `-s, --seed N` | `seed` | `dist`/`xtc`/`adaptive_p`/`mirostat*` |
| `--ignore-eos` | `ignore_eos` | -> logit-bias EOS -inf (в arg.cpp) |
| `--temp N` | `temp` | `temp_ext` |
| `--top-k N` | `top_k` | `top_k` (0 = off) |
| `--top-p N` | `top_p` | `top_p` (1 = off) |
| `--min-p N` | `min_p` | `min_p` (0 = off) |
| `--top-nsigma N` | `top_n_sigma` | `top_n_sigma` (-1 = off) |
| `--xtc-probability/threshold` | `xtc_*` | `xtc` |
| `--typical, --typical-p N` | `typ_p` | `typical` (1 = off) |
| `--dynatemp-range/exp` | `dynatemp_*` | `temp_ext` (dynatemp) |
| `--repeat-last-n` | `penalty_last_n` | `penalties` |
| `--repeat-penalty` | `penalty_repeat` | `penalties` |
| `--presence-penalty` | `penalty_present` | `penalties` |
| `--frequency-penalty` | `penalty_freq` | `penalties` |
| `--dry-multiplier` `--dry-base` `--dry-allowed-length` `--dry-penalty-last-n` `--dry-sequence-breaker` | `dry_*` | `dry` |
| `--adaptive-target` `--adaptive-decay` | `adaptive_*` | `adaptive_p` (добавляется в конец, если в `--samplers`) |
| `--mirostat 0/1/2` `--mirostat-lr` `--mirostat-ent` | `mirostat*` | замена цепочки |
| `-l, --logit-bias TOK(+/-)B` | `logit_bias` | `logit_bias` |
| `--grammar` `--grammar-file` | `grammar` | `grammar` |
| `-j, --json-schema` `-jf` | `grammar` (через `json_schema_to_grammar`) | `grammar` |
| `-bs, --backend-sampling` | `backend_sampling` | режим GPU-сэмплирования |

`common_sampler_types_from_names` (sampling.cpp line 971) понимает
алиасы: `top-k`/`topk`/`nucleus` -> top_p, `temp` -> temperature,
`typ` -> typical и т.д.

---

## 7. Грамматики GBNF (src/llama-grammar.*)

### 7.1 Синтаксис (GBNF = GGML BNF, `grammars/README.md`)

- Правила: `name ::= seq | alt | ...`; имя - lowercase с дефисом;
  `root` - стартовое правило.
- Терминалы: строки `"1. "`, диапазоны `[a-z]`, инверсия `[^a]`,
  Unicode-escape `\xXX \uXXXX \UXXXXXXXX`, литералы `.`.
- Повторы: `* + ? {m} {m,} {m,n} {0,n}` (важно: `x{0,N}` быстро,
  `x? x? ...` - нет, см. Troubleshooting README).
- **Токены**: `<[1000]>`, `<[1000,1005-1010]>`, или по строке `<token>`
  (если строка - ровно один токен в словаре); отрицание `!<[...]>` /
  `!token`. Токен-правила матчатся целиком; токен, названный
  токен-правилом, **исключается** из char-правил ("opaque tokens").
- Комментарии `#`, переносы строк допустимы.

Пример (из `grammars/chess.gbnf`):

```
root ::= ( "1. " move " " move "\n" ([1-9] [0-9]? ". " move " " move "\n")+ )
move ::= (pawn | nonpawn | castle) [+#]?
```

### 7.2 Парсинг (llama_grammar.cpp line 494-811)

`llama_grammar_parser`: рекурсивный спуск BNF ->
`llama_grammar_rules` (вектор `llama_grammar_rule` = вектор
`llama_grammar_element { type (enum llama_gretype), value }`).
Типы элементов: END, ALT, RULE_REF, CHAR, CHAR_NOT, CHAR_RNG_UPPER,
CHAR_ALT, CHAR_ANY, TOKEN, TOKEN_NOT, TOKEN_RNG_UPPER, TOKEN_ALT.

После парсинга (`llama_grammar_init_impl`, line 1454):
- `llama_grammar_left_factor` (line 1062) - вынесение общего префикса из
  альтернатив (уменьшает глубину рекурсии рантайма);
- `llama_grammar_detect_left_recursion` (line 1206) - ошибка на
  левой рекурсии (PDA с этим рантаймом её не переварит);
- `opaque_tokens` - отсортированные диапазоны токен-id из TOKEN-правил
  (line 938) - быстрая проверка `llama_grammar_is_opaque`.

### 7.3 Рантайм: N стэков (PDA)

```c
struct llama_grammar {
    const llama_grammar * vocab;
    shared_ptr<const rules> rules;   // иммутабельно, общий на clone
    llama_grammar_stacks stacks;     // N пушдаун-стэков (ветвление ALT)
    llama_partial_utf8 partial_utf8; // недопечатанный UTF-8 (токен может
                                     // разрезать кодовую точку)
    // lazy:
    bool lazy; bool awaiting_trigger;
    std::string trigger_buffer;                 // буфер вывода до триггера
    vector<token_pos> trigger_buffer_positions; // позиции токенов в буфере
    vector<llama_token> trigger_tokens;         // точные токен-триггеры
    vector<trigger_pattern> trigger_patterns;   // regex (full-match)
    vector<pair<u32,u32>> opaque_tokens;
};
```

- `accept_token` (line 1795): для каждого стэка смотрит вершину:
  - `TOKEN/TOKEN_NOT` -> `llama_grammar_match_token` (токен целиком;
    диапазоны/альтернативы внутри элемента);
  - иначе (char-элементы) и токен не opaque -> декодирует UTF-8 piece и
    идёт по кодовым точкам `llama_grammar_accept_chr` (char, range, any,
    not - со стэками ветвления на ALT и RULE_REF);
  - выжившие стэки дедуплицируются. Пустые стэки (дошли до END) не
    принимают ничего.
- `partial_utf8`: токен может содержать часть мультibyte-символа;
  `llama_grammar_decode_utf8` возвращает полный список code points +
  остаток (n_remain). Кандидаты, продолжающие "неправильно", отбрасываются.

```mermaid
flowchart LR
    subgraph G["llama_grammar"]
        R["rules (иммутабель,<br/>left-factor'ed)"]
        S["stacks[0..N-1]<br/>PDA: вершина = следующий элемент"]
        U["partial_utf8<br/>остаток кодовой точки"]
    end
    TOK[accept token] -->|piece = token_to_piece| DECODE[decode_utf8]
    DECODE --> S
    APPLY[apply mask] -->|для каждого кандидата| MASK["decode + reject_candidates:<br/>какой стэк примет code points?"]
    MASK -->|нет ни одного| INF["logit = -INFINITY"]
```

- `apply` (line 1677): если `awaiting_trigger` - no-op (lazy-ожидание).
  Иначе: EOG разрешается, только если есть пустой стэк (грамматика
  закончена); для остальных токенов `llama_grammar_reject_candidates`
  (line 1385) считает, какие стэки выживут после принятия piece, и
  запрещает токены без выжившего стэка.
- Сложность apply ~ O(n_candidates * длина piece * стэков) - главный
  источник накладных расходов при работе с грамматикой (отсюда
  оптимизация "проверить один токен" в common_sampler и LLGuidance).

### 7.4 Lazy-грамматики и триггеры

`llama_sampler_init_grammar_lazy_patterns(vocab, grammar, root,
trigger_patterns, trigger_tokens)`:
- `awaiting_trigger = true`, `apply` - no-op;
- `accept_impl` (line 1721): токен входит в `trigger_buffer`;
  - если токен == одному из `trigger_tokens` (например `<function>`
    special-токен) - триггер, буфер очищается, токен принимается в
    грамматике;
  - если regex-паттерн (full match) совпал с буфером - триггер;
    токены, перекрывающие начало совпадения, **реплеятся** в
    грамматике (`llama_grammar_accept_token` на их куски), дальше
    `constrained_str = buffer.substr(start)`.

Используется для tool-calling: модель сначала пишет обычный текст,
и только когда "входит" в формат tool-call (триггер), включается
ограничивающая грамматика.

---

## 8. JSON Schema -> GBNF и LLGuidance

### 8.1 `common/json-schema-to-grammar.cpp`

`json_schema_to_grammar(schema, force_gbnf)` (line 1062) - рекурсивный
обход JSON Schema -> текст GBNF. Основные правила (PRIMITIVE_RULES,
line 236): integer/number/boolean/string/null + string formats
(date, date-time, uri, uuid, ...). Встроенные правила: `space`,
`key`, `string`, `char`, `object`, `array`, `value`.
- `properties` -> именованные правила `Name-key-kv`; required - в
  порядке, additionalProperties - по умолчанию **false** (комментарий в
  README: быстрее и меньше галлюцинаций).
- `pattern` -> встраивается в правило строки (должен быть anchored
  `^...$`).
- `minimum/maximum` для integer -> диапазон цифр (line 45).
- Ограничения (из `grammars/README.md`): нет `uniqueItems`, `contains`,
  `not`, conditionals; `prefixItems` сломан; `$ref` - только локальные;
  `additionalProperties: true` медленно.
- В `common_params`: поле `grammar` типа `common_grammar
  { type, string }`; типы: `USER` (флаг/поле `grammar`),
  `OUTPUT_FORMAT` (из `-j` / API `json_schema`), `TOOL_CALLS`
  (авто-генерация для function calling).

### 8.2 LLGuidance (опционально, `LLAMA_LLGUIDANCE=ON`)

`common/llguidance.cpp`: сэмплер `llguidance` обёртывает Rust-библиотеку
(lexer/CFG, ларк-синтаксис): `llg_new_matcher(tokenizer, kind, data)`,
`llg_matcher_get_mask` -> bitmask (32-bit words), `apply` запрещает токены
вне маски. Включается, если строка грамматик начинается с `%llguidance`,
или для JSON Schema запросов (если собрано). Значимо быстрее
собственной GBNF-машины (50 мкс на 128k-токены для JSON по maskbench).

---

## 9. Chat-шаблоны (common/chat.*, jinja, parsers)

### 9.1 Источники шаблона

`common_chat_templates_init(model, chat_template_override, bos, eos)`
(chat.cpp line 991):
- override из `--chat-template` (или API);
- иначе из GGUF: hparams `chat_template` (+ вариант `chat_template_tool_use`
  для tool calling, если модель его описала);
- каждый шаблон компилируется в `common_chat_template`:
  `jinja::program prog` (AST) + `caps` (возможности: system role,
  tool calls, thinking, reasoning_effort levels, ...) +
  `params_init` (dedicated handler) либо `analysis` (autoparser).

### 9.2 Jinja-движок (common/jinja/)

Собственная реализация (вдохновлена huggingface.js), см.
`common/jinja/README.md`:
- `lexer` (предиктивный, source-tracing) -> `parser` (AST:
  `jinja::program`) -> `runtime` (`execute(ctx)` рекурсивно по AST);
- `value` - примитивы: int/float/bool/string/array/object/none/undefined;
  `caps` - capabilities-флаги шаблона (что он поддерживает);
- **input marking** (`jinja::string`, `is_input`): строки из пользовательского
  ввода помечаются; при рендере результат - список частей
  `{text, is_input}`. Зачем: special-токены (`<|end|>`), вставленные
  пользователем, не должны трактоваться как реальные разделители
  (prompt-injection-защита и корректный парсинг).

### 9.3 Применение шаблона (chat.cpp line 1577)

`common_chat_templates_apply` -> `..._apply_jinja` (или `..._legacy`
для старых ad-hoc шаблонов без jinja):

```mermaid
flowchart TB
    IN["inputs: messages, tools, tool_choice,<br/>grammar, reasoning_format,<br/>enable_thinking, add_generation_prompt,<br/>continue_final_message, chat_template_kwargs"] --> NORM["normalizer messages<br/>(typed parts, deepseek v4.1 variant)"]
    NORM --> WKS["workarounds:<br/>developer->system, system не поддерживается,<br/>content not null, func args string"]
    WKS --> SPEC{"dedicated handler?<br/>common/parsers/*"}
    SPEC -- да --> P1["common_chat_params_init_*()<br/>ручной parser/grammar"]
    SPEC -- нет --> AUTO["differential autoparser:<br/>сравнение рендеров (A/B) -><br/>peg_generator.generate_parser()"]
    P1 --> OUT["common_chat_params:<br/>prompt, grammar (tool calls),<br/>generation_prompt, thinking tags,<br/>stops, PEG parser, delimiters"]
    AUTO --> OUT
```

- **Dedicated handlers** (`common/parsers/`): 20 файлов, по одному на
  модель/семейство с "особенностями" (deepseek v3.2, gemma4, gpt-oss,
  kimi k2/k3, minimax m3, ...). Функция `common_chat_params_init_X(tmpl,
  inputs)` возвращает `common_chat_params` с ручным PEG-парсером и
  грамматикой tool-calls. Детекция по строке шаблона
  (`common_chat_template_detect_params_init`, line 1367).
- **Differential autoparser** (`common/chat-auto-parser*`): если
  dedicated handler нет - при инициализации шаблона делается
  дифференциальный анализ: шаблон рендерится на паре синтетических
  входов (A/B) и из различий восстанавливается PEG-парсер вывода
  (reasoning/tool-call/content). Хранится в `tmpl.analysis`.
- `force_pure_content` (сервер, `--skip-chat-parsing`): без парсера,
  только prompt.
- Tool calls: если заданы tools и `tool_choice != none` и нет user
  grammar - конфликт; grammar для tool-calls генерится из JSON Schema
  параметров функций (см. 8.1) и кладётся в
  `common_chat_params.grammar` (тип `TOOL_CALLS`), lazy - по триггерам.

### 9.4 `common_chat_session` (стриминг)

Главный цикл для сервера/CLI (chat.cpp line 1981):

```c
common_chat_session(tmpls, vocab, inputs, params):
    applied = common_chat_templates_apply(tmpls, inputs)
    prompt_parts = applied.prompt
    grammar_text, generation_prompt, thinking tags, stops, parser...
    tokenize generation_prompt (если есть vocab)
    resolve grammar_triggers (word -> single-token => TOKEN trigger,
    иначе WORD; lazy grammar обязан иметь triggers)

feed(chunk):   input.append; msg = common_chat_parse(input, partial=true)
finish(chunk): input.append; msg = common_chat_parse(input, partial=false)
apply_sampling(sampling):  # привязка к common_params_sampling
    sampling.grammar = TOOL_CALLS(grammar_text) если не пусто
    grammar_lazy, generation_prompt, preserved_tokens, grammar_triggers
```

`common_chat_parse` = `common_chat_peg_parse(parser, input, is_partial,
params)` - **инкрементальный PEG-парсер** вывода (`common/peg-parser.*` +
`common/chat-peg-parser.*`):
- парсит накопленный вывод в `common_chat_msg`
  `{ role, content, content_parts (typed), tool_calls[],
    reasoning_content, ... }`;
- возвращает `NEED_MORE_INPUT` на partial-вводе (ещё может измениться);
- понимает thinking-теги, tool-call-формат модели, additional_stops;
- `is_input`-маркировка из jinja гарантирует, что special-токены из
  пользовательского ввода не парсятся как разделители.

Дельты для SSE: `common_chat_msg_diff::compute_diffs` (line 244) -
разница между последним сообщением и новым (content_delta,
reasoning_content_delta, tool_call_delta).

### 9.5 Пример: как связываются блоки

```mermaid
sequenceDiagram
    participant S as server (slot)
    participant CS as common_chat_session
    participant SM as common_sampler (chain+grmr+rbudget)
    participant CTX as llama_context
    S->>CS: ctor(inputs) -> prompt, grammar, parser
    S->>SM: apply_sampling(sampling)  # grammar=TOOL_CALLS, triggers
    S->>CTX: decode(prompt tokens)
    loop генерация
        S->>CTX: decode(token)
        S->>SM: sample(ctx, idx)  # rbudget->chain->[grmr check]
        S->>SM: accept(token, is_generated=true)
        S->>CS: feed(token piece)  # PEG-парсинг, deltas в SSE
        Note over SM,CS: rbudget FORCING -> принудительный end-тег<br/>grmr lazy: триггер -> включение маски
    end
    S->>CS: finish()  # полный parse
```

---

## 10. Reasoning budget (common/reasoning-budget.cpp)

Сэмплер (не в цепочке, отдельный `rbudget`) - ограничивает длину
"размышления" (thinking) модели. Параметры из `common_params_sampling`
(line 294): `reasoning_budget_tokens` (-1 = off), `reasoning_budget_start`
(токены start-тега, например `think`), `reasoning_budget_end` (несколько
кандидатов end-тегов), `reasoning_budget_forced` (принудительная
последовательность: сообщение + end-тег), `reasoning_budget_message`
(вставка перед end-тегом при исчерпании), `reasoning_control`
(создать "на лету", чтобы завершать reasoning по запросу).

Состояния (line 57):

```mermaid
stateDiagram-v2
    [*] --> IDLE
    IDLE --> COUNTING: start совпал (Aho-Corasick)
    IDLE --> FORCING: start совпал и budget=0
    COUNTING --> DONE: end совпал (естественный конец)
    COUNTING --> WAITING_UTF8: budget=0, UTF-8 не завершён
    COUNTING --> FORCING: budget=0 и UTF-8 завершён
    WAITING_UTF8 --> DONE: end совпал
    WAITING_UTF8 --> FORCING: UTF-8 завершён
    FORCING --> DONE: принудительные токены выданы<br/>forced_tokens[force_pos++]
    DONE --> COUNTING: новый start-тег (несколько blocks)
```

- `token_matcher` (line 13): Aho-Corasick (`common_aho_corasick` на
  `common_trie`) по нескольким токени-последовательностям - O(1) на
  токен, longest-match.
- `apply`: только в `FORCING` - все logits кроме
  `forced_tokens[force_pos]` -> -inf (модель физически вынуждена
  напечатать end-тег).
- `force()` (public): из COUNTING в FORCING по запросу (API "stop
  reasoning").
- Взаимодействие с grammar (sampling.cpp `grammar_should_apply`):
  lazy-grammar активен, только когда rbudget `IDLE` или `DONE`
  (иначе модель в размышлении и tool-call-маска не нужна).

---

## 11. Как добавить свой сэмплер (кратко, детали в 12)

1. `src/llama-sampler.cpp`: struct-контекст + free-функции
   (`name/accept/apply/reset/clone/free`) + `static llama_sampler_i
   my_i = {...}` + фабрика `llama_sampler_init_my(...)`.
   `apply` обязан быть; если сэмплер "терминальный" - ставить
   `cur_p->selected`.
2. `common/common.h`: `COMMON_SAMPLER_TYPE_MY` в enum + поля параметров
   в `common_params_sampling`.
3. `common/sampling.cpp`: ветка в фабрике (порядок в `params.samplers`)
   + `common_sampler_type_to_chr/to_str` + маппинг имён.
4. `common/arg.cpp`: флаг(и) в sampling-списке.
5. (Опц.) backend: `backend_init/apply/set_input` + проверка
   `llama_sampler_backend_support` (пробный граф).
6. Тесты: `tests/test-sampling.cpp` (есть в репо, pattern'ы там).

Правила проекта (AGENTS.md): простой код, короткие комментарии,
переиспользование инфраструктуры (не плодить новые подсистемы).

---

## 12. Связь с другими документами

- 06 (движок): logits из `llama_decode`, `llama_get_logits_ith`;
  backend sampling встроен в граф decode (`llama-graph.cpp`),
  `llama_context_params.samplers`.
- 07 (память): не пересекается; но KV-unified/slots влияют на
  `n_seq_max`, а значит на `n_outputs_max_per_seq` для backend sampling.
- 08 (модели): tool-call-грамматики генерируются из описаний моделей
  (GGUF hparams: `chat_template_tool_use`, tool-форматы).
- 10 (speculative): `sample_and_accept_n(_rejection)` - интерфейс
  draft/target; transactional RNG `dist` для multi-output.
- 11 (server): слоты владеют `common_chat_session` + `common_sampler`;
  `--samplers`/`--reasoning-*`/`--chat-template*` прилетают через
  `common_params` -> `slot`/`task`.
- 12 (howto): "как расширить eagle4" частично пересекается с
  rejection-вариантом верификации (draft-вероятности в
  `draft_q`).
