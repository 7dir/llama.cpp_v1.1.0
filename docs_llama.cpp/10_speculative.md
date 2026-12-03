# 10. Спекулятивное декодирование: фреймворк, ngram, draft-модели (eagle3, mtp, dflash)

Файлы: `common/speculative.{h,cpp}` (3759 строк, ядро; нумерация строк ниже
по состоянию на v1.1.0), `common/ngram-map.{h,cpp}`,
`common/ngram-mod.{h,cpp}`, `common/ngram-cache.{h,cpp}`,
`src/models/eagle3.cpp`, `src/models/dflash.cpp` (+`dflash2.cpp`, `dspark.cpp`,
`lilicorr.cpp`), `include/llama.h` (NextN API), `src/llama-context.cpp`,
`tools/server/server-context.cpp` (слоты), `examples/speculative-simple/`
(эталонный цикл), `docs/speculative.md` (официальная док, флаги).

> Цель документа: устройство подсистемы draft/verify, чтобы понимать, как
> работает каждый `--spec-type`, и как расширять её (eagle4 -> doc 12).

## 1. Общая картина

Принцип: n токенов считаются в одном батче (как prompt) эффективнее, чем n
последовательных decode. Дешёвый drafter выдвигает K токенов, target-модель
проверяет их одним батчем `[id_last, draft_0..K-1]`, принимая префикс.

В v1.1.0 есть 13 типов (`common_speculative_type`, common.h:176):

| Группа | Типы | Нужна ли draft-модель |
|---|---|---|
| draft-модели | `draft-simple`, `draft-eagle3`, `draft-mtp` | да (mtp — второй контекст той же модели) |
| DFlash-семейство | `draft-dflash`, `draft-dflash2`, `draft-dspark`, `draft-lilicorr` | да (block-diffusion draft) |
| self-speculation (без модели) | `ngram-simple`, `ngram-map-k`, `ngram-map-k4v`, `ngram-mod`, `ngram-cache` | нет |
| выкл | `none` | - |

Можно комбинировать типы через запятую; приоритет — от ngram к draft
(§3.2). Draftless-реализация побеждает, если дала draft раньше.

```mermaid
flowchart LR
    subgraph app ["приложение (server слоты / пример)"]
        A1["begin(seq, prompt)<br/>каждый раунд: draft_params -> draft()<br/>verify -> accept(seq, n_accepted)"]
    end
    subgraph spec ["common_speculative (speculative.cpp:2880)"]
        S1["impls: ordered vector<br/>(приоритет)"]
        S2["dparams[seq]<br/>impl_last[seq]"]
        S3["synth_probs<br/>(bench)"]
    end
    subgraph impls ["реализации (классы-наследники common_speculative_impl)"]
        I1["ngram-*"]
        I2["draft-simple"]
        I3["eagle3 / mtp"]
        I4["dflash / dflash2 /<br/>dspark / lilicorr"]
    end
    subgraph engine ["движок (llama_context x2)"]
        T1["ctx_tgt: model_tgt<br/>h_nextn, layer_inp<br/>(NextN API)"]
        T2["ctx_dft: model_dft<br/>(ctx_other -> ctx_tgt)"]
    end
    A1 --> S1
    S1 --> I1 & I2 & I3 & I4
    S1 --- S2
    I2 & I3 & I4 -->|llama_process| T2
    I3 -->|читает f-чу target| T1
    I4 -->|injection f-ч в KV| T2
```

## 2. Публичный интерфейс (`common/speculative.h`, 125 строк)

### 2.1 Контракт drafter: `common_speculative_draft_params` (line 58)

```cpp
struct common_speculative_draft_params {
    bool drafting = false;            // флаг "сейчас драфтим этот seq"
    int32_t n_max = -1;               // override длины draft (ограничение по ctx)
    llama_pos pos0;                   // позиция, с которой идёт draft
    llama_token id_last;              // последний принятый target-токен
    const llama_tokens * prompt;      // вся история (для ngram)
    llama_tokens * result;            // ВЫХОД: сгенерированный draft
    std::vector<std::vector<llama_token_data>> * result_q = nullptr;
    // candidates (распределение q) по каждому draft-токену:
    //   null  -> greedy drafter, верификация sample-and-match
    //   set   -> probabilistic drafter, верификация rejection sampling
    float temp = 1.0f;                // temp target (для rejection-совпадения)
    uint32_t seed = LLAMA_DEFAULT_SEED;
};
```

### 2.2 Четыре вызова + state (line 90-110)

| Функция | Когда | Что делает |
|---|---|---|
| `common_speculative_begin(spec, seq, prompt)` | начало генерации | ngram: строить карту по prompt; eagle3/mtp: проверка `pos_max`; dspark: reseed |
| `common_speculative_process(spec, batch)` | после КАЖДОГО `llama_process(ctx_tgt)` | impl читают f-чу target (h_nextn/layer_inp), кормят draft-контекст (KV, injection) |
| `common_speculative_draft(spec)` | перед verify-батчем | impl по очереди генерируют draft в `dparams[i].result` |
| `common_speculative_accept(spec, seq, n_accepted)` | после verify | impl_last: статистика + корректировка состояния; остальные: `accept(..., is_other=true)` |
| `common_speculative_get/set_state` | checkpoints слотов | сериализация per-seq состояния (eagle3 boundary, mtp pending_h) |

### 2.3 Инициализация (line 112-125)

- `common_base_params_to_speculative(params)` (speculative.cpp:3157) - собирает
  `common_params` для draft-контекста: devices draft (`--spec-draft-device`),
  `n_gpu_layers`, `cache_type_k/v`, CPU-параметры, `n_ubatch`; для DFlash-семейства
  `n_outputs_max = n_parallel*(n_max+1)` (блок = anchor + n_max масок, все
  позиции - output; backend sampling читает все).
- `common_speculative_init_from_params(params, model_tgt, ctx_tgt)` (speculative.cpp:3303)
  - создаёт `model_dft` + `ctx_dft` (`llama_init_from_model`), либо при
  `--spec-type draft-mtp` - второй контекст НАД ЦЕЛЕВОЙ моделью с
  `cparams.ctx_type = LLAMA_CONTEXT_TYPE_MTP`. У draft-контекста
  `n_ctx = n_ctx(target)`, `ctx_other = ctx_tgt`, `n_rs_seq = 0`.
- `common_speculative_init(params_spec, n_seq)` (speculative.cpp:3320) -
  создаёт impls (§3.2).
- `common_speculative_get_output_limits(n_batch, n_parallel, n_draft)`
  (speculative.cpp:3307): per-seq output = `1 + n_draft`, total =
  `n_parallel * per_seq`, cap = `n_batch` - задаёт `n_outputs_max` контекстов.
- `common_speculative_are_compatible(model_tgt, model_dft)` (speculative.cpp:108):
  vocab type совпадает, bos/eos совпадают, |n_vocab_tgt - n_vocab_dft| <= 128
  и тексты токенов с id=5 идентичны.

## 3. Фреймворк внутри `speculative.cpp`

### 3.1 Базовый класс `common_speculative_impl` (line 179)

```cpp
struct common_speculative_impl {
    const common_speculative_type type;
    uint32_t n_seq;  int32_t n_max;   // n_max после impl-специфичных clamp'ов
    // статистика: n_call_begin/draft/accept, n_gen/acc_drafts, n_gen/acc_tokens,
    // n_acc_tokens_per_pos, t_begin/draft/accept_us
    virtual void begin(seq_id, prompt) = 0;
    virtual bool process(const common_batch &) = 0;   // после decode target
    virtual void draft(dparams_vec &) = 0;
    virtual void accept(seq_id, n_accepted, bool is_other) = 0;
    // опционально (checkpoints):
    virtual bool get_state(seq_id, data) const { return false; }
    virtual void set_state(seq_id, data) {}
};
```

Оболочка `common_speculative` (line 2880): `dparams[n_seq]`, `impls` (ordered),
`impl_last[n_seq]` (кто сгенерировал последний draft), `synth_probs`.

### 3.2 `common_speculative_init` (line 3320): приоритеты и factory

- Список приоритетов (line 3343-3357): сначала все ngram (simple, map-k, k4v,
  mod, cache), потом draft (simple, eagle3, mtp, dflash, dspark, dflash2,
  lilicorr). Draft-impls добавляются только если `ctx_dft != nullptr`.
- **DFlash-семейство взаимоисключающе**: нельзя комбинировать dflash/dflash2/
  dspark/lilicorr (один draft-контекст, один run - один из них).
- `static_assert(COMMON_SPECULATIVE_TYPE_COUNT == 13)` - при добавлении типа
  обновить этот блок (комментарий в коде).
- DFlash-семейство: тип ДРАЙВЕРА определяется по ВАРИАНТУ МОДЕЛИ
  (`llama_model_dflash_variant`, §7.2): `--spec-type draft-dflash` работает с
  любым вариантом; `draft-dspark`/`dflash2`/`lilicorr` требуют совпадения с
  моделью, иначе `runtime_error`.
- Предупреждение: при `--spec-draft-sampling probabilistic` + `p_min > 0`
  (line 3482) - p_min обрывает сэмплируемый draft рано, советуют p_min=0.
- synthetic acceptance (§3.5) разбирается здесь же (`synth_probs`).

### 3.3 `common_speculative_draft` (line 3564): цепочка impls

```mermaid
flowchart TD
    A["для каждого seq: dparams.drafting==true,<br/>result.empty()"] --> B["обход impls по приоритету"]
    B --> C{"impl->draft()<br/>result непустой?"}
    C -- да --> D["dparams.drafting = false<br/>impl_last[seq] = impl<br/>n_gen_drafts/tokens += "]
    C -- нет --> E["дальше по списку"]
    D --> F{"все seq<br/>задрафчены?"}
    E --> F
    F -- нет --> B
    F -- да --> G["остальные seq: drafting=false"]
```

- `dp.n_max` (от вызывающего, с учётом остатка контекста) обрезает результат.
- `result_q` обрезается синхронно (ngram-драфтеры его не заполняют).
- `common_speculative_accept` (line 3654): `impl_last[seq]` получает
  `accept(n_accepted, is_other=false)` + статистика per-position
  (`n_acc_tokens_per_pos`); остальные impls - `accept(..., is_other=true)`
  (ngram-mod считает "низкие" раунды, ngram-map - acceptance по key).

### 3.4 `spec_retune` (line 35): probabilistic draft-сэмплинг

Для rejection-верификации draft-распределение q должно быть "как target":
пере-создаётся цепочка draft-сэмплера (top_k=10 + temperature) на temp/seed
запроса; seed смешивается `^ 0x85ebca6b`, чтобы отличаться от target.
Кэш по (temp, seed) на seq - не каждый раунд.

### 3.5 Synthetic acceptance (бенчмаркинг)

`common_speculative_synth_rates_resolve` (line 3076): `--spec-synth-rates`
(неусловные вероятности "первые i+1 приняты", монотонно неубывающие вниз)
ИЛИ `--spec-synth-len L` (средняя длина принятия, поиск p бисекцией:
`p + p^2 + ... + p^K = L-1`). Хранятся УСЛОВНЫЕ вероятности `synth_probs[i]`.
В server (`server_sample_and_accept_synth`) они ЗАМЕНЯЮТ верификацию - вывод
невалиден, только для замера throughput/latency.

## 4. Полный цикл: эталон `examples/speculative-simple/speculative-simple.cpp`

Порядок вызовов (server - то же, но per-slot, §8):

```mermaid
sequenceDiagram
    participant App
    participant Spec as common_speculative
    participant Dft as ctx_dft (draft)
    participant Tgt as ctx_tgt (target)
    App->>Tgt: prefill prompt (llama_process)
    App->>Spec: process(batch_prompt)  %% draft KV/injection по prompt
    App->>Spec: begin(seq, prompt_tgt)
    loop каждый раунд
        App->>Spec: dparams = {drafting, n_max, pos0, id_last, prompt, result, result_q, temp, seed}
        App->>Spec: draft()  %% impl -> Dft: llama_process(decode)
        Note over App: checkpoint tgt+dft (если нет partial seq_rm)
        App->>Tgt: llama_process([id_last, draft...], output=true)
        App->>Spec: process(batch_tgt)  %% impl читают f-чу, снапшот verify
        alt synth_probs
            App->>App: server_sample_and_accept_synth
        else result_q != null && temp>0
            App->>App: sample_and_accept_n_rejection (точное rejection)
        else
            App->>App: sample_and_accept_n (sample-and-match по сэмплеру)
        end
        alt частичное принятие
            App->>App: restore checkpoint, draft = accepted (replay)
        else
            App->>Spec: accept(seq, n_accepted)
            App->>Tgt: seq_rm(n_past..)  %% чистим хвост
        end
    end
```

Ключевые детали:

- `n_draft_max = n_ctx - n_past - 2` (+ лимит `n_predict`) - draft не должен
  вылезти из контекста; "-2" - запас под extra-токен/shift.
- Checkpoint'ы: `common_prompt_checkpoint` (`common/common.h`) +
  `LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY`; нужен, когда контекст не поддерживает
  partial `seq_rm` (иначе откат = просто `seq_rm`).
- `n_rs_seq` (cparams, llama.h:382) - EXPERIMENTAL: снапшоты recurrent-state
  на seq для rollback без полного checkpoint (только для causal +
  поддерживающей архитектуры; иначе клампится в 0, llama-context.cpp:187).
  Draft длиннее `n_rs_seq + 1` токенов всё равно ходит через checkpoint.
- `sample_and_accept_n` (common/sampling.cpp:850) / `..._rejection` (line 744):
  см. doc 09 §5.4. Разница: rejection - точное speculative sampling (нужна q),
  sample-and-match - draft принимается, пока target-сэмплер даёт тот же токен.

## 5. Связь с движком: NextN API (`include/llama.h` 1184-1235)

Это "разъём", который draft-реализации втыкают в target-контекст:

| API | Назначение | Кто использует |
|---|---|---|
| `llama_set_embeddings_nextn(ctx, value, masked)` | выводить `h_nextn` (pre-norm/MTP-состояние) после decode; masked - только строки с `logits!=0` | eagle3 (draft pre-norm), mtp (target + draft), dflash-семейство (lattice/состояние) |
| `llama_get_embeddings_nextn(_ith/_rows)` | читать h_nextn (host; `_rows` - из device-буфера) | все выше |
| `llama_set_nextn_layer_offset(ctx, off)` | какой MTP-блок (`il = n_layer + off`) считает граф `DECODER_MTP` | draft-mtp chain_heads |
| `llama_set_embeddings_layer_inp(ctx, lid, v)` / `_get` | входные эмбеддинги слоя lid target (f-чу для draft) | eagle3, dflash-семейство |
| `llama_set_embeddings_layer_inp_dev(ctx, v)` | те же f-чу в DEVICE-буфер `[n_layer_inp*n_embd, n_batch]` (без host-копий) | dflash (`use_dev_features`) |
| `llama_set_embeddings_nextn_dev(ctx, v)` | h_nextn в DEVICE-буфер `[n_embd_out, n_batch + n_seq_max]`; строки `n_batch+s` - свободны для вызывающего | draft-mtp (`dev_rows`) |
| `llama_set_ctx_state_src(ctx, ctx_src)` | state-строки батча читать из device h_nextn `ctx_src` | draft-mtp |
| `llama_get_ctx_other(ctx)` | спаренный контекст (у draft - target) | eagle3/dflash: заимствование tok_embd/output |
| `llama_batch_ext_set_embd_state` / `add_embd_row` / `set_embd_state_row` (llama.h:1070-1082) | строка батча = чужое device-состояние (не эмбеддинг токена) | mtp (h-строки), dspark (block_state [u,1/temp]), dflash (embd_row) |

(Блок NextN API: `include/llama.h` 1182-1235; batch-ext state: 1070-1082;
`enum llama_context_type` - 226, `enum llama_dflash_variant` - 232.)

Контекстный уровень:

- `LLAMA_CONTEXT_TYPE_MTP` (llama.h:228) -> `LLM_GRAPH_TYPE_DECODER_MTP`
  (`ctx_type_to_graph_type`, llama-context.cpp:112) -> модель строит только
  MTP/NextN-блок (примеры: `src/models/deepseek32.cpp:433`, qwen35, step35,
  gemma4-assistant, deepseek4, cohere2moe, bailingmoe3). В target-модели
  MTP-головы = `hparams.n_layer_nextn` (дополнительные слои после trunk).
- h_nextn device-буфер: аллокация на `model.dev_output()` + события записи/
  чтения (llama-context.cpp:1559-1620).
- `n_outputs_max` / `n_outputs_max_per_seq` - сколько строк logits/состояний
  контекст отдаёт за decode (у draft-контекста с block-драфтами - весь блок).

```mermaid
flowchart LR
    subgraph tgt ["ctx_tgt (target)"]
        G1["decode [id_last, draft...]"] --> G2["h_nextn (MTP/pre-norm)<br/>layer_inp[3 слоя]"]
    end
    subgraph dft ["ctx_dft (draft, ctx_other->ctx_tgt)"]
        H1["process(): ENCODE-граф<br/>f-чу target -> g_embd / KV injection"]
        H2["draft(): DECODE-граф<br/>(token, g) / [id_last, MASK...]"]
        H3["h_nextn draft:<br/>pre-norm / lattice / draws"]
    end
    G2 -->|"get_embeddings_nextn /<br/>layer_inp(_dev)"| H1
    G2 -.->|"dev_rows: set_ctx_state_src"| H2
    H1 --> H2 --> H3
```

## 6. `draft-simple` (speculative.cpp:220-514)

Самая простая draft-модель (отдельный GGUF, обычный decoder).

- ctor: `zeros[]` шириной input draft-модели - замена multimodal-эмбеддингов,
  которые draft не может прочитать (разная ширина) - предупреждается один раз.
- `process(batch_in)`: зеркалит батч target в draft-контекст (последний токен
  - output), decode в ctx_dft.
- `draft()`: авто-регрессивно: decode(id_last) -> sample (top_k=10) ->
  argmax (или sampled, если `result_q`) -> пока `p >= p_min` и `len < n_max`.
  При `result_q` вызывается `spec_retune` (target temp/seed).
- `accept()` - noop.
- Greedy: draft = цепочка argmax'ов; верификация sample-and-match.

## 7. `draft-eagle3` (speculative.cpp:516-983) + модель (src/models/eagle3.cpp)

### 7.1 Модель EAGLE-3 (eagle3.cpp, 325 строк)

- **Один** decoder-слой + encoder-проектор. Вход декодера на позиции P =
  пара `(token[P+1], g_embd[P])`, где `g_embd` - проекция скрытых состояний
  target (RoPE на P). Токи сдвинуты ЛЕВО на 1 относительно g_embd.
- `load_arch_hparams`: `extract_layers` (GGUF `target_layers`) - ровно 3 индекса
  слоёв target; `n_embd_inp_enc = 3 * n_embd_tgt`; опц. `norm_before_residual`,
  `norm_before_fc` (варианты RedHat / eagle3.1).
- Тензоры: `fc [3*n_embd_tgt, n_embd]` (fusion), `attn_norm` (токен) +
  `attn_norm_2` (g-часть), QKV с шириной входа `2*n_embd`, FFN, `output_norm`,
  опц. `d2t` (draft-vocab -> target-токены, сокращённый словарь), опц. свои
  `token_embd`/`output` (иначе заимствуются у target через `ctx_other`).
- `graph<true>` (ENCODER): `inp_embd [n_embd_inp, n_tokens]` -> (norm?) -> `fc`
  -> `res->t_h_nextn` (читается `llama_get_embeddings_nextn(ctx_dft)`).
- `graph<false>` (DECODER): `concat(norm(tok_embd), norm(g))` -> self-attn
  (causal, RoPE) -> FFN -> pre-norm (`t_h_nextn` для следующего шага) ->
  output_norm -> lm_head -> (d2t: set_rows по карте, остальные - -inf) -> logits.

### 7.2 Драйвер (speculative.cpp:516)

```mermaid
flowchart TD
    subgraph process ["process(batch) - после КАЖДОГО target-батча"]
        P1["собрать f-чу: 3 layer_inp (или nextn, если id == n_layer)<br/>-> features_buf [n_tokens, 3*n_embd_tgt]"]
        P2["ENCODE-граф ctx_dft (чанки по n_ubatch)<br/>-> g_embd [n_tokens, n_embd_dec]"]
        P3["per-seq: cross-ubatch bridge (дописать отложенную границу)<br/>+ main loop: (token[k+1], g_embd[k]) на pos[k]"]
        P4["Последняя позиция НЕ пишется = отложенная граница<br/>pending_g_last/pending_pos_last + снапшот verify_g"]
        P5["DECODE-граф ctx_dft (KV draft)"]
        P1 --> P2 --> P3 --> P4 --> P5
    end
    subgraph draft ["draft()"]
        D1["seed: (dp.id_last, pending_g_last) на pending_pos_last<br/>(llama_memory_seq_rm этой позиции)"]
        D2["loop: sample top_k10; prenorm = h_nextn_ith(i_batch)<br/>(token, prenorm) -> следующий шаг"]
        D3["p < p_min или n_max -> стоп; n_min -> clear"]
        D1 --> D2 --> D3
    end
```

- **Deferred boundary** (главная тонкость, комментарий в коде 482-514):
  в одном `process()` для последней позиции не хватает `token[n_tokens]`
  (она ещё не сэмплирована target'ом), поэтому её KV НЕ пишется; дописывает
  либо следующий `process()` (cross-ubatch bridge, условия: pending+1 == pos
  первого токена убатча И pending > pos_max draft), либо `draft()` с
  `dp.id_last`.
- `accept()`: из снапшота `verify_g` (g-строки всего verify-батча) берёт строку
  `min(n_accepted, rows-1)` и сбрасывает `pending_*` на неё - граница
  перематывается к первому НЕпринятому draft-токену.
- `get_state/set_state`: только для recurrent/hybrid target (checkpoints
  теряют отложенную g-строку) - стэш `[pos, g]`.
- Backend sampling: per-seq `llama_sampler_chain` (top_k 10) на ctx_dft
  (`llama_set_sampler`), если `params.backend_sampling`.

## 8. `draft-mtp` (speculative.cpp:1925-2457)

Multi-Token Prediction: draft = MTP-головы САМОЙ target-модели. Модель одна,
но контекст второй: `ctx_type = LLAMA_CONTEXT_TYPE_MTP` -> граф считает только
NextN-блок. Трёхрежимный драйвер (определяется в ctor):

| Режим | Условие | Пример | Особенность |
|---|---|---|---|
| `is_mem_shared` | `llama_get_ctx_other(ctx_dft) == ctx_tgt` | gemma4 assistant | KV draft общий с target; все головы в одном графе; draft-токены на ОДНОЙ позиции |
| `chain_heads` | `n_mtp_layers > 1 && !mem_shared` | step35 | n обученных голов, i-й шаг - i-я голова (`llama_set_nextn_layer_offset`); KV на слой-голову; каждый шаг пере-добавляет весь префикс (`chain_h`) |
| одиночная | иначе | qwen35, deepseek3/4 | 1 MTP-голова, авто-регрессия с растущим KV (только новый токен) |

Механика:

- `pending_h[seq]` [n_embd] - h-строка target, "оторванная" от последнего
  принятого токена; пара `(h_p, x_{p+1})` несётся между батчами (первый токен
  нового батча парится с pending).
- `process()`: catch-up decode в ctx_dft: каждый токен target-батча получает
  state-эмбеддинг = h-строку target (сдвинутую на 1 вправо; dev_rows-режим:
  строки читаются из device-буфера target, pending-строка грузится в
  строку `n_batch+seq`). Снапшот `verify_h` для accept.
- `draft()`: авто-регрессивный loop как у draft-simple, но вход = (token, h_row
  pre-norm из h_nextn draft); chain_heads - сброс KV draft-зоны + смена
  offset головы на каждом шаге.
- `dev_rows` (line 2048): h-строки target живут в device-буфере
  (`llama_set_embeddings_nextn_dev` + `llama_set_ctx_state_src`) - без
  host-копий; `get_state/set_state` сериализует `pending_h` (checkpoints).
- Совместимость: `n_embd_out` draft == target (GGML_ASSERT в ctor).

## 9. DFlash-семейство (block diffusion)

### 9.1 Общая идея

Один forward = весь блок draft-токенов (GPU-friendly, draft-модель маленькая).
Вход блока: `[id_last, MASK, MASK, ..., MASK]` (anchor + маски), внимание
НЕ-causal в пределах блока. F-чу target инжектятся в KV-кэш draft-модели
(вместо того чтобы draft-модель "видела" target как отдельный ввод).

```mermaid
flowchart LR
    subgraph tgt ["ctx_tgt"]
        T1["decode"] --> T2["layer_inp / embd_row (device)"]
    end
    subgraph dft ["ctx_dft (dflash)"]
        E1["process(): injection-батч<br/>embd = f-чу target"]
        E2["граф: fc + RMSNorm -> K,V<br/>per layer -> cpy_k/cpy_v<br/>(KV injection, hadamard-rot)"]
        D1["draft(): блок [id_last, MASK*]<br/>один DECODE на ВСЕ seq"]
        D2["head по варианту:<br/>greedy (dflash) / selector (dflash2)<br/>/ markov (dspark) / scorer (lilicorr)"]
        E3["h_nextn: pre-norm / lattice / draws"]
    end
    T2 --> E1 --> E2
    E2 --> D1 --> D2 --> E3
```

### 9.2 Модель (src/models/dflash.cpp, 635 строк)

- **Вариант** определяется тензорами GGUF (load_arch_hparams, line 39-51):
  `markov_w1.weight` -> DSPARK; `selector_hidden.weight` -> DFLASH2;
  `lilicorr.hidden_size` -> LILICORR; иначе DFLASH. API:
  `llama_model_dflash_variant` (llama-model.cpp:3813).
- Метаданные: `dflash.block_size` (размер блока, default 16),
  `dflash.attention.causal` (default false), `dflash.sample_from_anchor`,
  `dflash.has_markov_context`, `dflash.has_confidence_head`,
  `lilicorr.candidate_topk` и др. (llama-arch.cpp).
- Общие тензоры: `fc [n_embd_inp, n_embd]` (fusion, absent при per-layer
  `ctx_mix`), `output_norm`, опц. `d2t` (сокращённый словарь), опц. свои
  `token_embd`/`output` (иначе - от target через ctx_other).
- Бэкенбон: base / DSV4 (hyper-connections) / MistralLarge4 (KV-LoRA);
  опц. iSWA (чередование sliding-window/full, `is_swa(il)`); M-RoPE
  degenerate-секции для vision-targets.
- **`build_inject`** (line 350): injection-батч (embd-строки = f-чу target,
  host либо `embd_row` из device-буфера target'а через
  `llama_batch_ext_add_embd_row`) -> `fc`+norm -> per-layer K,V (+rope, q/k-norm)
  -> `store_inject_kv`: запись в KV-кэш draft на позициях target
  (с hadamard-ротациями; iSWA - раздельные sub-cache'и).
  `build_inject_ctx_mix` (line 372): без общего fc - каждый слой сам миксует
  сырые f-чу (Inkling2 DSpark); f_rnn для markov-головы -> `t_h_nextn`.
- `graph_base` dual-mode: embd-батч -> injection; токен-батч -> диффузия блока
  (`build_layers`, line 460+).

### 9.3 Драйверы (speculative.cpp:984-1924)

Базовый `draft_dflash` (984; `dflash_options` 1027, `init()` 1074, process 1180,
draft 1286): `dflash_options {n_draft_max, backend_sampling, dev_features,
nextn_masked}`; n_max/n_min клампятся к `block_size-1`;
`mask_token_id = vocab.mask`; `use_dev_features` (env `LLAMA_DFLASH_DEV`,
f-чу из device-буфера target, если слои в возрастном порядке и
`llama_supports_embd_row`). `process()` - injection чанками по n_ubatch
(пропускает M-RoPE-изображения с "прибитой" позицией). `draft()` - ОДИН decode
блоков всех seq'ов; чтение маски-позиций: greedy argmax (или p_min break).

- **dflash2** (1631): head = **candidate selector**. Граф
  (`build_dflash2_selector`, dflash2.cpp:120) кладёт в `t_h_nextn` lattice:
  на позицию - `top_k` candidate ids + парные transition-счётки
  `[top_k, top_k*top_k]` (low-rank: `selector_prev/next [rank, n_vocab]`,
  gate `selector_hidden [n_embd, rank]`, unary-логиты). CPU-walk (draft()):
  `predecessor = argmax(scores[predecessor])`; p_min через
  `softmax(scores/temp)` в argmax-точке; probabilistic - сэмплирование из
  этого softmax (seeded rng, упорядочено по token id) + выдача q для
  rejection. Плюс локальная свёртка в слоях (`build_dflash2_conv`,
  dflash2.cpp:33; kernel/group, tap-loop с pad).
- **dspark** (1374, final): head = **semi-autoregressive Markov**.
  `build_dspark_markov_head` (dspark.cpp:232): low-rank-сдвиг logits позиции
  от предшествующего токена, цепляется в-граф по блоку; `dspark_mask_embd` -
  learnable маски; anchor-first layout vs bonus-anchor
  (`sample_from_anchor`); опц. **confidence head** (`dspark_conf_proj`) ->
  `p_min`-обрезка из `h_nextn[0]`. `has_markov_context` (Inkling2): state
  f_rnn токена ПЕРЕД блоком приходит из injection (h_nextn), держится в
  per-seq кольце `ctx_embd[pos % (block_size+1)]`; probabilistic: граф САМ
  рисует токены (block_state-строки `[u, 1/temp]` через `set_embd_state`,
  draw-lambda dspark.cpp:304) и возвращает `[token, k, ids, probs]` в h_nextn.
- **lilicorr** (1794, final): head = **candidate scorer** - маленький
  transformer (lilicorr_layers, attention bias slots*top_k) над top-k
  кандидатами каждой позиции блока, conditioned on f-чу target последнего
  токена (из injection, per-seq кольцо block_size+1). Lattice в h_nextn
  как у dflash2; greedy walk + p_min (softmax, temp=1).

Выбор драйвера - §3.2 (variant из GGUF). Все 4 - final-классы
`common_speculative_impl_draft_dflash`.

## 10. ngram-семейство (без модели)

Общее: `prompt` (вся история) + `id_last` -> draft. `process()` - noop.

### 10.1 `ngram-simple` (speculative.cpp:2458; ngram-map.cpp)

`common_ngram_simple_draft(config, tokens, sampled)`: ищет ПОСЛЕДНЕЕ
вхождение n-граммы, заканчивающейся текущим токеном, и возвращает m токенов
после него. Параметры: `size_n` (12), `size_m` (48), `min_hits` (1).
Самый дешёвый; хорош при реврайте кода.

### 10.2 `ngram-map-k` / `ngram-map-k4v` (speculative.cpp:2503; ngram-map.{h,cpp})

`common_ngram_map` (per-seq state):

- `keys`: n-граммы-ключи, встречающиеся >= min_hits; у ключа до
  `COMMON_NGRAM_MAX_VALUES = 4` значений (m-грамм) со счётчиками вхождений и
  статистикой `n_accepted` последнего draft'а.
- `key_map`: hash-таблица `2^18` (hash -> индекс n-граммы в истории).
- `begin()` - перестроение по prompt (после removal reasoning-блоков
  перестраивается); `draft()` - lookup текущего ключа; map-k: одно значение
  (первое), k4v: самое частое из <=4 (experimental); `accept()` - обновляет
  n_accepted (is_other игнорируется).

### 10.3 `ngram-mod` (speculative.cpp:2557; ngram-mod.{h,cpp})

`common_ngram_mod`: pool `4*1024*1024` int32 (~16 МБ), hash n-граммы через LCG
(`idx()`), запись следующего токена. **Один экземпляр на все слоты сервера**
(impl один, `sinfos[seq]` - пер-seq курсоры).

- `begin()`: заполнение из prompt (чанками), при occupancy > 25% - `reset()`.
- `draft_one()`: `result = [последние n-1 токена + id_last]`, затем
  `n_max` итераций `mod.get(rolling n-gram)` - ПЕРЕМЕННАЯ длина draft
  (m не фиксировано); `n_min` - минимальная длина.
- `accept()`: 5 раундов подряд с acceptance < 0.25 draft'а -> `reset()`
  (адаптация к "не повторяющемуся" контексту).
- Параметры: `n_match` (24, lookup), `n_min` (48), `n_max` (64).

### 10.4 `ngram-cache` (speculative.cpp:2732; ngram-cache.{h,cpp})

Трёхуровневый эмпирический кэш `unordered_map<ngram 1..4, map<token, count>>`:

- **context** - строится на лету от истории запроса (`common_ngram_cache_update`,
  только append);
- **dynamic** - из предыдущих генераций, при выгрузке сервера слиянием всех
  слотов сохраняется в файл (`common_ngram_cache_save`, деструктор impl);
- **static** - загружается из файла (корпус).

`common_ngram_cache_draft`: draft = argmax по объединённым распределениям
(ngram 1..4), `n_draft = 8` (hardcoded, TODO в коде). Флаги:
`--lookup-cache-static` (`-lcs`), `--lookup-cache-dynamic` (`-lcd`).

### 10.5 Сравнение

| | память | draft-длина | пер-seq state | сброс |
|---|---|---|---|---|
| simple | O(0) | = size_m | нет | - |
| map-k/k4v | O(hist) + 2^18 hash | = size_m | keys/values | перестройка при prompt change |
| mod | 16 МБ общий pool | переменная (n..n_max) | курсор i_last | occupancy > 25% / low-accept streak |
| cache | 3 unordered_map | <= 8 | context-размер | - |

## 11. Server: слоты и continuous batching (`tools/server/server-context.cpp`)

- Init: `common_speculative_init_from_params` (line 1366) ->
  `common_speculative_init(..., n_parallel)` (line 1519). `spec` живёт в
  `server_context_data`; output limits - `server_output_limits` (line 49).
- Slot-state: `spec_draft`, `spec_draft_q` (q для rejection), `spec_ckpt`
  (checkpoint tgt+dft), `spec_i_batch` (индексы в verify-батче),
  `spec_is_replay` (частичный draft повторно проверяется), `spec_prompt`,
  `data_spec` (get/set_state impl).
- **Draft-триггер** (line 3840-3895): по каждому generating-слоту:
  `n_draft_max = get_n_draft_max()` (line 594: `n_ctx - prompt.n_tokens() - 2`,
  cap `n_remaining()-1`); если > 0 - checkpoint'ы, draft-параметры
  (`result_q = (temp > 0)` = `use_spec_rejection`, line 581), в общий список;
  `common_speculative_draft` - один вызов на все слоты (батч draft-декодов).
- **Verify-цикл** (line 4889-5010):

```mermaid
flowchart TD
    A["verify-батч target готов,<br/>spec_process отработал"] --> B{"synth_probs?"}
    B -- да --> C["server_sample_and_accept_synth<br/>(bench only)"]
    B -- нет --> D{"spec_is_replay &&<br/>rejection?"}
    D -- да --> E["server_accept_replay"]
    D -- нет --> F{"result_q непусто<br/>(temp>0)?"}
    F -- да --> G["sample_and_accept_n_rejection"]
    F -- нет --> H["sample_and_accept_n"]
    C & E & G & H --> I{"n_rollback > 0<br/>(частичное)?"}
    I -- да, есть ckpt --> J["spec_is_replay = true<br/>draft = accepted<br/>restore ckpt tgt+dft<br/>restore sampler state"]
    I -- да, n_rs_seq и draft <= n_rs_seq+1 --> K["recurrent-snapshot rollback<br/>(без checkpoint'а)"]
    I -- нет --> L["common_speculative_accept(seq, n)<br/>prompt.insert(ids)<br/>seq_rm(n_past..)<br/>output токенов"]
```

- При replay следующий раунд НЕ драфтит заново - принимает остаток
  (экономит draft-вычисления).
- State impl'ов (`common_speculative_get/set_state`, line 2755/2913/2974/4243)
  хранится в `slot.data_spec` вместе с checkpoint'ами (eagle3 boundary,
  mtp pending_h).
- Статистика: `common_speculative_print_stats` (line 824, по завершении):
  `#calls(b,g,a)`, `#gen/#acc drafts`, `#gen/#acc tokens`, `dur(b,g,a)`.
- Бенчмарк end-to-end: `tools/server/bench/speed-bench` (клиент к живому
  серверу; baseline vs spec).

## 12. Параметры (раздел `speculative params` help)

Полные дефолты - в `llama-server--help.md` (раздел C) и `docs/speculative.md`.
Структура - `common_params_speculative` (common.h:393):

| Флаг | Поле | Где живёт |
|---|---|---|
| `--spec-type` (список), `--spec-default` (= ngram-mod) | `types` | init: приоритеты |
| `--spec-draft-model/-md`, `--spec-draft-hf` | `draft.mparams` | init_from_params (лоад model_dft) |
| `--spec-draft-n-max/n-min` (3/0) | `draft.n_max/n_min` | clamp'и в impl'ах (dflash: block_size) |
| `--spec-draft-p-split` (0.1) | `draft.p_split` | парсится (arg.cpp:4272), в v1.1.0 в impl'ах не читается (заменён probabilistic) |
| `--spec-draft-p-min` (0) | `draft.p_min` | early-stop greedy / cutoff confidence (dspark) / softmax-cutoff (dflash2/lilicorr) |
| `--spec-draft-sampling {greedy,probabilistic}` | `draft.probabilistic` | result_q + spec_retune / rejection |
| `--spec-draft-backend-sampling` (default on) | `draft.backend_sampling` | per-seq chain на ctx_dft (llama_set_sampler) |
| `--spec-draft-ngl/-devd/-td/-tbd/-Cd/-Crd/...` | `draft.n_gpu_layers/devices/cpuparams` | common_base_params_to_speculative |
| `--spec-draft-type-k/-ctkd, -ctvd` (f16) | `draft.cache_type_k/v` | KV draft-контекста |
| `--spec-draft-n-ubatch` | `draft.n_ubatch` | физ. батч draft-контекста |
| `--spec-draft-cpu-moe/-ncmoe` | (через cparams) | MoE draft'а на CPU |
| `--spec-ngram-mod-n-match/n-min/n-max` (24/48/64) | `ngram_mod` | impl ngram_mod |
| `--spec-ngram-{simple,map-k,map-k4v}-size-n/size-m/min-hits` | `ngram_*` | impl ngram_* |
| `-lcs/-lcd` (lookup static/dynamic) | `ngram_cache.lookup_cache_*` | impl ngram_cache |
| `--spec-synth-rates / --spec-synth-len` | `synth_rates/synth_len` | synth_probs (bench) |

## 13. Как добавить новый drafter (кратко; полный чек-лист - doc 12)

1. (Если нужна новая архитектура) `src/models/<name>.cpp` по паттерну doc 08
   + регистрация в `llama-arch` + конвертер в `convert_hf_to_gguf.py`
   (метаданные: `target_layers` и др.).
2. `common/speculative.cpp`: класс `common_speculative_impl_<name>`
   (begin/process/draft/accept, опц. get/set_state).
3. `common.h`: новый `COMMON_SPECULATIVE_TYPE_*` + (при необходимости)
   структура параметров; `speculative.cpp`: `type_from_name_map`,
   `type_to_str`, `common_speculative_n_max` (switch).
4. `common_speculative_init`: `add_config_if_enabled(...)` в нужной части
   приоритетного списка + case в switch; **обновить `static_assert(COUNT)`**.
5. `common/arg.cpp`: флаги; `docs/speculative.md` + этот документ.
6. Проверить: `common_speculative_are_compatible` (vocab), output limits
   (`get_output_limits`), совместимость с checkpoints (`get_state/set_state`).

## 14. EAGLE-4: что НЕ в v1.1.0 (указатель на doc 12, pass 6)

- В v1.1.0 есть только `draft-eagle3` (авто-регрессивный 1-слойный draft,
  3 f-чу target, d2t). `src/models/eagle4.cpp` отсутствует.
- EAGLE-4 (релиз 2026, vLLM/SGLang/TokenSpeed): ОДИН адаптивный drafter для
  всех batch-размеров, выдвигает ДЕРЕВО токенов, target проверяет всё дерево
  одним forward. В llama.cpp tree-attention для draft и адаптивная ширина
  сейчас не поддерживаются - это будущая задача:
  - переиспользовать: impl eagle3 (deferred boundary, layer_inp/nextn API),
    модель eagle3 (fc, d2t, ENCODE/DECODER графы), NextN API;
  - новое: tree-граф draft'а (ветвление + merge KV), верификация дерева
    (не префикса!), адаптивный выбор ширины по batch-нагрузке.
- План расширения - в doc 12 (pass 6), после изучения server/tools.

## 15. Карта функций (файл:линии)

```
common/speculative.h            125 строк: интерфейс (§2)
common/speculative.cpp          3759 строк:
  35    spec_retune             probabilistic draft-сэмплер
  72    type_from_name_map
  100   config / 108 are_compatible
  179   common_speculative_impl (база + статистика)
  220   draft_simple
  482   eagle3: deferred boundary (комментарий) / 516 struct
  654   eagle3 process / 799 draft / 922 accept
  984   draft_dflash (база семейства; dflash_options 1027, init 1074,
        process 1180, draft 1286)
  1374  draft_dspark (final; draft 1478)
  1631  draft_dflash2 (final; draft 1663)
  1794  draft_lilicorr (final; draft 1843)
  1925  draft_mtp               (3 режима; dev_rows 2048; process 2098; draft 2245)
  2458  ngram_simple / 2503 ngram_map_k / 2557 ngram_mod / 2732 ngram_cache
  2880  common_speculative
  2981  types_from_gguf         (авто-определение: mtp по nextn.eh_proj, dflash по arch)
  3076  synth_rates_resolve
  3157  base_params_to_speculative
  3233  init_result (лоад model_dft / MTP-контекст)
  3320  common_speculative_init (приоритеты, factory, dflash-variant)
  3564  common_speculative_draft (цепочка impls)
  3654  common_speculative_accept (is_other)
  3715  print_stats
common/ngram-map.{h,cpp}        ngram_simple + ngram_map (4 values, 2^18 hash)
common/ngram-mod.{h,cpp}        LCG-pool 4M, общий для слотов
common/ngram-cache.{h,cpp}      3-уровневый кэш (ctx/dyn/static), save/load
include/llama.h                 226 context_type, 232 dflash_variant,
                                1182-1235 NextN API, 1070-1082 batch-ext state
src/llama-context.cpp           112 ctx_type->graph_type, 1559 h_nextn_dev
src/llama-model.cpp             3813 dflash_variant
src/models/eagle3.cpp           325 строк: fc + 1 слой, d2t, ENCODE/DECODER
src/models/dflash.cpp           635: варианты, fc, build_inject/store_inject_kv
src/models/dflash2.cpp          224: conv + selector lattice
src/models/dspark.cpp           1012: markov head, conf head, draw-in-graph
src/models/lilicorr.cpp         280: scorer (top-k candidates transformer)
tools/server/server-context.cpp 49 output limits, 576-600 slot helpers,
                                1366/1519 spec init, 3840-3895 draft-триггер,
                                4889-5010 verify-цикл
examples/speculative-simple/    эталонный цикл (§4)
docs/speculative.md             официальная док: типы, флаги, статистика
```
