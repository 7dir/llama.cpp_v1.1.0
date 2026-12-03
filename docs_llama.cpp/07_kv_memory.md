# 07. KV-кэш и система памяти (llama_memory)

Файлы: `src/llama-kv-cache.h/.cpp` (3.3k), `src/llama-kv-cells.h`,
`src/llama-memory.h/.cpp`, `src/llama-memory-{hybrid,hybrid-idx,hybrid-iswa,
recurrent}.cpp`, `src/llama-kv-cache-{iswa,msa,dsa,dsa-iswa,dsv4}.cpp`,
`src/llama-moe-cache.*`.

Самая "динамическая" часть движка: управляет тем, где лежат K/V для каждого
токена каждой последовательности, и как их читать/писать в графе.

## 1. Абстракция памяти

```mermaid
classDiagram
    class llama_memory_i {
        <<interface>>
        + init_batch(balloc, n_ubatch, embd_all)*
        + init_full()*
        + init_update(lctx, optimize)*
        + clear(data)
        + seq_rm/seq_cp/seq_keep/seq_add/seq_div
        + seq_pos_min/max
        + state_write/state_read
    }
    class llama_memory_context_i {
        <<interface, per-ubatch>>
        + next()*
        + apply()*
        + get_ubatch()*
        + get_status()*
    }
    class llama_kv_cache {
        - layers (kv_layer: k, v, k_scale, v_scale, k_stream[])
        - cells (llama_kv_cells per stream)
        - n_seq_max, n_stream
        + get_k/get_v(ctx, il, n_kv, sinfo)
        + cpy_k/cpy_v(ctx, k_cur, k_idxs, il, sinfo)
        + prepare(ubatches) -> slot_info_vec
        + find_slot(ubatch, cont)
        + build_input_k_idxs/v_idxs
        + set_input_attn_mask
    }
    class llama_memory_hybrid {
        - kv + recurrent (Mamba)
    }
    class llama_kv_cache_iswa {
        - sliding window attention
    }
    class llama_kv_cache_dsa {
        - deepseek sparse attention
    }
    llama_memory_i <|-- llama_kv_cache
    llama_memory_i <|-- llama_memory_hybrid
    llama_kv_cache <|-- llama_kv_cache_iswa
    llama_kv_cache <|-- llama_kv_cache_dsa
    llama_memory_i ..> llama_memory_context_i : init_batch creates
```

- **llama_memory_i** - общий интерфейс "памяти модели". KV-кэш - один из видов,
  но есть и recurrent (Mamba/RWKV state), hybrid (Jamba = attn + mamba).
- **llama_memory_context_i** - состояние на один ubatch: `get_ubatch()` (какой
  под-батч считать), `apply()` (вставить токены в память), `next()` (следующий).
  Только `apply()` мутирует память.
- `init_batch` - главный: разбивает логический batch на ubatch'и и находит
  места (cells) для каждого токена.

## 2. KV-кэш: cells и streams

`llama_kv_cache` хранит на каждый слой тензоры K и V:
- `k`/`v` - "хранилище" (storage), размер `[n_embd_k_gqa, n_ctx_total]` (или
  `[n_ctx, n_embd]` при v_trans). `n_ctx_total` = сумма по всем stream'ам.
- `k_stream[]`/`v_stream[]` - view на storage, по одному на **stream**
  (последовательность). `n_stream` = `n_seq_max` (макс. параллельных seq).
- **cells** (`llama_kv_cells`, llama-kv-cells.h) - "свободные" ячейки: массив
  из `n_cells` ячеек, каждая может содержать 0..n_seq_max seq_id (разные
  последовательности могут делить ячейку, если у них общий префикс).
  `cell.seq_id[i]`, `cell.pos[i]`, `cell.tok[i]`. Операции: seq_add, seq_rm,
  seq_cp, defrag (compact), find_slot.

**slot_info** (llama-kv-cache.h) - для одного ubatch: куда положить токены:
- `strm[ns]` - stream'ы,
- `idxs[ns][n]` - индексы cells для каждого токена (для `ggml_set_rows`).

Поток работы на ubatch:
1. `prepare(ubatches)` -> `slot_info_vec_t` (find_slot: ищет свободные cells).
2. `apply_ubatch(sinfo)` - "записывает" cells (seq_id/pos/tok) - метаданные.
3. В графе: `build_input_k_idxs/v_idxs` -> тензор idx (I32) -> `ggml_set_rows`
   записывает K/V в storage по idx.
4. Attention: `get_k/get_v` -> view на cells (или `kv_rows` для sparse) ->
   `ggml_flash_attn_ext`.

## 3. KV-кэш в графе (как считается attention)

В `build_attn` (llama-graph.cpp):
```
k_cur = build_rope(k_proj, pos)       # [n_embd_k_gqa, n_batch]
v_cur = v_proj                          # [n_embd_v_gqa, n_batch]
# запись в кэш:
kv_cpy_k: ggml_set_rows(k_storage, k_cur, k_idxs)   # k_idxs из build_input_k_idxs
kv_cpy_v: ggml_set_rows(v_storage, v_cur, v_idxs)
# чтение:
K = get_k(ctx, il, n_kv, sinfo)   # view на [0..n_kv] cells
V = get_v(ctx, il, n_kv, sinfo)
# attention:
cur = ggml_flash_attn_ext(ctx, Q, K, V, scale, mask, ...)
cur = ggml_mul_mat(ctx, wo, cur)   # out proj
```

**kv_rows** (sparse attention): вместо view на весь prefix - компактный список
rows (для DSA/MSA/iSWA). `ggml_flash_attn_ext_rows`.

## 4. Варианты KV-кэша

| Файл | Назначение |
|------|-----------|
| `llama_kv_cache` | базовый (full attention) |
| `llama_kv_cache_iswa` | sliding-window attention (Gemma2, Mistral-Small) |
| `llama_kv_cache_dsa` | DeepSeek sparse attention (DSA) |
| `llama_kv_cache_dsa_iswa` | DSA + iSWA |
| `llama_kv_cache_dsv4` | DeepSeek-V4 |
| `llama_kv_cache_msa` | multi-head sparse attention |
| `llama_memory_hybrid` | attn (KV) + recurrent (Mamba) одновременно |
| `llama_memory_hybrid_iswa` | hybrid + SWA |
| `llama_memory_hybrid_idx` | hybrid + indexed |
| `llama_memory_recurrent` | только recurrent (Mamba/RWKV state) |

## 5. Квантование KV (type_k/type_v)

- `cparams.type_k`, `type_v` (enum ggml_type): F16, Q8_0, Q8_1, F8_E4M3, Q4_0...
- Кэш создаётся сразу в этом типе (storage), K/V квантуются при записи
  (`ggml_cpy`/`set_rows` с convert). Экономит VRAM (критично для V100 16Gb).
- `get_k_scale/get_v_scale` - тензоры scale для квантов (Q8_0 и т.д.).

## 6. MoE cache (llama-moe-cache.*)

- Отдельный от KV. Кэширует **эксперты** (веса MoE), которые не помещаются
  в VRAM: device-буфер `moe_cache_size` (bytes), `moe_cache_cpu_share`.
- `build_lookup` - на ubatch: какие эксперты нужны, какие уже в cache, какие
  копировать (sched_copy_experts). Ускоряет MoE-модели на CPU+GPU.

## 7. Seq-операции (публичный API)

- `llama_memory_seq_rm/cp/keep/add/div` - редактирование последовательностей
  (удаление, копирование префикса, сдвиг позиций - для context shift, rollback).
- `state_save/load` - сериализация состояния памяти (для checkpoint'ов,
  speculative rollback).

## 8. Практические заметки (V100 16Gb)

- `n_ctx` x n_layer x (n_embd_k_gqa + n_embd_v_gqa) x size(type) = размер KV.
  Для Llama-8B (n_layer=32, n_embd=4096, GQA 5 kv heads): KV F16 ~ 2*32*5*128
  x 2 bytes x n_ctx = ~0.5 Mb/токен -> 16k ctx ~ 8Gb. **Квантуй KV (Q8_0)** чтобы
  влезть в 16Gb.
- `offload_kqv=true` (по умолчанию) - KQV ops и кэш на GPU.
- `swa_full` - полный SWA-кэш (больше VRAM, но быстрее для n_seq_max>1).
- `kv_unified` - общий буфер KV на все seq (быстрее при общем префиксе).

## 9. Отладка

- `memory_breakdown()` - сколько VRAM/RAM занято (per buffer type).
- `LLAMA_DEBUG` - лог prepare/find_slot/apply.
- `llama_memory_*` - есть unit-тесты (tests/test-kv-cache-*, tests/test-memory-*).
