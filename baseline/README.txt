G00 — BASELINE СТОКА (llama.cpp v1.1.0, build-sm70)
================================================================
Создано: 2026-11-29 (агент, P4). Исполнитель: HUMAN (агент не запускает бинарники).
После прогонов: отметить [x] G00 в docs_sm70-attn/TODO-SM70.md (строка 14).

Бинарник: build-sm70/bin/* — "1.1.0-dev (build 14, commit 146b8a9)", сток, без sm70-кода
          (llama-cli --version; подтверждено HUMAN 2026-11-29).
Модель (D1): /home/user/models/unsloth/Qwen3.8-27B-GGUF/Qwen3.8-27B-UD-Q4_K_XL.gguf (17.6 GB)
             /home/user/models/unsloth/Qwen3.8-27B-GGUF/MTP/mtp-Qwen3.8-27B-Q4_0.gguf (1.37 GB)
Стенд: 2×V100-16GB NV6. Env LLAMA_SM70_* — НЕ задавать (на стоке они инертны в любом случае).

ФИКСИРОВАННЫЙ запрос (у всех 6 прогонов одинаковый, кроме промпта и конфига):
  n_predict=100  temperature=0  top_k=1  top_p=1  repeat_penalty=1.0
  min_p=0  typical_p=1  seed=42  stream=false  n_probs=1
Эндпоинт: legacy POST /completion (НЕ /v1/*) — в ответе есть
  .tokens (greedy ID), .completion_probabilities[].logprob,
  .tokens_predicted, .tokens_evaluated, .stop.
Preset-файлы: spec-type=draft-mtp и kv-unified=on остаются ВКЛЮЧЕННЫМИ — гейты гоняют
  тем же preset'ом (greedy при temp=0 со spec даёт ту же последовательность, что и без).

----------------------------------------------------------------
ШАГ 0. Подготовить layer-preset под 174k (один раз):
  в llama-models_layer_x2.ini, секция [Qwen3.8-27B], раскомментировать
    ; ctx-size = 196608   ->   ctx-size = 196608
  (tensor-preset уже 196608; после этого в обеих конфигурациях ctx=196608 —
   для 554/22k вывод не зависит от ctx)

ШАГ 1. Промпты (НУЖЕН РАБОТАЮЩИЙ СЕРВЕР — подсчёт через /tokenize, тот же токенайзер):
  bash baseline/prompts/make_prompts.sh
  -> baseline/prompts/prompt_554.txt   (из $SRC/bench/prompt_46k.txt)
     baseline/prompts/prompt_22k.txt   (из $SRC/bench/prompt_46k.txt)
     baseline/prompts/prompt_174k.txt  (из $SRC/bench/prompt_176k.txt)
  Скрипт печатает фактическое число токенов каждого файла (±1 — BOS, некритично).

ШАГ 2. Конфиг "1gpu" = 2×V100, split-mode=layer (preset llama-models_layer_x2.ini):
  cd $DST && bash RUN_TENSOR_2_7dir__sm70-attn_SERVER_8080.sh
  (скрипт хардкодит env LLAMA_SM70_*=1 — на сток-сборке они инертны; ЭТОТ ЖЕ запуск
   используется на гейтах, но с env=0)
  затем из $DST:
    for P in "554 prompt_554" "22k prompt_22k" "174k prompt_174k"; do
      set -- $P
      jq -n --rawfile p baseline/prompts/$2.txt \
        '{model:"Qwen3.8-27B",prompt:$p,n_predict:100,stream:false,
          temperature:0,top_k:1,top_p:1,repeat_penalty:1.0,min_p:0,typical_p:1,
          seed:42,n_probs:1}' > /tmp/req.json
      curl -s http://127.0.0.1:8080/completion -d @/tmp/req.json \
        | jq . > "baseline/1gpu/$1.txt"
      echo "$1: predicted=$(jq .tokens_predicted baseline/1gpu/$1.txt) stop=$(jq -r .stop baseline/1gpu/$1.txt)"
    done
  (174k: префилл ~1-3 мин — нормально; 960 KB промпта уходят в JSON одним запросом)

ШАГ 3. Конфиг "tp2" = 2×V100, split-mode=tensor (preset llama-models_tensor_x2.ini):
  остановить сервер; в RUN_TENSOR_2_7dir__sm70-attn_SERVER_8080.sh заменить
    PRESET_FILE=".../llama-models_layer_x2.ini"  ->  ".../llama-models_tensor_x2.ini"
  (и обратно вернуть — layer по умолчанию); запустить; тот же цикл, но
  baseline/1gpu/$1.txt -> baseline/tp2/$1.txt

ШАГ 4. Проверка G00 (по всем 6 файлам baseline/{1gpu,tp2}/{554,22k,174k}.txt):
  jq .tokens_predicted ...                        -> 100
  jq -r .stop ...                                 -> "length"
  jq '.completion_probabilities|length' ...       -> 100
  build-sm70 на месте (до конца порта НЕ удалять; RUN_TENSOR_0 его сносит)
  (1gpu и tp2 МОГУТ различаться в отдельных токенах — разное округление при split;
   baseline не обязан совпадать МЕЖДУ конфигами — гейты сравнивают ON/OFF ВНУТРИ конфига)

ШАГ 5. Отметить [x] G00 в docs_sm70-attn/TODO-SM70.md (только HUMAN), закоммитить:
  git add baseline/ && git commit -m "sm70-port: G00 — baseline стока (6 прогонов)"
  Затем агенту: "старт" -> T01 (Layer 0, 4 cp-файла attention-ядер).

Сравнение на гейтах (для справки, используется с G02):
  diff <(jq -S 'del(.timings,.id_slot,.tokens_cached)' A) \
       <(jq -S 'del(.timings,.id_slot,.tokens_cached)' B)
