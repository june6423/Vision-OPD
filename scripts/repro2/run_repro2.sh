#!/usr/bin/env bash
# One run: S1 setup, S2 standalone evaluation of B and P, S3 training (65 updates, in-training evaluations),
# S4 standalone evaluation of O, S5 tables, cleanup and manifest.
# PILOT=1 runs every stage on small subsets: 2 updates, 20 items for each benchmark, one stop and restart of S2.
set -euo pipefail

OUT="${OUTPUT_ROOT:?OUTPUT_ROOT must be set}"
PILOT="${PILOT:-0}"
MAX_PROMPT_LENGTH="${MAX_PROMPT_LENGTH:-8192}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-9216}"
EVAL_GPU_UTIL="${EVAL_GPU_UTIL:-0.85}"
REPO="$(cd "$(dirname "$0")/../.." && pwd)"

B_DIR=/workspace/harness/data/vision-opd/Qwen3.5-4B
P_DIR=/workspace/harness-vad-s4/models/Vision-OPD-4B
JUDGE_DIR=/workspace/harness/data/vad/judge/Mistral-Small-3.2-24B-Instruct-2506
JUDGE_NAME=mistralai/Mistral-Small-3.2-24B-Instruct-2506
OPD_SRC_DIR=/workspace/harness/data/vision-opd/Vision-OPD-6K
TRAIN_SRC=/workspace/harness-vad-s4/data/Vision-OPD-6K/train.parquet
EVAL_DATA=/workspace/harness-vad-s4/data/eval
MODEL_GPUS=0,1,2,4
JUDGE_GPU=5
BENCHES=(vstar zoombench hrbench-4k hrbench-8k mme-realworld mme-realworld-cn)
BENCHES_JSON='{"vstar":"vstar.json","zoombench":"zoombench.json","hrbench-4k":"hr_bench_4k.json","hrbench-8k":"hr_bench_8k.json","mme-realworld":"MME_RealWorld.json","mme-realworld-cn":"MME_RealWorld_CN.json"}'

export PYTHONPATH="$REPO"
export HF_HUB_OFFLINE=1
export HF_HOME=/workspace/harness-vad-s4/cache/hf
export XDG_CACHE_HOME=/workspace/harness-vad-s4/cache
export VLLM_CACHE_ROOT=/workspace/harness-vad-s4/cache/vllm

mkdir -p "$OUT/logs" "$OUT/prompts"
exec > >(tee -a "$OUT/run.log") 2>&1
cd "$REPO"
echo "start $(date -Is) commit $(git rev-parse HEAD) PILOT=$PILOT MAX_PROMPT_LENGTH=$MAX_PROMPT_LENGTH MAX_MODEL_LEN=$MAX_MODEL_LEN"

[[ -f "$OUT/STAGE_TIMES.tsv" ]] || printf 'kind\tname\tseconds\n' > "$OUT/STAGE_TIMES.tsv"
stage_time() { printf '%s\t%s\t%s\n' "$1" "$2" "$3" >> "$OUT/STAGE_TIMES.tsv"; }

PGIDS=()
cleanup() {
  for pg in "${PGIDS[@]}"; do kill -- "-$pg" 2>/dev/null || true; done
}
trap cleanup EXIT

free_port() { python3 -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1])'; }

wait_ready() {  # port pgid timeout_seconds
  local t0=$SECONDS
  until curl -sf "http://127.0.0.1:$1/v1/models" > /dev/null; do
    kill -0 "-$2" 2>/dev/null || { echo "server on port $1 exited"; return 1; }
    (( SECONDS - t0 < $3 )) || { echo "server on port $1 not ready after $3 s"; return 1; }
    sleep 10
  done
}

stop_group() {
  kill -- "-$1" 2>/dev/null || true
  local i
  for i in $(seq 60); do kill -0 "-$1" 2>/dev/null || return 0; sleep 2; done
  kill -9 -- "-$1" 2>/dev/null || true
}

# ---------- GPU check (fallback row: GPU in use), at the start, before each vLLM server start and before S3 ----------
check_gpus() {  # label, then the GPU indexes to check
  local label=$1; shift
  local want=" $* " attempt busy
  for attempt in 0 1 2 3; do
    echo "GPU check ($label, check $attempt) $(date -Is)"
    nvidia-smi --query-gpu=index,uuid,memory.used --format=csv,noheader
    nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_memory --format=csv,noheader
    busy=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits \
      | awk -F', ' -v want="$want" 'index(want, " " $1 " ") && $2 > 1024 { print $1 ":" $2 }' | tr '\n' ' ')
    [[ -z "$busy" ]] && return 0
    echo "GPU in use (index:MiB): $busy ($label, check $attempt)"
    (( attempt < 3 )) && sleep 600
  done
  echo "STOP: GPU in use after 3 checks ($label): $busy. Processes:"
  nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_memory --format=csv,noheader
  echo "ET sends QUESTION to DT."
  exit 10
}
check_disk() {
  local avail
  avail=$(df --output=avail -BG "$OUT" | tail -1 | tr -dc '0-9')
  if (( avail < 100 )); then echo "STOP: free disk ${avail}G is below 100 GB. ET sends QUESTION to DT."; exit 11; fi
}
check_gpus start 0 1 2 4 5
check_disk

( while true; do
    t=$(date +%s)
    nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | sed "s/^/$t, /"
    sleep 5
  done ) >> "$OUT/logs/gpu_mem.csv" &
SAMPLER=$!
trap 'cleanup; kill $SAMPLER 2>/dev/null || true' EXIT

# ---------- S1 ----------
TRAIN_ARGS=(
  "data.train_files=[\"$OUT/inputs/train.parquet\"]"
  "data.val_files=[\"$OUT/inputs/val_fast.parquet\"]"
  data.seed=0
  "data.max_prompt_length=$MAX_PROMPT_LENGTH"
  "actor_rollout_ref.model.path=$B_DIR"
  "critic.model.path=$B_DIR"
  trainer.n_gpus_per_node=4
  "trainer.default_local_dir=$OUT/checkpoints"
  "trainer.rollout_data_dir=$OUT/rollouts"
  "trainer.validation_data_dir=$OUT/evalsteps_raw"
  trainer.test_freq=10
  trainer.val_before_train=True
  actor_rollout_ref.actor.calculate_entropy=True
  'trainer.logger=["console","tensorboard","file"]'
  "hydra.run.dir=$OUT/hydra"
)
PILOT_FLAG=()
if [[ "$PILOT" == 1 ]]; then
  TRAIN_ARGS+=(trainer.total_training_steps=2 data.shuffle=False)
  PILOT_FLAG=(--pilot)
fi
N_STEPS=65
[[ "$PILOT" == 1 ]] && N_STEPS=2

resolved_config() {  # file, then launcher arguments
  local file=$1; shift
  WORLD_SIZE=1 MAX_MODEL_LEN="${CFG_MAX_MODEL_LEN}" bash scripts/run_vision_opd.sh "$@" --cfg job --resolve \
    | sed -n '/^[a-z_]*:/,$p' > "$file"
}

t0=$SECONDS
python3 scripts/repro2/prepare_inputs.py --model-dir "$B_DIR" --train-parquet "$TRAIN_SRC" \
  --eval-data-dir "$EVAL_DATA" --out-dir "$OUT/inputs" "${PILOT_FLAG[@]}"
python3 scripts/repro2/count_prompt_tokens.py --model-dir "$B_DIR" --train-parquet "$TRAIN_SRC" \
  --eval-data-dir "$EVAL_DATA" --out "$OUT/PROMPT_TOKENS.json"
SETUP_ARGS=(--out "$OUT/SETUP.json" --repo "$REPO" --model "B=$B_DIR" --model "P=$P_DIR" --model "judge=$JUDGE_DIR"
  --data-file "train.jsonl=$OPD_SRC_DIR/train.jsonl" --data-file "train.parquet=$TRAIN_SRC"
  --data-file "run_train.parquet=$OUT/inputs/train.parquet" --data-file "run_val_fast.parquet=$OUT/inputs/val_fast.parquet"
  --data-dir "Vision-OPD-6K=$OPD_SRC_DIR")
for d in ZoomBench_data vstar_data HR-Bench_data yifanzhang114_MME-RealWorld-Lmms-eval yifanzhang114_MME-RealWorld-CN-Lmms-eval; do
  SETUP_ARGS+=(--data-dir "$d=$EVAL_DATA/$d")
done
for f in "$OUT"/inputs/eval_json/*.json; do SETUP_ARGS+=(--data-file "eval_json/$(basename "$f")=$f"); done
python3 scripts/repro2/setup_info.py "${SETUP_ARGS[@]}"
CFG_MAX_MODEL_LEN=$MAX_MODEL_LEN resolved_config "$OUT/CONFIG.yaml" "${TRAIN_ARGS[@]}"
CFG_MAX_MODEL_LEN=9216 resolved_config "$OUT/CONFIG_RECIPE.yaml"
diff "$OUT/CONFIG_RECIPE.yaml" "$OUT/CONFIG.yaml" > "$OUT/CONFIG_DIFF.txt" || true
stage_time stage S1 $((SECONDS - t0))

# ---------- judge server (GPU 5) for S2 to S5 ----------
JUDGE_PORT=$(free_port)
check_gpus judge-server 5
CUDA_VISIBLE_DEVICES=$JUDGE_GPU setsid vllm serve "$JUDGE_DIR" --served-model-name "$JUDGE_NAME" \
  --host 127.0.0.1 --port "$JUDGE_PORT" --tensor-parallel-size 1 --gpu-memory-utilization 0.85 \
  --max-model-len 16384 > "$OUT/logs/judge_server.log" 2>&1 &
JUDGE_PG=$!
PGIDS+=("$JUDGE_PG")
wait_ready "$JUDGE_PORT" "$JUDGE_PG" 1800
echo "judge ready on port $JUDGE_PORT"

# ---------- standalone evaluation (S2, S4) ----------
eval_model() {  # tag model_dir [stop_after_first_benchmark]
  local tag=$1 dir=$2 stop_first=${3:-0}
  local wd="$OUT/evals/$tag" todo=() b port pg t0
  mkdir -p "$wd/done" "$wd/logs"
  cp "$REPO"/eval/{run_eval.sh,infer.py,judge_qwenlm.py,cal_acc.py,prepare_data.py} "$wd/"
  cp "$OUT"/inputs/eval_json/*.json "$wd/"
  for b in "${BENCHES[@]}"; do
    if [[ -f "$wd/done/$b.txt" ]]; then echo "$tag $b: finished in an earlier start, skip"; else todo+=("$b"); fi
  done
  if (( ${#todo[@]} == 0 )) && [[ -f "$OUT/prompts/$tag.json" ]]; then return 0; fi
  port=$(free_port)
  check_gpus "server-$tag" 0 1 2 4
  CUDA_VISIBLE_DEVICES=$MODEL_GPUS setsid vllm serve "$dir" --served-model-name "$tag" --host 127.0.0.1 \
    --port "$port" --data-parallel-size 4 --tensor-parallel-size 1 --max-model-len 32768 \
    --gpu-memory-utilization "$EVAL_GPU_UTIL" --trust-remote-code --dtype bfloat16 \
    > "$OUT/logs/server_$tag.log" 2>&1 &
  pg=$!
  PGIDS+=("$pg")
  wait_ready "$port" "$pg" 1800
  if [[ ! -f "$OUT/prompts/$tag.json" ]]; then
    python3 scripts/repro2/prompts.py render --tag "$tag" --model-dir "$dir" --port "$port" \
      --eval-json-dir "$OUT/inputs/eval_json" --benches "$BENCHES_JSON" --out "$OUT/prompts/$tag.json"
  fi
  for b in "${todo[@]}"; do
    t0=$SECONDS
    ( cd "$wd" && BENCHMARK="$b" API_BASE="http://127.0.0.1:$port/v1/" OPENAI_MODEL_ID="$tag" MODEL_NAME="$tag" \
        ENABLE_THINKING=False MAX_TOKENS=8192 JUDGE_API_BASE="http://127.0.0.1:$JUDGE_PORT/v1" \
        JUDGE_MODEL="$JUDGE_NAME" bash run_eval.sh ) > "$wd/logs/$b.log" 2>&1
    sed -n '/\[4\/4\]/,$p' "$wd/logs/$b.log" > "$wd/done/$b.txt"
    stage_time standalone "$tag/$b" $((SECONDS - t0))
    echo "$tag $b: $(grep -m1 -E 'Acc|average' "$wd/done/$b.txt")"
    if [[ "$stop_first" == 1 ]]; then
      stop_group "$pg"
      echo "PILOT: S2 stops after the first benchmark ($tag $b)"
      return 0
    fi
  done
  stop_group "$pg"
}

t0=$SECONDS
if [[ "$PILOT" == 1 ]]; then eval_model B "$B_DIR" 1; fi
eval_model B "$B_DIR"
eval_model P "$P_DIR"
stage_time stage S2 $((SECONDS - t0))

# ---------- S3 ----------
train_once() {
  setsid env CUDA_VISIBLE_DEVICES=$MODEL_GPUS WORLD_SIZE=1 MAX_MODEL_LEN="$MAX_MODEL_LEN" \
    UPDATE_NORMS_PATH="$OUT/UPDATE_NORMS.tsv" VERL_FILE_LOGGER_PATH="$OUT/train_metrics.jsonl" \
    TENSORBOARD_DIR="$OUT/tensorboard" bash scripts/run_vision_opd.sh "${TRAIN_ARGS[@]}" > "$OUT/train.log" 2>&1 &
  local pg=$! rc=0
  PGIDS+=("$pg")
  python3 scripts/repro2/watch_training.py --pgid "$pg" --out "$OUT" --expected 768 &
  local watcher=$!
  wait "$pg" || rc=$?
  wait "$watcher" || true
  stop_group "$pg"
  return $rc
}
S3_FILES=(rollouts evalsteps_raw checkpoints hydra tensorboard UPDATE_NORMS.tsv train_metrics.jsonl train.log)

t0=$SECONDS
if [[ -f "$OUT/S3_DONE" ]]; then
  echo "S3 finished in an earlier start, skip"
else
  for attempt in 1 2; do
    for f in "${S3_FILES[@]}"; do  # partial files of an earlier start: S3 has no resume
      if [[ -e "$OUT/$f" ]]; then n=1; while [[ -e "$OUT/failed_$n/$f" ]]; do n=$((n + 1)); done
        mkdir -p "$OUT/failed_$n"; mv "$OUT/$f" "$OUT/failed_$n/"; fi
    done
    check_gpus "S3-attempt-$attempt" 0 1 2 4
    rc=0; train_once || rc=$?
    if [[ -f "$OUT/WATCH_STOP.txt" ]]; then
      echo "STOP: $(cat "$OUT/WATCH_STOP.txt"). ET sends QUESTION to DT with the log."
      exit 20
    fi
    [[ $rc == 0 ]] && break
    echo "training stopped with exit code $rc (attempt $attempt)"
    if [[ $attempt == 2 ]]; then echo "STOP: second training stop. ET sends QUESTION to DT."; exit 21; fi
    sleep 60
  done
  STEP_DIR="$OUT/checkpoints/global_step_$N_STEPS"
  ls -d "$OUT"/checkpoints/global_step_* > "$OUT/logs/checkpoint_dirs.txt"
  bash scripts/merge_checkpoint.sh "$STEP_DIR" > "$OUT/logs/merge.log" 2>&1
  mkdir -p "$OUT/O"
  find "$STEP_DIR" -mindepth 1 -maxdepth 1 -type f -exec mv {} "$OUT/O/" \;
  test -f "$OUT/O/config.json"
  rm -rf "$OUT/checkpoints"
  touch "$OUT/S3_DONE"
fi
stage_time stage S3_train $((SECONDS - t0))

t0=$SECONDS
python3 scripts/repro2/score_evalsteps.py --out "$OUT" --judge-api-base "http://127.0.0.1:$JUDGE_PORT/v1" \
  --judge-model "$JUDGE_NAME"
stage_time stage S3_score $((SECONDS - t0))

# ---------- S4 ----------
t0=$SECONDS
eval_model O "$OUT/O"
stage_time stage S4 $((SECONDS - t0))

# ---------- S5 ----------
t0=$SECONDS
stop_group "$JUDGE_PG"
python3 scripts/repro2/prompts.py assemble --prompt-dir "$OUT/prompts" --rollout-dir "$OUT/rollouts" \
  --evalsteps-raw-dir "$OUT/evalsteps_raw" --out "$OUT/PROMPTS.json"
python3 scripts/repro2/tables.py --out "$OUT" --base-dir "$B_DIR" --p-dir "$P_DIR" --o-dir "$OUT/O"
stage_time stage S5_tables $((SECONDS - t0))
kill "$SAMPLER" 2>/dev/null || true
python3 scripts/repro2/manifest.py --out "$OUT"
echo "end $(date -Is)"
