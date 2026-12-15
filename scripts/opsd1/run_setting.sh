#!/usr/bin/env bash
# One run of the OPSD setting of verl/trainer/config/opsd.yaml (teacher_prompt_mode answer_hint: the teacher gets
# the student prompt and image with the answer hint) with the optimizer of SETTING: S_A AdamW, S_M FlatMuonAdamW.
# S1 setup, S3 training (195 updates, in-training evaluations, a checkpoint after each 6 updates, resume from the
# newest checkpoint at a new start), S4 standalone evaluation of the final model, S5 prompts, resume check, manifest.
# The tables of both runs come from scripts/opsd1/run_opsd1.sh.
# PILOT=1 runs every stage on small subsets: 2 updates, a save after each update, a stop after the save
# of update 1 and a resume for update 2.
set -euo pipefail

OUT="${OUTPUT_ROOT:?OUTPUT_ROOT must be set}"
SETTING="${SETTING:?SETTING must be S_A or S_M}"
PILOT="${PILOT:-0}"
MAX_PROMPT_LENGTH="${MAX_PROMPT_LENGTH:-8192}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-17920}"
EVAL_GPU_UTIL="${EVAL_GPU_UTIL:-0.85}"  # start value of each model; lowered in steps of 0.05 to 0.75 at a GPU out-of-memory stop
EVAL_GPU_UTIL_MIN=0.75
# options of each standalone model server: the multimodal processor cache is off (DIRECTIVE-VLM-VISIONOPD-REPRO-003-002)
MODEL_SERVER_ARGS=(--max-model-len 32768 --mm-processor-cache-gb 0)
STALL_LIMIT=1200  # seconds with no change of the watched files of an inference or judge call; then the call stops
REPO="$(cd "$(dirname "$0")/../.." && pwd)"

B200_ROOT=/NHNHOME/WORKSPACE/26mss001_G0
S2ROOT=$B200_ROOT/harness-vad-s2
VAD_ENV=$B200_ROOT/harness/envs/vad
JUDGE_ENV=$B200_ROOT/harness/envs/judge
B_DIR=$B200_ROOT/harness/data/models/Qwen3.5-4B
P_DIR=$S2ROOT/models/Vision-OPD-4B
# base runs (read only): AdamW (B, P and O_A evaluations), Muon (O_M evaluation)
BASE_A_OUT="${BASE_A_OUT:-$S2ROOT/outputs/VLM-VISIONOPD-REPRO-003/TASK-VLM-VISIONOPD-REPRO-003-008}"
BASE_M_OUT="${BASE_M_OUT:-$S2ROOT/outputs/VLM-VISIONOPD-MUON-001/TASK-VLM-VISIONOPD-MUON-001-003}"
case "$SETTING" in
  S_A) BASE_OUT=$BASE_A_OUT; OPTIM_ARGS=() ;;
  S_M) BASE_OUT=$BASE_M_OUT; OPTIM_ARGS=(actor_rollout_ref.actor.optim.optimizer=FlatMuonAdamW) ;;  # Muon for the 2-D matrices of the language model layers
  *) echo "STOP: SETTING must be S_A or S_M, not $SETTING"; exit 2 ;;
esac
JUDGE_DIR=$B200_ROOT/harness/data/models/Mistral-Small-3.2-24B-Instruct-2506
JUDGE_NAME=mistralai/Mistral-Small-3.2-24B-Instruct-2506
OPD_SRC_DIR=$B200_ROOT/harness/data/hub/Vision-OPD-6K
TRAIN_DATA_DIR=$S2ROOT/data/Vision-OPD-6K
TRAIN_SRC=$TRAIN_DATA_DIR/train.parquet
EVAL_DATA=$B200_ROOT/harness/data/vad/benchmarks
GPU=0
BENCHES=(vstar zoombench hrbench-4k hrbench-8k mme-realworld mme-realworld-cn)
BENCHES_JSON='{"vstar":"vstar.json","zoombench":"zoombench.json","hrbench-4k":"hr_bench_4k.json","hrbench-8k":"hr_bench_8k.json","mme-realworld":"MME_RealWorld.json","mme-realworld-cn":"MME_RealWorld_CN.json"}'

export PATH="$VAD_ENV/bin:$PATH"
export PYTHONPATH="$REPO"
export HF_HUB_OFFLINE=1
export HF_HOME=$S2ROOT/cache/hf
export XDG_CACHE_HOME=$S2ROOT/cache
export VLLM_CACHE_ROOT=$S2ROOT/cache/vllm
export TORCHINDUCTOR_CACHE_DIR=$S2ROOT/cache/inductor  # /tmp is noexec on b200
export TRITON_CACHE_DIR=$S2ROOT/cache/triton
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8  # the container has 8 CPUs of time
mkdir -p "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR" "$VLLM_CACHE_ROOT"

mkdir -p "$OUT/logs" "$OUT/prompts"
exec > >(tee -a "$OUT/run.log") 2>&1
exec 3>&1  # run.log for the watchdog lines of a call whose output goes to its own log
cd "$REPO"
echo "start $(date -Is) commit $(git rev-parse HEAD) SETTING=$SETTING PILOT=$PILOT MAX_PROMPT_LENGTH=$MAX_PROMPT_LENGTH MAX_MODEL_LEN=$MAX_MODEL_LEN BASE_OUT=$BASE_OUT"

if [[ -f "$OUT/S5_DONE" ]]; then
  echo "$SETTING finished in an earlier start, skip"
  exit 0
fi

[[ -f "$OUT/STAGE_TIMES.tsv" ]] || printf 'kind\tname\tseconds\n' > "$OUT/STAGE_TIMES.tsv"
stage_time() { printf '%s\t%s\t%s\n' "$1" "$2" "$3" >> "$OUT/STAGE_TIMES.tsv"; }
[[ -f "$OUT/logs/watchdog.tsv" ]] || printf 'call\tseconds\tmax_seconds_without_change\toutcome\n' > "$OUT/logs/watchdog.tsv"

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

# progress watchdog: stop the call when no watched file changes (size or time) for STALL_LIMIT seconds
path_sig() { find "$@" -type f -printf '%p %s %T@\n' 2>/dev/null | md5sum; }
watched() {  # name, the watched files or directories, --, the command; return 124 at a stall
  local name=$1 paths=() pg sig last t_change max_gap=0 t0=$SECONDS rc=0
  shift
  while [[ "$1" != -- ]]; do paths+=("$1"); shift; done
  shift
  setsid "$@" 3>&- &
  pg=$!
  PGIDS+=("$pg")
  last=$(path_sig "${paths[@]}"); t_change=$SECONDS
  while kill -0 "$pg" 2>/dev/null; do
    sleep 5
    sig=$(path_sig "${paths[@]}")
    if [[ "$sig" != "$last" ]]; then
      (( SECONDS - t_change > max_gap )) && max_gap=$((SECONDS - t_change))
      last=$sig; t_change=$SECONDS
    elif (( SECONDS - t_change >= STALL_LIMIT )); then
      echo "STALL: $name: no change of ${paths[*]} for $STALL_LIMIT s. The call stops." >&3
      stop_group "$pg"; wait "$pg" 2>/dev/null || true
      printf '%s\t%s\t%s\tSTALL\n' "$name" $((SECONDS - t0)) $((SECONDS - t_change)) >> "$OUT/logs/watchdog.tsv"
      return 124
    fi
  done
  wait "$pg" || rc=$?
  (( SECONDS - t_change > max_gap )) && max_gap=$((SECONDS - t_change))
  printf '%s\t%s\t%s\texit %s\n' "$name" $((SECONDS - t0)) "$max_gap" "$rc" >> "$OUT/logs/watchdog.tsv"
  return $rc
}

# ---------- GPU check (fallback row: GPU in use), at the start, before each vLLM server start and before S3 ----------
check_gpus() {  # label, then the GPU indexes to check; a check each 60 s for at most 30 minutes (rule 48a)
  local label=$1; shift
  local want=" $* " attempt busy
  for attempt in $(seq 0 30); do
    (( attempt % 10 == 0 )) && echo "GPU check ($label, check $attempt) $(date -Is)"
    busy=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits \
      | awk -F', ' -v want="$want" 'index(want, " " $1 " ") && $2 > 1024 { print $1 ":" $2 }' | tr '\n' ' ')
    [[ -z "$busy" ]] && return 0
    echo "GPU in use (index:MiB): $busy ($label, check $attempt)"
    (( attempt < 30 )) && sleep 60
  done
  echo "STOP: GPU in use after 30 minutes ($label): $busy. Processes:"
  nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_memory --format=csv,noheader
  echo "ET sends QUESTION to DT."
  exit 10
}
check_disk() {
  local avail
  avail=$(df --output=avail -BG "$OUT" | tail -1 | tr -dc '0-9')
  if (( avail < 200 )); then echo "STOP: free disk ${avail}G is below 200 GB. ET sends QUESTION to DT."; exit 11; fi
}
check_gpus start $GPU
check_disk
for f in CONFIG.yaml train_metrics.jsonl UPDATE_NORMS.tsv prompts/P.json evals/B/done evals/P/done evals/O/done evalsteps rollouts O/config.json; do
  [[ -e "$BASE_A_OUT/$f" ]] || { echo "STOP: base run file $BASE_A_OUT/$f is missing. ET sends QUESTION to DT."; exit 15; }
done
for f in CONFIG.yaml train_metrics.jsonl UPDATE_NORMS.tsv evals/O_M/done evalsteps rollouts O_M/config.json; do
  [[ -e "$BASE_M_OUT/$f" ]] || { echo "STOP: base run file $BASE_M_OUT/$f is missing. ET sends QUESTION to DT."; exit 15; }
done

( while true; do
    t=$(date +%s)
    nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | sed "s/^/$t, /"
    sleep 5
  done ) >> "$OUT/logs/gpu_mem.csv" &
SAMPLER_GPU=$!
# host memory of the container cgroup (limit 200 GiB, /dev/shm 50 GiB): epoch, memory.current bytes, anon bytes, shmem bytes
CG_DIR=/sys/fs/cgroup$(sed -n 's#^0::\(/system.slice/docker-[^/]*\.scope\).*#\1#p' /proc/self/cgroup)
( while [[ -f "$CG_DIR/memory.current" ]]; do
    printf '%s, %s, %s, %s\n' "$(date +%s)" "$(cat "$CG_DIR/memory.current")" \
      "$(awk '$1 == "anon" { print $2 }' "$CG_DIR/memory.stat")" "$(awk '$1 == "shmem" { print $2 }' "$CG_DIR/memory.stat")"
    sleep 5
  done ) >> "$OUT/logs/host_mem.csv" &
SAMPLER=$!
# memory of each process with RSS >= 512 MiB: epoch, pid, ppid, RssAnon kB, RssFile kB, RssShmem kB, command
python3 scripts/repro2/proc_mem.py --out "$OUT/logs/proc_mem.csv" &
SAMPLER_PROC=$!
trap 'cleanup; kill $SAMPLER_GPU $SAMPLER $SAMPLER_PROC 2>/dev/null || true' EXIT

# ---------- S1 ----------
TEST_FREQ=30  # in-training evaluation at step 0, after each 30 updates and after the last update
VAL_BATCH_SIZE=40  # items in one batch of the in-training evaluation, pilot and full (decision of dt_silo2)
SAVE_FREQ=6
[[ "$PILOT" == 1 ]] && SAVE_FREQ=1  # pilot: a save after each update
TRAIN_ARGS=(
  "data.train_files=[\"$OUT/inputs/train.parquet\"]"
  "data.val_files=[\"$OUT/inputs/val_fast.parquet\"]"
  data.seed=0
  "data.max_prompt_length=$MAX_PROMPT_LENGTH"
  "actor_rollout_ref.model.path=$B_DIR"
  "critic.model.path=$B_DIR"
  trainer.n_gpus_per_node=1
  actor_rollout_ref.actor.fsdp_config.param_offload=False  # fallback row: the job stops at the host memory limit
  actor_rollout_ref.actor.fsdp_config.optimizer_offload=False
  actor_rollout_ref.rollout.gpu_memory_utilization=0.25  # fallback row: out of GPU memory in the training (decision of dt_silo2)
  "trainer.default_local_dir=$OUT/checkpoints"
  "trainer.rollout_data_dir=$OUT/rollouts"
  "trainer.validation_data_dir=$OUT/evalsteps_raw"
  "trainer.test_freq=$TEST_FREQ"
  "data.val_batch_size=$VAL_BATCH_SIZE"
  trainer.val_before_train=True
  actor_rollout_ref.actor.calculate_entropy=True
  'trainer.logger=["console","tensorboard","file"]'
  "hydra.run.dir=$OUT/hydra"
  # values of verl/trainer/config/opsd.yaml that differ from the base run (the launcher sets the vopd values)
  actor_rollout_ref.actor.self_distillation.teacher_prompt_mode=answer_hint
  actor_rollout_ref.actor.optim.lr=1e-5
  data.train_batch_size=32
  actor_rollout_ref.actor.ppo_mini_batch_size=32
  ${OPTIM_ARGS[@]+"${OPTIM_ARGS[@]}"}
  "trainer.save_freq=$SAVE_FREQ"
  trainer.max_actor_ckpt_to_keep=1
  trainer.resume_mode=auto
)
PILOT_FLAG=()
if [[ "$PILOT" == 1 ]]; then
  # warmup 0: update 1 changes the weights, the optimizer state and the EMA teacher before the stop
  TRAIN_ARGS+=(trainer.total_training_steps=2 data.shuffle=False actor_rollout_ref.actor.optim.lr_warmup_steps=0)
  PILOT_FLAG=(--pilot --pilot-train-rows 32)
fi
N_STEPS=195
[[ "$PILOT" == 1 ]] && N_STEPS=2
STOP_STEP=""
[[ "$PILOT" == 1 ]] && STOP_STEP=1  # pilot: stop after the save of update 1, then resume
EXPECTED_RESPONSES=256  # 32 prompts x 8 responses in each update

resolved_config() {  # file, then launcher arguments
  local file=$1; shift
  WORLD_SIZE=1 MAX_MODEL_LEN="${CFG_MAX_MODEL_LEN}" bash scripts/run_vision_opd.sh "$@" --cfg job --resolve \
    | sed -n '/^[a-z_]*:/,$p' > "$file"
}

if [[ -f "$OUT/S1_DONE" ]]; then
  echo "S1 finished in an earlier start, skip"
else
  t0=$SECONDS
  if [[ ! -f "$TRAIN_SRC" ]]; then
    mkdir -p "$TRAIN_DATA_DIR"
    for f in train.jsonl images teacher_images; do ln -sfn "$OPD_SRC_DIR/$f" "$TRAIN_DATA_DIR/$f"; done
    python3 scripts/prepare_data.py --data-dir "$TRAIN_DATA_DIR" --skip-download
  fi
  # train.parquet equals a new output of scripts/prepare_data.py (row count and sha256 of each row)
  python3 scripts/repro2/check_prepare_data.py --repo "$REPO" --run-parquet "$TRAIN_SRC" --run-data-dir "$TRAIN_DATA_DIR" \
    --jsonl "$OPD_SRC_DIR/train.jsonl" --tmp-dir "$OUT/tmp_prepare_data" --out "$OUT/PREPARE_DATA_CHECK.json"
  stage_time stage S0 $((SECONDS - t0))

  t0=$SECONDS
  if [[ "$SETTING" == S_M ]]; then python3 scripts/muon1/test_muon.py --device cuda --out "$OUT/MUON_TEST.json"; fi
  python3 scripts/opsd1/test_teacher_prompt_check.py --tokenizer-dir "$B_DIR" --out "$OUT/TEACHER_CHECK_TEST.json"
  python3 scripts/repro2/prepare_inputs.py --model-dir "$B_DIR" --train-parquet "$TRAIN_SRC" \
    --eval-data-dir "$EVAL_DATA" --out-dir "$OUT/inputs" "${PILOT_FLAG[@]}"
  python3 scripts/repro2/count_prompt_tokens.py --model-dir "$B_DIR" --train-parquet "$TRAIN_SRC" \
    --eval-data-dir "$EVAL_DATA" --out "$OUT/PROMPT_TOKENS.json" --workers 8
  SETUP_ARGS=(--out "$OUT/SETUP.json" --repo "$REPO" --model "B=$B_DIR" --model "P=$P_DIR" --model "judge=$JUDGE_DIR"
    --data-file "train.jsonl=$OPD_SRC_DIR/train.jsonl" --data-file "train.parquet=$TRAIN_SRC"
    --data-file "run_train.parquet=$OUT/inputs/train.parquet" --data-file "run_val_fast.parquet=$OUT/inputs/val_fast.parquet"
    --data-dir "Vision-OPD-6K=$OPD_SRC_DIR" --model-server-args "${MODEL_SERVER_ARGS[*]}" --cgroup-dir "$CG_DIR")
  for d in ZoomBench_data vstar_data HR-Bench_data yifanzhang114_MME-RealWorld-Lmms-eval yifanzhang114_MME-RealWorld-CN-Lmms-eval; do
    SETUP_ARGS+=(--data-dir "$d=$EVAL_DATA/$d")
  done
  for f in "$OUT"/inputs/eval_json/*.json; do SETUP_ARGS+=(--data-file "eval_json/$(basename "$f")=$f"); done
  JUDGE_VLLM="$JUDGE_ENV/bin/vllm" python3 scripts/repro2/setup_info.py "${SETUP_ARGS[@]}"
  # sha256 of the files of both base runs that the tables read (Setup item 2)
  python3 scripts/muon1/setup_extra.py --setup "$OUT/SETUP.json" --base-out "$BASE_A_OUT" --base-key base_run_adamw
  python3 scripts/muon1/setup_extra.py --setup "$OUT/SETUP.json" --base-out "$BASE_M_OUT" --base-key base_run_muon
  CFG_MAX_MODEL_LEN=$MAX_MODEL_LEN resolved_config "$OUT/CONFIG.yaml" "${TRAIN_ARGS[@]}"
  # CONFIG_DIFF.txt: the CONFIG.yaml of the base run of this setting against this CONFIG.yaml, each output root replaced by OUTPUT_ROOT
  sed "s#$BASE_OUT#OUTPUT_ROOT#g" "$BASE_OUT/CONFIG.yaml" > "$OUT/logs/CONFIG_BASE_NORMALIZED.yaml"
  sed "s#$OUT#OUTPUT_ROOT#g" "$OUT/CONFIG.yaml" > "$OUT/logs/CONFIG_NORMALIZED.yaml"
  diff "$OUT/logs/CONFIG_BASE_NORMALIZED.yaml" "$OUT/logs/CONFIG_NORMALIZED.yaml" > "$OUT/CONFIG_DIFF.txt" || true
  cp "$BASE_A_OUT/prompts/P.json" "$OUT/prompts/P.json"  # served prompts of P from the AdamW base run (PROMPTS.json)
  stage_time stage S1 $((SECONDS - t0))
  touch "$OUT/S1_DONE"
fi

# ---------- servers on GPU 0, one at a time: no judge beside a model server or the training ----------
JUDGE_PORT=$(free_port)
JUDGE_PG=""
start_judge() {
  check_gpus judge-server $GPU
  CUDA_VISIBLE_DEVICES=$GPU VLLM_CACHE_ROOT=$S2ROOT/cache/vllm-judge setsid env -u PYTHONPATH \
    "$JUDGE_ENV/bin/vllm" serve "$JUDGE_DIR" --served-model-name "$JUDGE_NAME" \
    --host 127.0.0.1 --port "$JUDGE_PORT" --tensor-parallel-size 1 --gpu-memory-utilization 0.85 \
    --max-model-len 16384 >> "$OUT/logs/judge_server.log" 2>&1 &
  JUDGE_PG=$!
  PGIDS+=("$JUDGE_PG")
  wait_ready "$JUDGE_PORT" "$JUDGE_PG" 1800
  echo "judge ready on port $JUDGE_PORT"
}
stop_judge() {
  [[ -n "$JUDGE_PG" ]] && stop_group "$JUDGE_PG"
  JUDGE_PG=""
}
judge_failed() {  # call name, exit code of the watched call
  if (( $2 == 124 )); then echo "STOP: no progress of $1 for $STALL_LIMIT s. Last judge server log lines:"
  else echo "STOP: $1 failed (exit $2). Last judge server log lines:"; fi
  tail -20 "$OUT/logs/judge_server.log"
  exit 14
}

# ---------- standalone evaluation (S4): phase 1 inference with the model server, phase 2 judge ----------
eval_files() {  # tag
  local wd="$OUT/evals/$1"
  mkdir -p "$wd/done" "$wd/done_infer" "$wd/logs"
  cp "$REPO"/eval/{run_eval.sh,infer.py,judge_qwenlm.py,cal_acc.py,prepare_data.py} "$wd/"
  cp "$OUT"/inputs/eval_json/*.json "$wd/"
}
oom_in() { grep -qiE 'CUDA out of memory|OutOfMemoryError|torch.OutOfMemoryError' "$1"; }

infer_once() {  # tag model_dir gpu_util bench... ; return 0 done, 3 GPU out of memory, 1 other
  local tag=$1 dir=$2 util=$3; shift 3
  local wd="$OUT/evals/$tag" log="$OUT/logs/server_${tag}_u${util}.log" port pg b t0 rc n_err
  port=$(free_port)
  check_gpus "server-$tag" $GPU
  CUDA_VISIBLE_DEVICES=$GPU setsid vllm serve "$dir" --served-model-name "$tag" --host 127.0.0.1 \
    --port "$port" --tensor-parallel-size 1 "${MODEL_SERVER_ARGS[@]}" \
    --gpu-memory-utilization "$util" --trust-remote-code --dtype bfloat16 >> "$log" 2>&1 &
  pg=$!
  PGIDS+=("$pg")
  if ! wait_ready "$port" "$pg" 1800; then stop_group "$pg"; if oom_in "$log"; then return 3; fi; return 1; fi
  if [[ ! -f "$OUT/prompts/$tag.json" ]]; then
    python3 scripts/repro2/prompts.py render --tag "$tag" --model-dir "$dir" --port "$port" \
      --eval-json-dir "$OUT/inputs/eval_json" --benches "$BENCHES_JSON" --out "$OUT/prompts/$tag.json" \
      || { stop_group "$pg"; echo "prompt render of $tag failed"; return 1; }
  fi
  for b in "$@"; do
    t0=$SECONDS
    for pass in 1 2; do  # pass 2 retries the records with an API error (infer.py resumes from its output file)
      rc=0
      watched "infer $tag/$b pass $pass" "$wd/logs/$b.infer.log" "$wd/model_answer/$b" -- \
        env -C "$wd" RUN_PHASES=infer BENCHMARK="$b" API_BASE="http://127.0.0.1:$port/v1/" OPENAI_MODEL_ID="$tag" \
          MODEL_NAME="$tag" ENABLE_THINKING=False MAX_TOKENS=8192 bash run_eval.sh >> "$wd/logs/$b.infer.log" 2>&1 || rc=$?
      if (( rc == 124 )); then
        echo "STOP: no progress of the inference of $tag $b for $STALL_LIMIT s. Last server log lines:"; tail -20 "$log"
        stop_group "$pg"; return 1
      fi
      if ! curl -sf "http://127.0.0.1:$port/v1/models" > /dev/null; then
        echo "server $tag stopped during $b"; stop_group "$pg"; if oom_in "$log"; then return 3; fi; return 1
      fi
      if (( rc != 0 )); then stop_group "$pg"; echo "inference of $tag $b failed (exit $rc)"; return 1; fi
      n_err=$(python3 scripts/repro2/answer_errors.py "$wd/model_answer/$b/${tag}_seed42_answer.jsonl") \
        || { stop_group "$pg"; echo "no answer file for $tag $b"; return 1; }
      (( n_err == 0 )) && break
    done
    echo "records_with_api_error_after_retry=$n_err gpu_memory_utilization=$util" > "$wd/done_infer/$b.txt"
    stage_time standalone_infer "$tag/$b" $((SECONDS - t0))
    echo "$tag $b inference: $(cat "$wd/done_infer/$b.txt")"
  done
  stop_group "$pg"
  return 0
}

eval_infer() {  # tag model_dir
  local tag=$1 dir=$2
  local wd="$OUT/evals/$tag" todo b util rc
  eval_files "$tag"
  util=$(cat "$wd/gpu_util.txt" 2>/dev/null || echo "$EVAL_GPU_UTIL")
  while true; do
    todo=()
    for b in "${BENCHES[@]}"; do
      if [[ -f "$wd/done_infer/$b.txt" ]]; then echo "$tag $b: inference finished in an earlier start, skip"; else todo+=("$b"); fi
    done
    if (( ${#todo[@]} == 0 )) && [[ -f "$OUT/prompts/$tag.json" ]]; then return 0; fi
    echo "$util" > "$wd/gpu_util.txt"
    rc=0; infer_once "$tag" "$dir" "$util" "${todo[@]}" || rc=$?
    case $rc in
      0) return 0 ;;
      3) # DIRECTIVE-VLM-VISIONOPD-REPRO-003-001: lower by 0.05 down to 0.75
        echo "GPU out of memory in the evaluation of $tag at gpu_memory_utilization $util"
        util=$(awk -v u="$util" 'BEGIN { printf "%.2f", u - 0.05 }')
        if ! awk -v u="$util" -v m="$EVAL_GPU_UTIL_MIN" 'BEGIN { exit !(u >= m - 1e-9) }'; then
          echo "STOP: GPU out of memory in the evaluation of $tag at gpu_memory_utilization $EVAL_GPU_UTIL_MIN. ET sends QUESTION to DT."; exit 12
        fi ;;
      *) echo "STOP: inference of $tag failed. See $OUT/logs and $wd/logs."; exit 13 ;;
    esac
  done
}

eval_judge() {  # tag ; the judge server must be up
  local tag=$1 wd="$OUT/evals/$1" b t0
  for b in "${BENCHES[@]}"; do
    if [[ -f "$wd/done/$b.txt" ]]; then echo "$tag $b: judged in an earlier start, skip"; continue; fi
    t0=$SECONDS
    : > "$wd/logs/$b.log"
    watched "judge $tag/$b" "$wd/logs/$b.log" -- \
      env -C "$wd" RUN_PHASES=judge BENCHMARK="$b" API_BASE="http://127.0.0.1:1/v1/" OPENAI_MODEL_ID="$tag" \
        MODEL_NAME="$tag" ENABLE_THINKING=False MAX_TOKENS=8192 JUDGE_API_BASE="http://127.0.0.1:$JUDGE_PORT/v1" \
        JUDGE_MODEL="$JUDGE_NAME" bash run_eval.sh >> "$wd/logs/$b.log" 2>&1 || judge_failed "judge $tag/$b" $?
    sed -n '/\[3\/4\]/,$p' "$wd/logs/$b.log" | grep -v 'LLM Judge:' > "$wd/done/$b.txt"
    stage_time standalone_judge "$tag/$b" $((SECONDS - t0))
    echo "$tag $b: $(grep -m1 -E 'Acc|average' "$wd/done/$b.txt")"
  done
}

# ---------- S3: each start resumes from the newest checkpoint (trainer.resume_mode=auto) ----------
START_N=$(grep -c '^=== S3 start' "$OUT/train.log" 2>/dev/null || true)
train_once() {  # [extra environment assignments]
  START_N=$((START_N + 1))
  echo "=== S3 start $START_N $(date -Is) newest checkpoint: $(cat "$OUT/checkpoints/latest_checkpointed_iteration.txt" 2>/dev/null || echo none)" \
    | tee -a "$OUT/train.log"
  local resume_env=()
  [[ "$PILOT" == 1 ]] && resume_env=(RESUME_CHECK_PATH="$OUT/logs/resume_check.jsonl")
  setsid env CUDA_VISIBLE_DEVICES=$GPU WORLD_SIZE=1 MAX_MODEL_LEN="$MAX_MODEL_LEN" \
    UPDATE_NORMS_PATH="$OUT/UPDATE_NORMS.tsv" VERL_FILE_LOGGER_PATH="$OUT/train_metrics.jsonl" \
    OPTIM_PARAMS_PATH="$OUT/OPTIM_PARAMS.json" TEACHER_PROMPT_CHECK_PATH="$OUT/TEACHER_PROMPT_CHECK.json" \
    ${resume_env[@]+"${resume_env[@]}"} "$@" \
    TENSORBOARD_DIR="$OUT/tensorboard" bash scripts/run_vision_opd.sh "${TRAIN_ARGS[@]}" >> "$OUT/train.log" 2>&1 &
  local pg=$! rc=0
  PGIDS+=("$pg")
  local pv_stop=(--stop-on-pixel-values-mismatch)  # full run: stop at a PIXEL_VALUES_CHECK mismatch
  [[ "$PILOT" == 1 ]] && pv_stop=()  # pilot: report the record, do not stop
  python3 scripts/repro2/watch_training.py --pgid "$pg" --out "$OUT" --expected "$EXPECTED_RESPONSES" \
    ${pv_stop[@]+"${pv_stop[@]}"} &
  local watcher=$!
  wait "$pg" || rc=$?
  stop_group "$pg"  # also a process that stays in the group after the main process ends; the watcher then ends
  wait "$watcher" || true
  local resumed
  resumed=$(sed -n "/^=== S3 start $START_N /,\$p" "$OUT/train.log" | grep -a -m1 -o 'RESUMED_FROM_GLOBAL_STEP [0-9]*' || true)
  echo "S3 start $START_N: exit $rc, ${resumed:-no resume (training from step 0)}"
  return $rc
}
watch_stop() {
  if [[ -f "$OUT/WATCH_STOP.txt" ]]; then
    echo "STOP: $(cat "$OUT/WATCH_STOP.txt"). ET sends QUESTION to DT with the log."
    exit 20
  fi
}

t0=$SECONDS
if [[ -f "$OUT/S3_DONE" ]]; then
  echo "S3 finished in an earlier start, skip"
else
  if [[ -n "$STOP_STEP" && ! -f "$OUT/logs/checkpoint_dirs_at_stop.txt" ]]; then
    check_gpus "S3-pilot-stop" $GPU
    rc=0; train_once STOP_AFTER_SAVE_STEP="$STOP_STEP" || rc=$?
    watch_stop
    if [[ $rc != 0 ]]; then echo "STOP: the pilot start before the stop failed (exit $rc)."; exit 22; fi
    (cd "$OUT/checkpoints" && ls -d global_step_*) > "$OUT/logs/checkpoint_dirs_at_stop.txt"
    echo "checkpoints at the stop: $(tr '\n' ' ' < "$OUT/logs/checkpoint_dirs_at_stop.txt")"
    if [[ "$(cat "$OUT/logs/checkpoint_dirs_at_stop.txt")" != "global_step_$STOP_STEP" ]]; then
      echo "STOP: the checkpoints at the stop are not only global_step_$STOP_STEP."; exit 23
    fi
  fi
  for attempt in 1 2; do  # fallback row: start the training again one time; it resumes from the newest checkpoint
    check_gpus "S3-attempt-$attempt" $GPU
    rc=0; train_once || rc=$?
    watch_stop
    [[ $rc == 0 ]] && break
    echo "training stopped with exit code $rc (attempt $attempt)"
    if [[ $attempt == 2 ]]; then echo "STOP: second training stop. ET sends QUESTION to DT."; exit 21; fi
    sleep 60
  done
  STEP_DIR="$OUT/checkpoints/global_step_$N_STEPS"
  test "$(cat "$OUT/checkpoints/latest_checkpointed_iteration.txt")" == "$N_STEPS"
  (cd "$OUT/checkpoints" && ls -d global_step_*) > "$OUT/logs/checkpoint_dirs.txt"
  # final model: merge the actor shards with scripts/merge_checkpoint.sh, which deletes the top-level files of the
  # step folder; data.pt stays in logs/ during the merge, so the kept checkpoint stays whole
  mv "$STEP_DIR/data.pt" "$OUT/logs/data.pt.merge"
  bash scripts/merge_checkpoint.sh "$STEP_DIR" > "$OUT/logs/merge.log" 2>&1
  rm -rf "${OUT:?}/$SETTING"; mkdir -p "$OUT/$SETTING"
  find "$STEP_DIR" -mindepth 1 -maxdepth 1 -type f -exec mv {} "$OUT/$SETTING/" \;
  mv "$OUT/logs/data.pt.merge" "$STEP_DIR/data.pt"
  test -f "$OUT/$SETTING/config.json"
  if [[ "$SETTING" == S_M ]]; then
    python3 scripts/muon1/setup_extra.py --setup "$OUT/SETUP.json" --optim-params "$OUT/OPTIM_PARAMS.json"
  fi
  touch "$OUT/S3_DONE"
fi
stage_time stage S3_train $((SECONDS - t0))

# ---------- S4 inference of the final model, then one judge server for S3_score and the judge phase of S4 ----------
t0=$SECONDS
eval_infer "$SETTING" "$OUT/$SETTING"
stage_time stage S4_infer $((SECONDS - t0))
start_judge
t0=$SECONDS
mkdir -p "$OUT/evalsteps"
watched "judge evalsteps" "$OUT/evalsteps" -- \
  python3 scripts/repro2/score_evalsteps.py --out "$OUT" --judge-api-base "http://127.0.0.1:$JUDGE_PORT/v1" \
  --judge-model "$JUDGE_NAME" || judge_failed "judge evalsteps" $?
stage_time stage S3_score $((SECONDS - t0))
t0=$SECONDS
eval_judge "$SETTING"
stage_time stage S4_judge $((SECONDS - t0))
stop_judge

# ---------- S5 of this run (the tables of both runs follow in scripts/opsd1/run_opsd1.sh) ----------
t0=$SECONDS
python3 scripts/repro2/prompts.py assemble --prompt-dir "$OUT/prompts" --rollout-dir "$OUT/rollouts" \
  --evalsteps-raw-dir "$OUT/evalsteps_raw" --out "$OUT/PROMPTS.json" --tags "P,$SETTING"
if [[ -n "$STOP_STEP" ]]; then
  python3 scripts/muon1/resume_check.py --events "$OUT/logs/resume_check.jsonl" \
    --checkpoints-at-stop "$OUT/logs/checkpoint_dirs_at_stop.txt" --out "$OUT/RESUME_CHECK.json"
fi
stage_time stage S5_run $((SECONDS - t0))
kill "$SAMPLER_GPU" "$SAMPLER" "$SAMPLER_PROC" 2>/dev/null || true
python3 scripts/repro2/manifest.py --out "$OUT"
touch "$OUT/S5_DONE"
echo "end $(date -Is)"
