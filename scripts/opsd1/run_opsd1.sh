#!/usr/bin/env bash
# The OPSD setting with AdamW (S_A) and with Muon (S_M): scripts/opsd1/run_setting.sh for each setting in SETTINGS
# (in this order) in OUTPUT_ROOT/<setting>, then the tables of both runs in OUTPUT_ROOT/tables when both runs are
# finished. A task that runs S_M only gives the S_A run directory of an earlier task in SA_OUT.
# PILOT=1 goes to each run script (small subsets, a stop and a resume in S3).
set -euo pipefail

OUT="${OUTPUT_ROOT:?OUTPUT_ROOT must be set}"
SETTINGS="${SETTINGS:-S_A S_M}"
SA_OUT="${SA_OUT:-$OUT/S_A}"
SM_OUT="${SM_OUT:-$OUT/S_M}"
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
B200_ROOT=/NHNHOME/WORKSPACE/26mss001_G0
S2ROOT=$B200_ROOT/harness-vad-s2
B_DIR=$B200_ROOT/harness/data/models/Qwen3.5-4B
BASE_A_OUT="${BASE_A_OUT:-$S2ROOT/outputs/VLM-VISIONOPD-REPRO-003/TASK-VLM-VISIONOPD-REPRO-003-008}"
BASE_M_OUT="${BASE_M_OUT:-$S2ROOT/outputs/VLM-VISIONOPD-MUON-001/TASK-VLM-VISIONOPD-MUON-001-003}"
export BASE_A_OUT BASE_M_OUT

mkdir -p "$OUT"
exec > >(tee -a "$OUT/run.log") 2>&1
echo "start $(date -Is) commit $(git -C "$REPO" rev-parse HEAD) SETTINGS=$SETTINGS PILOT=${PILOT:-0} SA_OUT=$SA_OUT SM_OUT=$SM_OUT"

for s in $SETTINGS; do
  case "$s" in
    S_A) run_out=$SA_OUT ;;
    S_M) run_out=$SM_OUT ;;
    *) echo "STOP: unknown setting $s"; exit 2 ;;
  esac
  echo "=== $s in $run_out $(date -Is)"
  SETTING=$s OUTPUT_ROOT=$run_out bash "$REPO/scripts/opsd1/run_setting.sh"
done

if [[ -f "$SA_OUT/S5_DONE" && -f "$SM_OUT/S5_DONE" ]]; then
  echo "=== tables $(date -Is)"
  export PATH="$B200_ROOT/harness/envs/vad/bin:$PATH"
  export PYTHONPATH="$REPO"
  t0=$SECONDS
  python3 "$REPO/scripts/opsd1/tables_opsd.py" --sa-out "$SA_OUT" --sm-out "$SM_OUT" --base-a-out "$BASE_A_OUT" \
    --base-m-out "$BASE_M_OUT" --base-dir "$B_DIR" --tables-dir "$OUT/tables"
  printf 'kind\tname\tseconds\nstage\tS5_tables\t%s\n' $((SECONDS - t0)) > "$OUT/tables/STAGE_TIMES.tsv"
  python3 "$REPO/scripts/repro2/manifest.py" --out "$OUT/tables"
else
  echo "tables wait for both runs: S_A $( [[ -f "$SA_OUT/S5_DONE" ]] && echo finished || echo open ), S_M $( [[ -f "$SM_OUT/S5_DONE" ]] && echo finished || echo open )"
fi
echo "end $(date -Is)"
