#!/usr/bin/env bash
# Table W split (DIRECTIVE-VLM-VISIONOPD-MUON-001-001): for O_A-B, O_M-B and O_M-O_A, the norm on the keys
# that are F32 in B and the norm on the other matched keys. CPU only. Reads the model directories (read only).
set -euo pipefail

OUT="${OUTPUT_ROOT:?OUTPUT_ROOT must be set}"
RUN_OUT="${RUN_OUT:?RUN_OUT must be set (output root of the run with O_M)}"
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
B200_ROOT=/NHNHOME/WORKSPACE/26mss001_G0
S2ROOT=$B200_ROOT/harness-vad-s2
B_DIR=$B200_ROOT/harness/data/models/Qwen3.5-4B
BASE_OUT="${BASE_OUT:-$S2ROOT/outputs/VLM-VISIONOPD-REPRO-003/TASK-VLM-VISIONOPD-REPRO-003-008}"

export PATH="$B200_ROOT/harness/envs/vad/bin:$PATH"
export PYTHONPATH="$REPO"
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8

mkdir -p "$OUT"
exec > >(tee -a "$OUT/run.log") 2>&1
echo "start $(date -Is) commit $(git rev-parse HEAD) RUN_OUT=$RUN_OUT BASE_OUT=$BASE_OUT"
python3 scripts/muon1/test_w_split.py
python3 scripts/muon1/w_split.py --f32-keys-from "$B_DIR" \
  --pair O_A-B "$B_DIR" "$BASE_OUT/O" \
  --pair O_M-B "$B_DIR" "$RUN_OUT/O_M" \
  --pair O_M-O_A "$BASE_OUT/O" "$RUN_OUT/O_M" \
  --out "$OUT/W_SPLIT.json"
echo "end $(date -Is)"
