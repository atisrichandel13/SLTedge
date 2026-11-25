#!/bin/bash
# Block 6 adapted model (24 fps) on the 931-clip TEST split -- never scored there before. Board CUDA
# scorer; the deployed checkpoint with only the adapted pose stack swapped in (unisign.overlay_adapted),
# so each contrast against the un-adapted board eval has one axis. Config identical to
# eval_n931_pruned_ours_fps24.json (the shipped 21.731): FP32 LM, batch 1, max_length 256, 24 fps,
# beam 4, cap 64.
#
#   s42 (the run of record) on RTMW-l-m FP16 keypoints   -- the shipped extractor
#   s42                    on RTMW-x-l FP16 keypoints    -- the §L33 candidate extractor
#   s43, s44               on RTMW-l-m FP16 keypoints    -- seed spread (dev had s44 = un-adapted)
#
# Each adapted checkpoint is 570 MB and the shared board's disk runs ~98 % full, so s43/s44 are built,
# scored and deleted one at a time; only s42 (needed by the e2e arms) is kept. SEEDS picks the runs:
#   nohup setsid ./jetson/adapt_test_n931.sh > results/logs/adapt_test_n931.log 2>&1 < /dev/null &
#   SEEDS="43 44" nohup setsid ./jetson/adapt_test_n931.sh > results/logs/adapt_test_n931_s4344.log 2>&1 < /dev/null &
set -u
cd "$(dirname "$0")/.."
BASE=weights/openasl_pose_only_slt_pruned.pth
MT5=weights/mt5-base-openasl-pruned
KEEP=42
mkdir -p weights/block6 results/logs
echo "[adapt] start $(date -Is) seeds=${SEEDS:-42 43 44}  disk: $(df -h / | awk 'NR==2{print $4" free"}')"

build() {  # $1 seed -> weights/block6/pruned_adapt24_s$1.pth
  local o=weights/block6/pruned_adapt24_s$1.pth
  [ -s "$o" ] && return 0
  ./jetson/run.sh exec-batch python3 -m unisign.overlay_adapted \
      --base $BASE --last weights/block6/fps24_s$1/last.pt --out "$o" 2>&1 | grep -E 'overlay|rror|Exit'
  [ -s "$o" ]
}

ev() {  # $1 seed  $2 tag of the keypoints (lm|xl)  $3 poses dir
  local tag=adapt24_s$1_$2_fp16 ck=weights/block6/pruned_adapt24_s$1.pth
  local out=results/eval_n931_${tag}_board_fps24.json
  if [ -s "$out" ]; then echo "[adapt] $tag already scored"; return; fi
  build "$1" || { echo "[adapt] $tag SKIPPED: could not build $ck"; return; }
  python3 jetson/drop_file_cache.py --target-free-mb=3000 2>&1 | tail -1
  ./jetson/run.sh exec-batch python3 -m unisign.eval_openasl --ckpt "$ck" --mt5 $MT5 --poses "$3" \
      --labels data/openasl_labels/labels.test --device cuda --dtype fp32 --batch-size 1 \
      --max-length 256 --fps 24 --max-new-tokens 64 --num-beams 4 \
      --manifest results/pkl_split_rtmw_fp16.manifest --expect-n 931 \
      --out "$out" > "results/logs/eval_n931_${tag}_board.log" 2>&1
  echo "[adapt] $tag rc=$? $(date +%T) $(grep -o '"bleu4": [0-9.]*' "$out" 2>/dev/null | head -1)"
}

for s in ${SEEDS:-42 43 44}; do
  ev "$s" lm results/pkl_split_rtmw_fp16
  [ "$s" = "$KEEP" ] && ev "$s" xl results/pkl_split_rtmw_xl256_fp16
  [ "$s" = "$KEEP" ] || rm -f "weights/block6/pruned_adapt24_s$s.pth"
done
echo "[adapt] evals done $(date +%T)  disk: $(df -h / | awk 'NR==2{print $4" free"}')"

# Paired CIs, 2000 resamples, seed 0 (the n=931 convention). ~1.7 h each single-threaded on this CPU,
# so they run side by side.
ci() {  # $1 a  $2 b  $3 name
  local out=results/ci_n931_$3.json
  [ -s "$out" ] && return
  [ -s "results/eval_n931_$1_fps24.json" ] && [ -s "results/eval_n931_$2_fps24.json" ] || { echo "[adapt] ci $3 SKIPPED: missing eval"; return; }
  ./jetson/run.sh exec-batch python3 -m unisign.bootstrap_ci results/eval_n931_$1_fps24.json \
      results/eval_n931_$2_fps24.json -n 2000 --seed 0 --out "$out" > "results/logs/ci_n931_$3.log" 2>&1
  echo "[adapt] ci $3 rc=$? $(date +%T)"; grep -E 'bleu4|rouge_l' "results/logs/ci_n931_$3.log"
}
for s in ${SEEDS:-42 43 44}; do
  ci pruned_ours adapt24_s${s}_lm_fp16_board adapt24_s${s}_vs_unadapt_lm_fp16 &
  if [ "$s" = "$KEEP" ]; then
    ci rtmw_xl256_fp16_board adapt24_s${s}_xl_fp16_board adapt24_s${s}_vs_unadapt_xl_fp16 &
    ci pruned_ours           adapt24_s${s}_xl_fp16_board adapt24_s${s}_xl_vs_shipped &
  fi
done
wait
echo "[adapt] DONE $(date -Is)"
