#!/bin/bash
# Milestone 2 measurements on the board: baseline vs compressed, same runtime, the handout's protocol.
#
#   baseline  released ckpt + full mT5-base, source frame rate     (the model before this project)
#   s1        pruned ckpt + pruned mT5 (vocab 250k -> 26k), source rate
#   shipped   pruned ckpt + pruned mT5, thinned to 24 fps            (what the demo runs)
#
# Every arm: RTMW-l-m 256x192 FP16 TRT engine for pose (the deploy precision without the project),
# LM in PyTorch FP32 on the GPU, beam 4, cap 64, batch 1. results/e2e_clips100.txt is the 931-clip
# test set sorted by duration and sampled at 100 quantile midpoints -- the rule that reproduces
# e2e_clips30.txt exactly, so P99 rests on 300 sentences and >1,000 real pose frames per arm.
# --warmup 200 pose inferences on a real frame is >= 2 s at ~13 ms each.
#
#   SESSION=1 ./jetson/m2_board.sh          # latency + energy, all arms
#   SESSION=2 ./jetson/m2_board.sh          # again, after a reboot or on another day
#   ACC=1 ./jetson/m2_board.sh              # accuracy on the 931-clip set (once; deterministic)
set -u
cd "$(dirname "$0")/.."
SESSION=${SESSION:?set SESSION=1 or 2}
LIST=results/e2e_clips100.txt
OUT=results/m2/session$SESSION
ENG=models/rtmw/rtmw-l-m_256x192_fp16.engine
mkdir -p "$OUT" results/logs
STATE="$OUT/board_state.jsonl"
GPU=/sys/devices/platform/bus@0/17000000.gpu/devfreq/17000000.gpu

for f in weights/openasl_pose_only_slt.pth weights/mt5-base weights/openasl_pose_only_slt_pruned.pth \
         weights/mt5-base-openasl-pruned "$ENG" "$LIST"; do
  [ -e "$f" ] || { echo "[m2] missing $f -- stop and tell the LM track"; exit 1; }
done

# Same clean-board gate as e2e_clips30.sh: 15 W, GPU max 612 MHz, nobody else's load, cool die.
board_state() {
  local mode max foreign fcmds others ours tj free
  mode=$(nvpmodel -q 2>/dev/null | head -1 | sed 's/NV Power Mode: //')
  max=$(( $(cat $GPU/max_freq) / 1000000 ))
  foreign=$(ps -eo user,pcpu,comm --sort=-pcpu | awk 'NR>1 && $1!="tgoyal" && $1!="root" && $2+0>1.0' | wc -l)
  fcmds=$(ps -eo user,pcpu,comm --sort=-pcpu | awk 'NR>1 && $1!="tgoyal" && $1!="root" && $2+0>1.0 {printf "%s:%s:%s ", $1,$3,$2}')
  others=$(docker ps --format '{{.Names}}' | grep -vx slt-work | wc -l)
  ours=$(docker exec slt-work sh -c 'pgrep -fc [p]ython || true' 2>/dev/null | head -1); ours=${ours:-0}
  tj=$(timeout 2.5 tegrastats --interval 1000 2>/dev/null | tail -1 | grep -o 'tj@[0-9.]*' | cut -d@ -f2)
  free=$(awk '/MemFree/{printf "%d", $2/1024}' /proc/meminfo)
  echo "{\"label\": \"$1\", \"session\": $SESSION, \"host\": \"$(hostname)\", \"time\": \"$(date -Is)\", \"power_mode\": \"$mode\", \"gpu_max_MHz\": $max, \"users\": $(who | wc -l), \"foreign_procs_gt1pct\": $foreign, \"foreign\": \"$fcmds\", \"other_containers\": $others, \"our_python_procs\": $ours, \"tj_C\": \"${tj:-NA}\", \"memfree_MB\": $free, \"uptime_s\": $(cut -d. -f1 /proc/uptime)}" | tee -a "$STATE"
  [ "$mode" = "15W" ] && [ "$max" -eq 612 ] && [ "$foreign" -eq 0 ] && [ "$others" -eq 0 ] && [ "$ours" -eq 0 ] \
    && [ "${tj%.*}" -lt 60 ] 2>/dev/null
}

arm_args() {
  case $1 in
    baseline) echo "--ckpt weights/openasl_pose_only_slt.pth --mt5 weights/mt5-base" ;;
    s1)       echo "--ckpt weights/openasl_pose_only_slt_pruned.pth --mt5 weights/mt5-base-openasl-pruned" ;;
    shipped)  echo "--ckpt weights/openasl_pose_only_slt_pruned.pth --mt5 weights/mt5-base-openasl-pruned --keep-fps 24" ;;
  esac
}

if [ "${ACC:-0}" = 1 ]; then
  # shipped's accuracy is already results/eval_n931_pruned_ours_fps24.json (board, same poses/flags)
  for arm in baseline s1; do
    o=results/eval_n931_${arm}_ours_fpssrc.json
    [ -s "$o" ] && { echo "[m2] $o exists, skipping"; continue; }
    a=$(arm_args $arm)
    ./jetson/run.sh exec-batch python3 -m unisign.eval_openasl $a \
        --poses results/pkl_split_rtmw_fp16 --labels data/openasl_labels/labels.test \
        --device cuda --num-beams 4 --max-new-tokens 64 --expect-n 931 --out "$o" \
        > "results/logs/m2_acc_$arm.log" 2>&1
    echo "[m2] accuracy $arm exit=$? $(date +%T)"
  done
  exit 0
fi

for arm in ${ARMS:-baseline s1 shipped}; do
  sj="$OUT/e2e_$arm.json"
  if [ -s "$sj" ]; then echo "[m2] $arm already done, skipping"; continue; fi
  ok=0
  for i in $(seq 1 20); do
    if board_state "before_$arm"; then ok=1; break; fi
    echo "[m2] $arm: board not clean (try $i/20), waiting 30 s"; sleep 30
  done
  [ $ok -ne 1 ] && { echo "[m2] $arm SKIPPED: board never clean for 10 min, no number recorded"; continue; }
  python3 jetson/drop_file_cache.py --target-free-mb=4000 2>&1 | tail -1
  echo "[m2] === session $SESSION $arm $(date +%T)"
  fd="$OUT/foreign_during_$arm.txt"; : > "$fd"
  ( while true; do
      e=$(ps -eo user,pcpu,comm --sort=-pcpu | awk 'NR>1 && $1!="tgoyal" && $1!="root" && $2+0>1.0 {printf "%s:%s:%s ", $1,$3,$2}')
      [ -n "$e" ] && echo "$(date +%T) $e"
      sleep 10
    done ) >> "$fd" 2>&1 &
  mon=$!
  ./jetson/run.sh exec-batch python3 -m unisign.e2e_translate \
      --engine "$ENG" $(arm_args $arm) \
      --clip-list "$LIST" --clips-dir data/clips \
      --num-beams 4 --max-new-tokens 64 --repeat 3 --warmup 200 \
      --power-interval-ms 50 \
      --out "$sj" --power-json "$OUT/power_$arm.json" \
      > "results/logs/m2_s${SESSION}_$arm.log" 2>&1
  rc=$?
  kill $mon 2>/dev/null; wait $mon 2>/dev/null
  echo "[m2] $arm exit=$rc $(date +%T) (samples with foreign load: $(wc -l < "$fd"))"
  board_state "after_$arm" > /dev/null || echo "[m2] $arm: board was NOT clean at the end -- check $STATE"
  [ $rc -ne 0 ] && tail -8 "results/logs/m2_s${SESSION}_$arm.log"
  sleep 5
done
