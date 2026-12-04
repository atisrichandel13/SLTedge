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
#   SESSION=1 ACC=1 ./jetson/m2_board.sh    # accuracy, all three arms, 931 clips (once; deterministic)
#   SESSION=1 LAYERS=1 ./jetson/m2_board.sh # per-layer precision of the FP16 pose engine (trtexec)
#
# Energy is measured twice per arm: our 50 ms logger (per-stage split) and the course's unmodified
# jetson/power_window.py over /course-power.log (the handout's tool; idle window + timed-loop window).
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

# Who "we" are: whoever runs this, in the container jetson/run.sh uses (SLT_CONTAINER, default
# slt-work). Hard-coding tgoyal / slt-work made the gate refuse every arm for any other login: that
# user's own container counted as "another container". (pose track, 2026-12-03)
ME=$(id -un)
CONTAINER=${SLT_CONTAINER:-slt-work}

# Summed cgroup CPU time (usec) of every running container except ours. Other users often leave
# idle containers (interactive shells) up for days; what matters is whether they run, not whether
# they exist. Same check as e2e_clips30.sh since 2026-11-25 (RESULTS §L36), tested on lpcv-03 both
# ways: 0.000 % on an idle board, 99.4 % with a core spinning in a container.
other_cpu_usec() {
  local me t=0 id u
  me=$(docker inspect -f '{{.Id}}' "$CONTAINER" 2>/dev/null)
  for id in $(docker ps -q --no-trunc); do
    [ "$id" = "$me" ] && continue
    u=$(awk '/^usage_usec/{print $2}' /sys/fs/cgroup/system.slice/docker-$id.scope/cpu.stat 2>/dev/null)
    t=$((t + ${u:-0}))
  done
  echo $t
}

# Clean-board gate: 15 W, GPU max 612 MHz, no other user's process over 1 % CPU, other containers
# together under 1 % of one core over the ~2.5 s tegrastats window, GPU idle (GR3D < 5 %), nothing
# left running in ours, die under 60 C.
board_state() {
  local mode max foreign fcmds others ours tj free c0 c1 t0 t1 ocpu ts gr3d
  mode=$(nvpmodel -q 2>/dev/null | head -1 | sed 's/NV Power Mode: //')
  max=$(( $(cat $GPU/max_freq) / 1000000 ))
  foreign=$(ps -eo user,pcpu,comm --sort=-pcpu | awk -v me="$ME" 'NR>1 && $1!=me && $1!="root" && $2+0>1.0' | wc -l)
  fcmds=$(ps -eo user,pcpu,comm --sort=-pcpu | awk -v me="$ME" 'NR>1 && $1!=me && $1!="root" && $2+0>1.0 {printf "%s:%s:%s ", $1,$3,$2}')
  others=$(docker ps --format '{{.Names}}' | grep -vx "$CONTAINER" | wc -l)
  ours=$(docker exec "$CONTAINER" sh -c 'pgrep -fc [p]ython || true' 2>/dev/null | head -1); ours=${ours:-0}
  c0=$(other_cpu_usec); t0=$(date +%s%N)
  ts=$(timeout 2.5 tegrastats --interval 1000 2>/dev/null | tail -1)
  c1=$(other_cpu_usec); t1=$(date +%s%N)
  ocpu=$(( (c1 - c0) * 100000 / ((t1 - t0) / 1000) ))   # thousandths of a percent of one core
  [ $ocpu -lt 0 ] && ocpu=0
  tj=$(echo "$ts" | grep -o 'tj@[0-9.]*' | cut -d@ -f2)
  gr3d=$(echo "$ts" | grep -o 'GR3D_FREQ [0-9]*' | awk '{print $2}')
  free=$(awk '/MemFree/{printf "%d", $2/1024}' /proc/meminfo)
  echo "{\"label\": \"$1\", \"session\": $SESSION, \"host\": \"$(hostname)\", \"user\": \"$ME\", \"container\": \"$CONTAINER\", \"time\": \"$(date -Is)\", \"power_mode\": \"$mode\", \"gpu_max_MHz\": $max, \"users\": $(who | wc -l), \"foreign_procs_gt1pct\": $foreign, \"foreign\": \"$fcmds\", \"other_containers\": $others, \"other_containers_cpu_pct\": $(awk -v x=$ocpu 'BEGIN{printf "%.3f", x/1000}'), \"gr3d_pct\": ${gr3d:-null}, \"our_python_procs\": $ours, \"tj_C\": \"${tj:-NA}\", \"memfree_MB\": $free, \"uptime_s\": $(cut -d. -f1 /proc/uptime)}" | tee -a "$STATE"
  [ "$mode" = "15W" ] && [ "$max" -eq 612 ] && [ "$foreign" -eq 0 ] && [ "$ocpu" -lt 1000 ] && [ "$ours" -eq 0 ] \
    && [ "${gr3d:-100}" -lt 5 ] && [ "${tj%.*}" -lt 60 ] 2>/dev/null
}

arm_args() {
  case $1 in
    baseline) echo "--ckpt weights/openasl_pose_only_slt.pth --mt5 weights/mt5-base" ;;
    s1)       echo "--ckpt weights/openasl_pose_only_slt_pruned.pth --mt5 weights/mt5-base-openasl-pruned" ;;
    shipped)  echo "--ckpt weights/openasl_pose_only_slt_pruned.pth --mt5 weights/mt5-base-openasl-pruned --keep-fps 24" ;;
  esac
}

if [ "${LAYERS:-0}" = 1 ]; then
  ./jetson/run.sh exec-batch trtexec --loadEngine="$ENG" --dumpLayerInfo --profilingVerbosity=detailed \
      --exportLayerInfo=results/m2/layerinfo_rtmw_fp16.json --iterations=1 --duration=0 --warmUp=0 \
      > results/m2/layerinfo_rtmw_fp16.log 2>&1
  echo "[m2] layer info exit=$? -> results/m2/layerinfo_rtmw_fp16.json"
  exit 0
fi

if [ "${ACC:-0}" = 1 ]; then
  # All three arms on this board, same poses (results/pkl_split_rtmw_fp16, the set behind the
  # earlier shipped row), so the accuracy column comes from one board and one runtime.
  mkdir -p results/m2/acc
  for arm in baseline s1 shipped; do
    o=results/m2/acc/eval_n931_$arm.json
    [ -s "$o" ] && { echo "[m2] $o exists, skipping"; continue; }
    case $arm in
      baseline) a="--ckpt weights/openasl_pose_only_slt.pth --mt5 weights/mt5-base" ;;
      s1)       a="--ckpt weights/openasl_pose_only_slt_pruned.pth --mt5 weights/mt5-base-openasl-pruned" ;;
      shipped)  a="--ckpt weights/openasl_pose_only_slt_pruned.pth --mt5 weights/mt5-base-openasl-pruned --fps 24" ;;
    esac
    # --batch-size 1 is required, not cosmetic: eval_openasl defaults to 8, the shipped row ran at 1,
    # and batching alone changes ~30 % of sentences (RESULTS §L18). dtype / max_length as shipped.
    ./jetson/run.sh exec-batch python3 -m unisign.eval_openasl $a \
        --poses results/pkl_split_rtmw_fp16 --labels data/openasl_labels/labels.test \
        --device cuda --dtype fp32 --batch-size 1 --max-length 256 \
        --num-beams 4 --max-new-tokens 64 --expect-n 931 --out "$o" \
        > "results/m2/acc/eval_n931_$arm.log" 2>&1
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
  # a line only when there is load: another user's process over 1 % CPU, or the other containers
  # together over 1 % of one core in the last 10 s
  ( pc=$(other_cpu_usec); pt=$(date +%s%N)
    while true; do
      sleep 10
      e=$(ps -eo user,pcpu,comm --sort=-pcpu | awk -v me="$ME" 'NR>1 && $1!=me && $1!="root" && $2+0>1.0 {printf "%s:%s:%s ", $1,$3,$2}')
      c=$(other_cpu_usec); t=$(date +%s%N)
      oc=$(( (c - pc) * 100000 / ((t - pt) / 1000) )); pc=$c; pt=$t
      [ $oc -ge 1000 ] && e="$e other_containers_cpu=$(awk -v x=$oc 'BEGIN{printf "%.1f", x/1000}')%"
      [ -n "$e" ] && echo "$(date +%T) $e"
    done ) >> "$fd" 2>&1 &
  mon=$!
  ./jetson/run.sh exec-batch python3 -m unisign.e2e_translate \
      --engine "$ENG" $(arm_args $arm) \
      --clip-list "$LIST" --clips-dir data/clips \
      --num-beams 4 --max-new-tokens 64 --repeat 3 --warmup 200 \
      --power-interval-ms 50 --course-power-log /course-power.log \
      --out "$sj" --power-json "$OUT/power_$arm.json" \
      > "$OUT/e2e_$arm.log" 2>&1
  rc=$?
  kill $mon 2>/dev/null; wait $mon 2>/dev/null
  echo "[m2] $arm exit=$rc $(date +%T) (samples with foreign load: $(wc -l < "$fd"))"
  board_state "after_$arm" > /dev/null || echo "[m2] $arm: board was NOT clean at the end -- check $STATE"
  [ $rc -ne 0 ] && tail -8 "$OUT/e2e_$arm.log"
  sleep 5
done
