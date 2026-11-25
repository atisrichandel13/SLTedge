#!/bin/bash
# End-to-end on the board over 30 test clips x 3 repeats, three pose front ends, one LM.
# Answers ASK-LATENCY-CLIP-COUNT-2026-11-04: every earlier e2e row was 3 repeats of ONE clip, which
# measures run-to-run jitter, not the across-sentence variance that governs RTF (the decoder scales with
# output tokens, the pose stage with frames). results/e2e_clips30.txt is the 931-clip test set sorted
# by duration and sampled at 30 evenly spaced quantiles -- a rule, not a choice.
#
#   shipped   RTMW-l-m 256x192 FP16                       (the deployed baseline, re-measured here)
#   xl        RTMW-x-l 256x192 FP16                       (§L33: +0.83 BLEU-4 established)
#   xl_yolo   RTMW-x-l + yolox-tiny box on the authors' 224 square (the board finds the signer)
#   adapt     RTMW-l-m FP16 + the Block 6 24 fps adapted pose stack (s42, unisign.overlay_adapted)
#   xl_adapt  RTMW-x-l FP16 + the same adapted checkpoint
#
# Same LM for all: pruned checkpoint (the adapt arms swap in only the 343 adapted pose-stack tensors),
# pre-pruned mT5 dir, FP32, beam 4, cap 64, 24 fps. OUT= puts a session in its own directory, so a
# re-measured baseline never overwrites an earlier one:
#   ARMS="shipped adapt xl_adapt" OUT=results/e2e_clips30_adapt ./jetson/e2e_clips30.sh
#   ./jetson/e2e_clips30.sh            # all arms, skipping any already written
#   ARMS="xl" ./jetson/e2e_clips30.sh
set -u
cd "$(dirname "$0")/.."
CKPT=weights/openasl_pose_only_slt_pruned.pth
ADAPT_CKPT=weights/block6/pruned_adapt24_s42.pth
MT5=weights/mt5-base-openasl-pruned
LIST=results/e2e_clips30.txt
OUT=${OUT:-results/e2e_clips30}
LM_ENG=models/rtmw/rtmw-l-m_256x192_fp16.engine
XL_ENG=models/rtmw_xl/rtmw-x-l_256x192_fp16.engine
DET_ENG=models/yolox_tiny/yolox_tiny_prenms_fp16.engine
mkdir -p "$OUT" results/logs
STATE="$OUT/board_state.jsonl"
GPU=/sys/devices/platform/bus@0/17000000.gpu/devfreq/17000000.gpu

# Summed cgroup CPU time (usec) of every running container except ours. Other users' containers on
# this board are often idle interactive shells left open for days; what matters is whether they run.
other_cpu_usec() {
  local me t=0 id u
  me=$(docker inspect -f '{{.Id}}' slt-work 2>/dev/null)
  for id in $(docker ps -q --no-trunc); do
    [ "$id" = "$me" ] && continue
    u=$(awk '/^usage_usec/{print $2}' /sys/fs/cgroup/system.slice/docker-$id.scope/cpu.stat 2>/dev/null)
    t=$((t + ${u:-0}))
  done
  echo $t
}

# One JSON line of the conditions a latency number depends on. The board is shared: a number taken
# while another user's job holds the CPU or GPU is not a measurement of our pipeline.
# Other containers (2026-11-25): no longer "none may exist" but "none may use CPU" -- their summed
# cgroup CPU over the ~2.5 s tegrastats window must stay under 1 % of one core -- and the GPU must be
# idle (GR3D under 5 %) before an arm starts. Their processes also run as non-root users, so the
# foreign-process count below sees them too.
board_state() {   # $1 = label
  local mode max foreign fcmds others ours tj free c0 c1 t0 t1 ocpu ts gr3d
  mode=$(nvpmodel -q 2>/dev/null | head -1 | sed 's/NV Power Mode: //')
  max=$(( $(cat $GPU/max_freq) / 1000000 ))
  foreign=$(ps -eo user,pcpu,comm --sort=-pcpu | awk 'NR>1 && $1!="tgoyal" && $1!="root" && $2+0>1.0' | wc -l)
  fcmds=$(ps -eo user,pcpu,comm --sort=-pcpu | awk 'NR>1 && $1!="tgoyal" && $1!="root" && $2+0>1.0 {printf "%s:%s:%s ", $1,$3,$2}')
  others=$(docker ps --format '{{.Names}}' | grep -vx slt-work | wc -l)
  ours=$(docker exec slt-work sh -c 'pgrep -fc [p]ython || true' 2>/dev/null | head -1); ours=${ours:-0}
  c0=$(other_cpu_usec); t0=$(date +%s%N)
  ts=$(timeout 2.5 tegrastats --interval 1000 2>/dev/null | tail -1)
  c1=$(other_cpu_usec); t1=$(date +%s%N)
  ocpu=$(( (c1 - c0) * 100000 / ((t1 - t0) / 1000) ))   # thousandths of a percent of one core
  [ $ocpu -lt 0 ] && ocpu=0
  tj=$(echo "$ts" | grep -o 'tj@[0-9.]*' | cut -d@ -f2)
  gr3d=$(echo "$ts" | grep -o 'GR3D_FREQ [0-9]*' | awk '{print $2}')
  free=$(awk '/MemFree/{printf "%d", $2/1024}' /proc/meminfo)
  echo "{\"label\": \"$1\", \"time\": \"$(date -Is)\", \"power_mode\": \"$mode\", \"gpu_max_MHz\": $max, \"users\": $(who | wc -l), \"foreign_procs_gt1pct\": $foreign, \"foreign\": \"$fcmds\", \"other_containers\": $others, \"other_containers_cpu_pct\": $(awk -v x=$ocpu 'BEGIN{printf "%.3f", x/1000}'), \"gr3d_pct\": ${gr3d:-null}, \"our_python_procs\": $ours, \"tj_C\": \"${tj:-NA}\", \"memfree_MB\": $free}" | tee -a "$STATE"
  [ "$mode" = "15W" ] && [ "$max" -eq 612 ] && [ "$foreign" -eq 0 ] && [ "$ocpu" -lt 1000 ] && [ "$ours" -eq 0 ] \
    && [ "${gr3d:-100}" -lt 5 ] && [ "${tj%.*}" -lt 60 ] 2>/dev/null
}

for arm in ${ARMS:-shipped xl xl_yolo}; do
  case $arm in
    shipped)  eng=$LM_ENG; extra=""; ck=$CKPT ;;
    xl)       eng=$XL_ENG; extra=""; ck=$CKPT ;;
    xl_yolo)  eng=$XL_ENG; extra="--det-engine $DET_ENG --det-size 416"; ck=$CKPT ;;
    adapt)    eng=$LM_ENG; extra=""; ck=$ADAPT_CKPT ;;
    xl_adapt) eng=$XL_ENG; extra=""; ck=$ADAPT_CKPT ;;
    *) echo "unknown arm $arm"; continue ;;
  esac
  sj="$OUT/e2e_$arm.json"
  if [ -s "$sj" ]; then echo "[e2e30] $arm already done, skipping"; continue; fi
  ok=0
  for i in $(seq 1 20); do
    if board_state "before_$arm"; then ok=1; break; fi
    echo "[e2e30] $arm: board not clean (try $i/20), waiting 30 s"; sleep 30
  done
  if [ $ok -ne 1 ]; then echo "[e2e30] $arm SKIPPED: board never clean for 10 min, no number recorded"; continue; fi
  users=$(who | wc -l)
  foreign=$(ps -eo user,pcpu,comm --sort=-pcpu | awk 'NR>1 && $1!="tgoyal" && $1!="root" && $2+0>1.0' | wc -l)
  python3 jetson/drop_file_cache.py --target-free-mb=4000 2>&1 | tail -1
  free=$(awk '/MemFree/{printf "%d", $2/1024}' /proc/meminfo)
  echo "[e2e30] === $arm  (users=$users foreign=$foreign memfree=${free}MB after reclaim) $(date +%T)"
  # sample other users' load DURING the arm; a line is written only when there is some (a process of
  # theirs over 1 % CPU, or their containers together over 1 % of one core in the last 10 s)
  fd="$OUT/foreign_during_$arm.txt"; : > "$fd"
  ( pc=$(other_cpu_usec); pt=$(date +%s%N)
    while true; do
      sleep 10
      e=$(ps -eo user,pcpu,comm --sort=-pcpu | awk 'NR>1 && $1!="tgoyal" && $1!="root" && $2+0>1.0 {printf "%s:%s:%s ", $1,$3,$2}')
      c=$(other_cpu_usec); t=$(date +%s%N)
      oc=$(( (c - pc) * 100000 / ((t - pt) / 1000) )); pc=$c; pt=$t
      [ $oc -ge 1000 ] && e="$e other_containers_cpu=$(awk -v x=$oc 'BEGIN{printf "%.1f", x/1000}')%"
      [ -n "$e" ] && echo "$(date +%T) $e"
    done ) >> "$fd" 2>&1 &
  mon=$!
  ./jetson/run.sh exec-batch python3 -m unisign.e2e_translate \
      --engine "$eng" $extra \
      --clip-list "$LIST" --clips-dir data/clips \
      --ckpt "$ck" --mt5 "$MT5" \
      --num-beams 4 --keep-fps 24 --repeat 3 \
      --power-interval-ms 50 \
      --out "$sj" --power-json "$OUT/power_$arm.json" \
      > "results/logs/$(basename "$OUT")_$arm.log" 2>&1
  rc=$?
  kill $mon 2>/dev/null; wait $mon 2>/dev/null
  echo "[e2e30] $arm exit=$rc $(date +%T) (users_after=$(who | wc -l), samples with foreign load: $(wc -l < "$fd"))"
  board_state "after_$arm" > /dev/null || echo "[e2e30] $arm: board was NOT clean at the end -- check $STATE before trusting this arm"
  [ $rc -ne 0 ] && tail -8 "results/logs/$(basename "$OUT")_$arm.log"
  sleep 5
done
