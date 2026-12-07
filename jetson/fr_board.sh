#!/bin/bash
# Final-report latency + energy arms on the board: same protocol, gate and logging as m2_board.sh
# (clean-board gate, 100 clips x 3 repeats = 300 sentences per arm, beam 4 / cap 64 / batch 1, our
# 50 ms logger + the course's unmodified power_window.py), new arms. Accuracy arms: jetson/fr_acc.sh.
#
#   baseline     released ckpt + full mT5, source rate              (anchor: same as the M2 baseline)
#   lf_s1        leak-free pruned (26,025, train+dev census), source rate
#   lf_f24       lf_s1 at 24 fps                                    (the final shipped candidate)
#   lf_f24_cap   lf_f24, the translator's 256 frames picked BEFORE pose (--cap-before-pose)
#   ft42_f24     24 fps fine-tuned pose stack (block 6, seed 42) at 24 fps
#   lf_f16/12/8  frame-rate sweep
#   lf_f24_b2/b1 beam width
#   lf_f24_len512  translator reads up to 512 frames
#   fp32pose_f24 lf_f24 with the FP32 (no TF32) pose engine
#   lf_f24_paced lf_f24 with frames released at their capture times (--paced-capture): pose runs
#                during the signing, and the record adds the latency after the signing ends
#   lf_f30       frame-rate sweep, 30 fps point (= source rate for clips at <= 30 fps)
#   lf_f24_pf    lf_f24 with 2 threads reading + preprocessing the next frames during TRT (--prefetch)
#   final        ft42_f24 + --cap-before-pose + --prefetch 2: the configuration the report ships
#   final_paced  final with --paced-capture (live-camera latency after the signing ends)
#   Sessions 3/4 (after a redeploy): ARMS="lf_f24 lf_f30 lf_f24_pf final final_paced", lf_f24 anchoring
#   them to sessions 1/2.
#
#   SESSION=1 ./jetson/fr_board.sh            # every arm not yet written, in ORDER
#   SESSION=2 ORDER=reverse ./jetson/fr_board.sh   # second session runs the arms in reverse order,
#                                                  # so an order effect shows as a session difference
#   BUILD32=1 ./jetson/fr_board.sh            # build the FP32 pose engine (gate first)
set -u
cd "$(dirname "$0")/.."
SESSION=${SESSION:?set SESSION=1 or 2}
LIST=results/e2e_clips100.txt
OUT=results/fr/session$SESSION
ENG=models/rtmw/rtmw-l-m_256x192_fp16.engine
ENG32=models/rtmw/rtmw-l-m_256x192_fp32.engine
mkdir -p "$OUT" results/logs results/fr
STATE="$OUT/board_state.jsonl"
GPU=/sys/devices/platform/bus@0/17000000.gpu/devfreq/17000000.gpu

for f in weights/openasl_pose_only_slt.pth weights/mt5-base weights/openasl_pose_only_slt_pruned_traindev.pth \
         weights/mt5-base-openasl-pruned-26025 weights/block6/fps24_s42_adapted_full.pth "$ENG" "$LIST"; do
  [ -e "$f" ] || { echo "[fr] missing $f -- stop and tell the LM track"; exit 1; }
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

# Other users' processes over 1 % CPU NOW: top's second iteration, a 2 s window. ps's %CPU is the
# process's lifetime average, so an idle shell or agent left running for a day (vho's codex, 3.7 %
# lifetime, 0.0 % now, 2026-12-04) held the M2 gate shut forever while a fresh burst could pass it.
foreign_now() {
  top -b -n 2 -d 2 -w 200 | awk -v me="$ME" '/^top -/{n++} n==2 && $1 ~ /^[0-9]+$/ && $2!=me && $2!="root" && $9+0>1.0 {printf "%s:%s:%s ", $2,$12,$9}'
}

# Clean-board gate: 15 W, GPU max 612 MHz, no other user's process over 1 % CPU, other containers
# together under 1 % of one core over the ~2.5 s tegrastats window, GPU idle (GR3D < 5 %), nothing
# left running in ours, die under 60 C.
board_state() {
  local mode max foreign fcmds others ours tj free c0 c1 t0 t1 ocpu ts gr3d
  mode=$(nvpmodel -q 2>/dev/null | head -1 | sed 's/NV Power Mode: //')
  max=$(( $(cat $GPU/max_freq) / 1000000 ))
  fcmds=$(foreign_now)
  foreign=$(echo "$fcmds" | wc -w)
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

LF="--ckpt weights/openasl_pose_only_slt_pruned_traindev.pth --mt5 weights/mt5-base-openasl-pruned-26025"
arm_args() {
  case $1 in
    baseline)      echo "--engine $ENG --ckpt weights/openasl_pose_only_slt.pth --mt5 weights/mt5-base" ;;
    lf_s1)         echo "--engine $ENG $LF" ;;
    lf_f24)        echo "--engine $ENG $LF --keep-fps 24" ;;
    lf_f24_cap)    echo "--engine $ENG $LF --keep-fps 24 --cap-before-pose" ;;
    ft42_f24)      echo "--engine $ENG --ckpt weights/block6/fps24_s42_adapted_full.pth --mt5 weights/mt5-base-openasl-pruned-26025 --keep-fps 24" ;;
    lf_f16)        echo "--engine $ENG $LF --keep-fps 16" ;;
    lf_f12)        echo "--engine $ENG $LF --keep-fps 12" ;;
    lf_f8)         echo "--engine $ENG $LF --keep-fps 8" ;;
    lf_f24_b2)     echo "--engine $ENG $LF --keep-fps 24 --num-beams 2" ;;
    lf_f24_b1)     echo "--engine $ENG $LF --keep-fps 24 --num-beams 1" ;;
    lf_f24_len512) echo "--engine $ENG $LF --keep-fps 24 --max-length 512" ;;
    fp32pose_f24)  echo "--engine $ENG32 $LF --keep-fps 24" ;;
    lf_f24_paced)  echo "--engine $ENG $LF --keep-fps 24 --paced-capture" ;;
    lf_f30)        echo "--engine $ENG $LF --keep-fps 30" ;;
    lf_f24_pf)     echo "--engine $ENG $LF --keep-fps 24 --prefetch 2" ;;
    final)         echo "--engine $ENG --ckpt weights/block6/fps24_s42_adapted_full.pth --mt5 weights/mt5-base-openasl-pruned-26025 --keep-fps 24 --cap-before-pose --prefetch 2" ;;
    final_paced)   echo "--engine $ENG --ckpt weights/block6/fps24_s42_adapted_full.pth --mt5 weights/mt5-base-openasl-pruned-26025 --keep-fps 24 --cap-before-pose --prefetch 2 --paced-capture" ;;
    *) return 1 ;;
  esac
}

if [ "${BUILD32:-0}" = 1 ]; then
  # FP32 pose engine for the precision ablation: the FP16 engine's build flags minus --fp16, plus
  # --noTF32 (TensorRT enables TF32 by default, which would make "FP32" a 10-bit-mantissa engine).
  # Built on a clean board so tactic timing is not distorted by another tenant.
  [ -s "$ENG32" ] && { echo "[fr] $ENG32 exists"; exit 0; }
  for i in $(seq 1 60); do board_state before_build32 > /dev/null && break; sleep 30; done
  ./jetson/run.sh exec-batch trtexec --onnx=models/rtmw/rtmw-l-m_256x192.onnx --noTF32 \
      --memPoolSize=workspace:2048M --minShapes=input:1x3x256x192 --optShapes=input:1x3x256x192 \
      --maxShapes=input:1x3x256x192 --profilingVerbosity=detailed --saveEngine="$ENG32" --skipInference \
      > results/fr/build_fp32.log 2>&1
  echo "[fr] fp32 build exit=$? $(ls -la "$ENG32" 2>/dev/null)"
  exit 0
fi

ALL="baseline lf_s1 lf_f24 lf_f24_paced lf_f24_cap ft42_f24 lf_f16 lf_f12 lf_f8 lf_f24_b2 lf_f24_b1 lf_f24_len512 fp32pose_f24"
LIST_ARMS=${ARMS:-$ALL}
[ "${ORDER:-forward}" = reverse ] && LIST_ARMS=$(echo $LIST_ARMS | tr ' ' '\n' | tac | tr '\n' ' ')
for arm in $LIST_ARMS; do
  sj="$OUT/e2e_$arm.json"
  arm_args "$arm" > /dev/null || { echo "[fr] unknown arm $arm"; continue; }
  case $arm in fp32pose*) [ -s "$ENG32" ] || { echo "[fr] $arm: no $ENG32 (BUILD32=1 first), skipping"; continue; } ;; esac
  if [ -s "$sj" ]; then echo "[fr] $arm already done, skipping"; continue; fi
  ok=0
  T=${GATE_TRIES:-20}   # 30 s apart; overnight runs set this high so a busy hour does not skip arms
  for i in $(seq 1 $T); do
    if board_state "before_$arm" > /dev/null; then ok=1; break; fi
    [ $((i % 20)) -eq 1 ] && echo "[fr] $arm: board not clean (try $i/$T), waiting $(date +%T)"; sleep 30
  done
  [ $ok -ne 1 ] && { echo "[fr] $arm SKIPPED: board never clean for $((T / 2)) min, no number recorded"; continue; }
  python3 jetson/drop_file_cache.py --target-free-mb=4000 2>&1 | tail -1
  echo "[fr] === session $SESSION $arm $(date +%T)"
  fd="$OUT/foreign_during_$arm.txt"; : > "$fd"
  # a line only when there is load: another user's process over 1 % CPU, or the other containers
  # together over 1 % of one core in the last 10 s
  ( pc=$(other_cpu_usec); pt=$(date +%s%N)
    while true; do
      sleep 10
      e=$(foreign_now)
      c=$(other_cpu_usec); t=$(date +%s%N)
      oc=$(( (c - pc) * 100000 / ((t - pt) / 1000) )); pc=$c; pt=$t
      [ $oc -ge 1000 ] && e="$e other_containers_cpu=$(awk -v x=$oc 'BEGIN{printf "%.1f", x/1000}')%"
      [ -n "$e" ] && echo "$(date +%T) $e"
    done ) >> "$fd" 2>&1 &
  mon=$!
  ./jetson/run.sh exec-batch python3 -m unisign.e2e_translate \
      --clip-list "$LIST" --clips-dir data/clips \
      --num-beams 4 --max-new-tokens 64 --repeat 3 --warmup 200 $(arm_args $arm) \
      --power-interval-ms 50 --course-power-log /course-power.log \
      --out "$sj" --power-json "$OUT/power_$arm.json" \
      > "$OUT/e2e_$arm.log" 2>&1
  rc=$?
  kill $mon 2>/dev/null; wait $mon 2>/dev/null
  echo "[fr] $arm exit=$rc $(date +%T) (samples with foreign load: $(wc -l < "$fd"))"
  board_state "after_$arm" > /dev/null || echo "[fr] $arm: board was NOT clean at the end -- check $STATE"
  [ $rc -ne 0 ] && tail -8 "$OUT/e2e_$arm.log"
  sleep 5
done
