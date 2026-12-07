#!/bin/bash
# Final-report accuracy arms: 931 OpenASL test clips, board FP16 RTMW poses, beam 4 / cap 64 /
# batch 1 / max_length 256 unless the arm says otherwise -- the Milestone 2 protocol (m2_board.sh ACC).
# Accuracy does not depend on GPU clocks, so this may run on any course board; the first arm
# re-scores Milestone 2's shipped row and must reproduce results/m2/acc/eval_n931_shipped.json's
# predictions exactly before any other arm is believed.
#
#   SLT_CONTAINER=slt-atisri ./jetson/fr_acc.sh            # every arm not yet written
#   SLT_CONTAINER=slt-atisri ARMS="lf_s1 lf_f24" ./jetson/fr_acc.sh
set -u
cd "$(dirname "$0")/.."
OUT=results/fr/acc
mkdir -p "$OUT"
P=results/pkl_split_rtmw_fp16
COMMON="--poses $P --labels data/openasl_labels/labels.test --device cuda --dtype fp32 --batch-size 1 \
  --max-new-tokens 64 --expect-n 931 --manifest results/pkl_split_rtmw_fp16.manifest"
LEAKY="--ckpt weights/openasl_pose_only_slt_pruned.pth --mt5 weights/mt5-base-openasl-pruned"
LF="--ckpt weights/openasl_pose_only_slt_pruned_traindev.pth --mt5 weights/mt5-base-openasl-pruned-26025"
FT="--mt5 weights/mt5-base-openasl-pruned-26025 --ckpt weights/block6/fps24"

arm_args() {
  case $1 in
    control_shipped) echo "$LEAKY --fps 24 --num-beams 4 --max-length 256" ;;    # = M2 shipped row
    lf_s1)           echo "$LF --num-beams 4 --max-length 256" ;;                # leak-free S1
    lf_f24)          echo "$LF --fps 24 --num-beams 4 --max-length 256" ;;       # leak-free shipped
    lf_f30)          echo "$LF --fps 30 --num-beams 4 --max-length 256" ;;
    lf_f16)          echo "$LF --fps 16 --num-beams 4 --max-length 256" ;;
    lf_f12)          echo "$LF --fps 12 --num-beams 4 --max-length 256" ;;
    lf_f8)           echo "$LF --fps 8 --num-beams 4 --max-length 256" ;;
    lf_f24_b2)       echo "$LF --fps 24 --num-beams 2 --max-length 256" ;;
    lf_f24_b1)       echo "$LF --fps 24 --num-beams 1 --max-length 256" ;;
    lf_f24_len512)   echo "$LF --fps 24 --num-beams 4 --max-length 512" ;;
    lf_f24_notf32)   echo "$LF --fps 24 --num-beams 4 --max-length 256 --tf32 off" ;;
    ft42_f24)        echo "${FT}_s42_adapted_full.pth --fps 24 --num-beams 4 --max-length 256" ;;
    ft43_f24)        echo "${FT}_s43_adapted_full.pth --fps 24 --num-beams 4 --max-length 256" ;;
    ft44_f24)        echo "${FT}_s44_adapted_full.pth --fps 24 --num-beams 4 --max-length 256" ;;
    *) return 1 ;;
  esac
}

ALL="control_shipped lf_s1 lf_f24 ft42_f24 lf_f30 lf_f16 lf_f12 lf_f8 lf_f24_b2 lf_f24_b1 lf_f24_len512 lf_f24_notf32 ft43_f24 ft44_f24"
for arm in ${ARMS:-$ALL}; do
  o="$OUT/eval_n931_$arm.json"
  [ -s "$o" ] && { echo "[fr] $arm exists, skipping"; continue; }
  a=$(arm_args "$arm") || { echo "[fr] unknown arm $arm"; continue; }
  env_tf32=""
  case $arm in *notf32) env_tf32="-e TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=0" ;; esac
  echo "[fr] === $arm $(date +%T)"
  docker exec $env_tf32 -w /workspace "${SLT_CONTAINER:-slt-work}" \
      python3 -m unisign.eval_openasl $a $COMMON --out "$o" > "$OUT/eval_n931_$arm.log" 2>&1
  rc=$?
  echo "[fr] $arm exit=$rc $(date +%T) $(grep -o '"bleu": [0-9.]*' "$o" 2>/dev/null)"
  [ $rc -ne 0 ] && tail -5 "$OUT/eval_n931_$arm.log"
done
