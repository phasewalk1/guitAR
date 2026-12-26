#!/usr/bin/env bash
# FretSight 1-Command GPU Scaling Recipe (Colab / Modal / Local NVIDIA GPU)
#
# Trains the 8-keypoint FretboardPoseNet on 10,000 procedural Epiphone LP Jr synthetic renders
# for 80 epochs with AdamW + cosine decay, exports FP32 ONNX (`models/fretboard_pose.onnx`),
# and optionally runs 80/20 mixed-batch real-clip fine-tuning if `REAL_LABELS` is set.
#
# Usage:
#   ./scripts/train_gpu.sh
#
#   # Optional overrides:
#   SAMPLES=10000 EPOCHS=80 BATCH_SIZE=64 FPN_DIM=64 ./scripts/train_gpu.sh
#   REAL_LABELS=fixtures/labeled_real/keyframes_labels.npz ./scripts/train_gpu.sh

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

PYTHON="${PYTHON:-python3}"
if [[ -x "$REPO_ROOT/.venv/bin/python" ]]; then
  PYTHON="$REPO_ROOT/.venv/bin/python"
fi

DEVICE="${DEVICE:-cuda}"
SAMPLES="${SAMPLES:-10000}"
VAL_SAMPLES="${VAL_SAMPLES:-1000}"
EPOCHS="${EPOCHS:-80}"
BATCH_SIZE="${BATCH_SIZE:-64}"
FPN_DIM="${FPN_DIM:-64}"
LR="${LR:-3e-3}"
WORKERS="${WORKERS:-8}"
OUT_ONNX="${OUT_ONNX:-models/fretboard_pose.onnx}"
CKPT_OUT="${CKPT_OUT:-scratch/pose_gpu_10k_best.pt}"
CACHE_NPZ="${CACHE_NPZ:-scratch/pose_cache_10k.npz}"
REAL_LABELS="${REAL_LABELS:-}"

echo "=================================================================="
echo " FretSight GPU Training Recipe"
echo "   Device     : $DEVICE"
echo "   Samples    : $SAMPLES train / $VAL_SAMPLES val"
echo "   Epochs     : $EPOCHS (batch=$BATCH_SIZE, fpn_dim=$FPN_DIM, lr=$LR)"
echo "   Output ONNX: $OUT_ONNX"
echo "   Checkpoint : $CKPT_OUT"
echo "=================================================================="

"$PYTHON" ml/train_pose.py \
  --device "$DEVICE" \
  --samples "$SAMPLES" \
  --val-samples "$VAL_SAMPLES" \
  --epochs "$EPOCHS" \
  --batch-size "$BATCH_SIZE" \
  --fpn-dim "$FPN_DIM" \
  --lr "$LR" \
  --workers "$WORKERS" \
  --cache-npz "$CACHE_NPZ" \
  --save-ckpt "$CKPT_OUT" \
  --out "$OUT_ONNX" \
  --metrics-out models/fretboard_pose_metrics.json

if [[ -n "$REAL_LABELS" && -e "$REAL_LABELS" ]]; then
  echo ""
  echo "[train_gpu] Running 80/20 mixed-batch fine-tuning on real labels: $REAL_LABELS"
  "$PYTHON" ml/finetune_real.py \
    --device "$DEVICE" \
    --real-labels "$REAL_LABELS" \
    --ckpt "$CKPT_OUT" \
    --cache-npz "$CACHE_NPZ" \
    --synth-samples 2000 \
    --synth-val-samples 200 \
    --epochs 20 \
    --batch-size 32 \
    --fpn-dim "$FPN_DIM" \
    --lr 4e-4 \
    --workers "$WORKERS" \
    --save-ckpt scratch/pose_gpu_finetuned.pt \
    --out "$OUT_ONNX" \
    --metrics-out models/finetune_real_metrics.json
fi

echo ""
echo "[train_gpu] Done! Exported model ready at: $OUT_ONNX"
