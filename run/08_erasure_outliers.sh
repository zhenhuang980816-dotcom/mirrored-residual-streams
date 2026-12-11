#!/usr/bin/env bash
# Token Communication Scheme Based on Mirrored Residual Streams for Wireless Distributed Mixture-of-Experts Inference
# Author: Huang Zhen
# Last modified: 2026-12-11
# Erasure links (Fig. 7) and the memoryless split with fp16 outliers (Table I) on both models. One V100.
source "$(dirname "$0")/env.sh"
for M in olmoe granite; do
  $PY -m tokdelta.evaluate --model $M --spec "$OUT/specs/erasure_$M.json" --names ALL --out "$OUT/erasure/$M" \
      --pred "$OUT/$M/pred/pred.pt"
  $PY -m tokdelta.evaluate --model $M --spec "$OUT/specs/outlier_$M.json" --names ALL --out "$OUT/outlier/$M" \
      --pred "$OUT/$M/pred/pred.pt"
done
