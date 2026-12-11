#!/usr/bin/env bash
# Token Communication Scheme Based on Mirrored Residual Streams for Wireless Distributed Mixture-of-Experts Inference
# Author: Huang Zhen
# Last modified: 2026-12-11
# Test evaluation of every configuration of Granite (Tables I and II). One V100; resumes like 05_eval_olmoe.sh.
source "$(dirname "$0")/env.sh"
SHARE=${SHARE:-}
for F in "$OUT"/specs/granite_*.json; do
  case "$F" in *_info.json) continue ;; esac
  $PY -m tokdelta.evaluate --model granite --spec "$F" --names "ALL${SHARE:+:$SHARE}" --out "$OUT/granite/eval" \
      --pred "$OUT/granite/pred/pred.pt"
done
