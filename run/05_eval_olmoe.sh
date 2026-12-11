#!/usr/bin/env bash
# Token Communication Scheme Based on Mirrored Residual Streams for Wireless Distributed Mixture-of-Experts Inference
# Author: Huang Zhen
# Last modified: 2026-12-11
# Test evaluation of every configuration of OLMoE on MMLU, ARC-Challenge and HellaSwag (Fig. 3, Tables I, II and V).
# One V100; finished configurations are skipped, so the script resumes. SHARE=i:n runs every n-th configuration.
source "$(dirname "$0")/env.sh"
SHARE=${SHARE:-}
for F in "$OUT"/specs/olmoe_*.json; do
  case "$F" in *_info.json) continue ;; esac
  $PY -m tokdelta.evaluate --model olmoe --spec "$F" --names "ALL${SHARE:+:$SHARE}" --out "$OUT/olmoe/eval" \
      --pred "$OUT/olmoe/pred/pred.pt"
done
