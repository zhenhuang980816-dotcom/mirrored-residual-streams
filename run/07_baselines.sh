#!/usr/bin/env bash
# Token Communication Scheme Based on Mirrored Residual Streams for Wireless Distributed Mixture-of-Experts Inference
# Author: Huang Zhen
# Last modified: 2026-12-11
# Per-channel int and PCA + PQ on OLMoE (Fig. 3, Section VI-B): static codecs fitted on the calibration texts, then the
# test evaluation with both links coded. One V100.
source "$(dirname "$0")/env.sh"
$PY -m tokdelta.baseline_calib --out "$OUT/baselines/codecs"
$PY -m tokdelta.baseline_eval --codecs "$OUT/baselines/codecs" --out "$OUT/baselines/eval" \
    --conds M-u2-Dq:M-u3-Dq:M-u4-Dq:M-u6-Dq:M-u8-Dq:M-pq64-Dq:M-pq128-Dq:M-pq256-Dq:M-pq512-Dq:M-pq1024-Dq
