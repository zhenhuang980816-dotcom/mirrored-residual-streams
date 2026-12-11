#!/usr/bin/env bash
# Token Communication Scheme Based on Mirrored Residual Streams for Wireless Distributed Mixture-of-Experts Inference
# Author: Huang Zhen
# Last modified: 2026-12-11
# Hop configurations of the test evaluation from the hop tables (allocations, feedback weights), of the erasure runs
# and of the memoryless split with fp16 outliers (CPU).
source "$(dirname "$0")/env.sh"
$PY -m tokdelta.specs olmoe --probe "$OUT/olmoe/probe" --out "$OUT/specs"
$PY -m tokdelta.specs granite --probe "$OUT/granite/probe" --out "$OUT/specs"
$PY -m tokdelta.specs_erasure --specs "$OUT/specs" --out "$OUT/specs"
