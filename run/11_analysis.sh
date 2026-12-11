#!/usr/bin/env bash
# Token Communication Scheme Based on Mirrored Residual Streams for Wireless Distributed Mixture-of-Experts Inference
# Author: Huang Zhen
# Last modified: 2026-12-11
# Numbers, tables and figures of a rerun from $OUT (CPU).
source "$(dirname "$0")/env.sh"
export TOKDELTA_RESULTS=$OUT
$PY -m tokdelta.analysis.recompute --out "$OUT/derived"
$PY -m paper_tools.figure_data --out "$OUT/derived/figure_data.json"
$PY -m paper_tools.paper_numbers --out "$OUT/derived/paper_numbers.json"
$PY -m paper_tools.tables
$PY -m paper_tools.figures --out "$OUT/figures"
