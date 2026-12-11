#!/usr/bin/env bash
# Token Communication Scheme Based on Mirrored Residual Streams for Wireless Distributed Mixture-of-Experts Inference
# Author: Huang Zhen
# Last modified: 2026-12-11
# Test questions and calibration texts from the public benchmark files (no model needed).
source "$(dirname "$0")/env.sh"
$PY -m tokdelta.prepare --raw "$TOKDELTA_RAW" --out "$TOKDELTA_DATA"
mkdir -p "$OUT/data"
cp "$TOKDELTA_DATA/selection.json" "$OUT/data/selection.json"
