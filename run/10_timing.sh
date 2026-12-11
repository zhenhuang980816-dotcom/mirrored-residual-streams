#!/usr/bin/env bash
# Token Communication Scheme Based on Mirrored Residual Streams for Wireless Distributed Mixture-of-Experts Inference
# Author: Huang Zhen
# Last modified: 2026-12-11
# V100 timings of the coding and of one OLMoE layer (latency model, Fig. 8), CPU time of the greedy allocation
# (Section V-B), and the model facts read from the configuration and safetensors headers (Section II).
source "$(dirname "$0")/env.sh"
mkdir -p "$OUT/timing"
$PY -m tokdelta.timing coding --model olmoe --pred "$OUT/olmoe/pred/pred.pt" --out "$OUT/timing/coding.json"
$PY -m tokdelta.timing layers --out "$OUT/timing/layers.json"
TOKDELTA_RESULTS=$OUT $PY -m tokdelta.analysis.greedy_timing --out "$OUT/timing/greedy.json"
$PY -m tokdelta.params --out "$OUT/models"
