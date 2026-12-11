#!/usr/bin/env bash
# Token Communication Scheme Based on Mirrored Residual Streams for Wireless Distributed Mixture-of-Experts Inference
# Author: Huang Zhen
# Last modified: 2026-12-11
# CPU unit tests of the quantizer, the rotation, the integer predictor, Proposition 1 and the greedy allocation.
source "$(dirname "$0")/env.sh"
$PY tests/run_tests.py
