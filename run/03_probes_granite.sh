#!/usr/bin/env bash
# Token Communication Scheme Based on Mirrored Residual Streams for Wireless Distributed Mixture-of-Experts Inference
# Author: Huang Zhen
# Last modified: 2026-12-11
# Calibration probes of Granite on one V100 (rotated modes, with and without prediction; Table IV).
source "$(dirname "$0")/env.sh"
P=$OUT/granite/probe
$PY -m tokdelta.probe --model granite --out "$P" --work single:0:2:H/single:1:2:H/predfit
$PY -m tokdelta.probe --model granite --out "$P" --work psingle:0:2:H/psingle:1:2:H/joint:H/pjoint:H/pefjoint/pstats
