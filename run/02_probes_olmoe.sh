#!/usr/bin/env bash
# Token Communication Scheme Based on Mirrored Residual Streams for Wireless Distributed Mixture-of-Experts Inference
# Author: Huang Zhen
# Last modified: 2026-12-11
# Calibration probes of OLMoE on one V100 (Section V, Figs. 4 and 5, Tables III and IV): hop table without and with
# prediction, joint configurations, feedback configurations, predictor fit, energies and peak factors, integer against
# floating-point predictors. The predictor fit writes $OUT/olmoe/pred/pred.pt, which the predicted probes need.
source "$(dirname "$0")/env.sh"
P=$OUT/olmoe/probe
$PY -m tokdelta.probe --model olmoe --out "$P" --work single:0:2/single:1:2/predfit
$PY -m tokdelta.probe --model olmoe --out "$P" --work psingle:0:1/joint/pjoint/ef/pefjoint/pstats/xhw
