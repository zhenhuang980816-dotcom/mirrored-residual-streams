#!/usr/bin/env bash
# Token Communication Scheme Based on Mirrored Residual Streams for Wireless Distributed Mixture-of-Experts Inference
# Author: Huang Zhen
# Last modified: 2026-12-11
# Settings shared by the run scripts; override any of them in the environment before calling a script.
#   PY                 Python interpreter of the environment of requirements.txt
#   TOKDELTA_WEIGHTS   folder with OLMoE-1B-7B-0924-Instruct and granite-3.1-3b-a800m-instruct (README)
#   TOKDELTA_RAW       parquet files of MMLU, ARC-Challenge, HellaSwag and GSM8K (README)
#   TOKDELTA_DATA      prepared benchmark items and calibration texts (written by 01_prepare.sh)
#   OUT                outputs of a rerun, in the layout of paper_results/
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PY=${PY:-python}
export TOKDELTA_WEIGHTS=${TOKDELTA_WEIGHTS:-weights}
export TOKDELTA_RAW=${TOKDELTA_RAW:-raw}
export TOKDELTA_DATA=${TOKDELTA_DATA:-data}
export OUT=${OUT:-runs}
export TOKDELTA_RUNS=$OUT
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
mkdir -p "$OUT"
