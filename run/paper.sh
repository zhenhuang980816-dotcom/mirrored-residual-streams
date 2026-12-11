#!/usr/bin/env bash
# Token Communication Scheme Based on Mirrored Residual Streams for Wireless Distributed Mixture-of-Experts Inference
# Author: Huang Zhen
# Last modified: 2026-12-11
# Numbers, tables and figures of the paper from the stored results in paper_results/ (CPU, a few minutes).
#   run/paper.sh              numbers and tables from paper_results/derived/, figures to figures/
#   run/paper.sh --recompute  rebuilds paper_results/derived/ from the stored raw records first
source "$(dirname "$0")/env.sh"
export TOKDELTA_RESULTS=${TOKDELTA_RESULTS:-paper_results}
if [ "${1:-}" = "--recompute" ]; then
  $PY -m tokdelta.analysis.recompute --out "$TOKDELTA_RESULTS/derived"
  $PY -m paper_tools.figure_data --out "$TOKDELTA_RESULTS/derived/figure_data.json"
fi
$PY -m paper_tools.paper_numbers --out paper_numbers.json
$PY -m paper_tools.tables
$PY -m paper_tools.figures --out "${FIGDIR:-figures}" --from "$TOKDELTA_RESULTS/derived/figure_data.json"
