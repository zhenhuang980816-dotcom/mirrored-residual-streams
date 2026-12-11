#!/usr/bin/env bash
# Token Communication Scheme Based on Mirrored Residual Streams for Wireless Distributed Mixture-of-Experts Inference
# Author: Huang Zhen
# Last modified: 2026-12-11
# The two ends of TokDelta in two processes, the device on the CPU and the edge server on a V100, without erasures and
# with 10% of the messages erased (Table III).
source "$(dirname "$0")/env.sh"
mkdir -p "$OUT/twoproc"
for P in 0 0.1; do
  $PY -m tokdelta.twoproc --model olmoe --pred "$OUT/olmoe/pred/pred.pt" --spec "$OUT/specs/olmoe_pefalloc.json" \
      --name mir-P-a16k-ef --p $P --out "$OUT/twoproc/olmoe_p$P.json"
done
