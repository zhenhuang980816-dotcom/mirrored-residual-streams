# Stored results of the paper

**Author:** Huang Zhen | **Last modified:** 2026-12-11

Raw records of the runs that the paper uses, copied from the experiment outputs without change, and the files that
`tokdelta.analysis.recompute` and `paper_tools.figure_data` derive from them (`derived/`). Every number, table and
figure of the paper is computed from this folder by `run/paper.sh` (and `run/paper.sh --recompute` rebuilds `derived/`).
Configurations that the paper does not use were left out; the other files are complete.

| Path | Content | Produced by |
|---|---|---|
| `data/selection.json` | ids of the 1,000 MMLU, 500 ARC-Challenge and 500 HellaSwag test questions and of the calibration texts | `tokdelta.prepare` (run/01) |
| `olmoe/probe/`, `granite/probe/` | calibration probes: hop table without (`single_*`) and with prediction (`psingle_*`), joint configurations (`joint`, `pjoint`), feedback configurations (`ef`, `pefjoint`), predictor fit summary (`predfit`), energies and peak factors (`pstats`), integer against floating-point predictors on the GPU and the CPU (`xhw`, OLMoE) | `tokdelta.probe` (run/02, run/03) |
| `specs/` | hop configurations of the test evaluation, with `_info.json` files of the allocations (summed hop divergence, bits, airtime); `erasure_<model>.json` and `outlier_<model>.json` hold the configurations of the erasure and outlier runs used by the paper | `tokdelta.specs`, `tokdelta.specs_erasure` (run/04) |
| `olmoe/eval/<config>/`, `granite/eval/<config>/` | per configuration and benchmark the raw records (`<bench>.jsonl`: log-probabilities of the answer options per question) and the metadata (`<bench>_meta.json`: configuration, bits, hop distortions); `ref` is the uncompressed model; 89 configurations of OLMoE and 60 of Granite | `tokdelta.evaluate` (run/05, run/06) |
| `baselines/eval/M-<codec>-Dq/` | per-channel int (`u2` to `u8`) and PCA + PQ (`pq64` to `pq1024`) on OLMoE, same record format | `tokdelta.baseline_eval` (run/07) |
| `erasure/<model>/<config>@<setting>/` | TokDelta, memoryless, all components, and group int under six erasure settings (`i1e-3` to `i1e-1` independent, `b1e-2`, `b1e-1` burst) | `tokdelta.evaluate` with `specs/erasure_<model>.json` (run/08) |
| `outlier/<model>/<config>+O8H`, `+O8G` | memoryless, all components with fp16 outliers (with or without the rotation) | `tokdelta.evaluate` with `specs/outlier_<model>.json` (run/08) |
| `twoproc/olmoe_p0.json`, `olmoe_p0.1.json` | the two ends in two processes (CPU and V100), without erasures and with 10% of the messages erased | `tokdelta.twoproc` (run/09) |
| `timing/coding.json` | V100 times of the quantizers and the integer predictors (n = 1 and 512 tokens) | `tokdelta.timing coding` (run/10) |
| `timing/layers.json` | V100 times of the attention, the router and one expert of an OLMoE layer (decoding step and 512-token prompt) | `tokdelta.timing layers` (run/10) |
| `timing/greedy.json` | CPU time of the greedy allocation with a heap on the 32 hops of OLMoE | `tokdelta.analysis.greedy_timing` (run/10) |
| `models/olmoe.json`, `granite.json` | configuration values and parameter counts (read from `config.json` and the safetensors headers) | `tokdelta.params` (run/10) |
| `derived/numbers.json` | all derived quantities with their sources | `tokdelta.analysis.recompute` |
| `derived/conds_<model>.json` | bits per token and layer, accuracy change, answer divergence and scheme of every evaluated configuration | `tokdelta.analysis.recompute` |
| `derived/offline_checks.json` | checks of the analysis on the hop table (decay rates, Proposition 2, greedy against dynamic programming, rho sweep) | `tokdelta.analysis.offline_checks` |
| `derived/figure_data.json` | plotted values of Figs. 3 to 8 | `paper_tools.figure_data` |

Notes

- The predictor weights (`pred.pt`, about 0.5 GB per model) and the baseline codecs are not stored; run/02, run/03 and
  run/07 refit them from the calibration texts.
- Configuration names: `mem-` memoryless split, `mir-` mirrored split; `G<bu>-<bd>` group int and `H<bu>-<bd>` with the
  rotation at uniform bit widths (bd = 16: fp16 downlink, i.e., uplink only); `<split>-<modes>-a<k>k` allocations at
  k thousand bits per token and layer (modes G, GH, H, or P with prediction), `-r4`, `-r16` for an uplink four or
  sixteen times slower, `-ef` with the feedback weights. The scheme names of the paper are given by
  `tokdelta.analysis.numbers.family`, e.g., `mir-P-a16k-ef` is TokDelta, `mir-P-a16k` TokDelta without feedback,
  `mem-P-a16k-ef` memoryless, all components.
