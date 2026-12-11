# Token Communication Scheme Based on Mirrored Residual Streams for Wireless Distributed Mixture-of-Experts Inference

**Author:** Huang Zhen | **Last modified:** 2026-12-11

## Overview

This repository contains the code of TokDelta, a token communication scheme for wireless distributed mixture-of-experts
(MoE) inference under the attention-expert split: a mobile device runs the attention layers and keeps the KV cache, an
edge server runs the routers and the experts, and every token crosses the wireless link twice per layer. TokDelta has
three parts:

1. **Mirrored residual stream** (Section III): the device and the edge server keep bit-identical copies of the residual
   stream of every token, so the uplink carries the attention increment instead of the residual stream, and both links
   send the quantized innovation plus a weighted error feedback (`tokdelta/split.py`).
2. **Innovation prediction and quantizer** (Section IV): linear predictors evaluated in integer arithmetic, so both ends
   form identical predictions on different hardware (`tokdelta/predictor.py`, `tokdelta/detops.py`), and group
   quantization with a Walsh-Hadamard rotation (`tokdelta/quant.py`).
3. **Airtime-aware bit allocation** (Section V): the hop-wise KL model and a greedy allocation on the convex hulls of
   the hop table (`tokdelta/specs.py`, `tokdelta/analysis/offline_checks.py`).

The repository also holds the stored results of all experiments of the paper (`paper_results/`), from which every
number, table and figure of the paper is recomputed on a CPU in a few minutes.

## Contents

| Path | Content |
|---|---|
| `tokdelta/common.py` | paths, constants and bit accounting |
| `tokdelta/olmoe.py`, `tokdelta/models.py` | loading of OLMoE-1B-7B and Granite-3.1-3B-A800M and their MoE forward |
| `tokdelta/split.py` | decoder-layer forward of the memoryless and the mirrored split with per-hop quantizers, prediction, feedback and erasures |
| `tokdelta/quant.py`, `tokdelta/detops.py` | group quantizer, Walsh-Hadamard rotation, deterministic normalization and inverse rotation |
| `tokdelta/predictor.py` | integer evaluation of the linear predictors |
| `tokdelta/prepare.py`, `tokdelta/prompts.py`, `tokdelta/benchmarks.py` | test questions, calibration texts, prompt formats and scoring of MMLU, ARC-Challenge and HellaSwag |
| `tokdelta/probe.py` | calibration probes: hop table, joint configurations, feedback, predictor fit, energies and peak factors, integer against floating-point predictors |
| `tokdelta/specs.py`, `tokdelta/specs_erasure.py` | hop configurations of the test evaluation (uniform bit widths, allocations, feedback weights, erasures, fp16 outliers) |
| `tokdelta/evaluate.py` | test evaluation of hop configurations |
| `tokdelta/baseline_calib.py`, `tokdelta/baseline_eval.py`, `tokdelta/codec.py` | baselines per-channel int and PCA + PQ |
| `tokdelta/twoproc.py` | the two ends in two processes on a CPU and a GPU |
| `tokdelta/timing.py`, `tokdelta/params.py` | V100 timings and model facts |
| `tokdelta/analysis/` | analysis of the stored results: metrics and derived quantities (`numbers.py`), checks of the analysis on the hop table (`offline_checks.py`), latency and capacity model (`system.py`), hop tables and hulls (`alloc.py`), greedy timing, entry point `recompute.py` |
| `paper_tools/` | numbers of the paper with their locations (`paper_numbers.py`), tables (`tables.py`), plotted values (`figure_data.py`) and drawing (`figures.py`) of Figs. 3 to 8 |
| `run/` | scripts of the full rerun (`00` to `11`) and `paper.sh` |
| `tests/run_tests.py` | CPU unit tests |
| `paper_results/` | stored results of the paper (see `paper_results/README.md`) |

## Environment

- Python 3.11 with the packages of `requirements.txt`. Install the PyTorch 2.9.1 wheel of your CUDA version first.
- One NVIDIA V100 GPU with 32 GB for each script of the full rerun; the analysis, the tests and `run/paper.sh` run on
  a CPU.
- Figures use Times New Roman; set `TOKDELTA_FONT` to the path of its `.ttf` file if matplotlib does not find it.

## Weights and data

No weights or datasets are included. All of them are public; the runs used the following revisions.

| Item | Source | Revision |
|---|---|---|
| OLMoE-1B-7B-0924-Instruct | https://huggingface.co/allenai/OLMoE-1B-7B-0924-Instruct | `7f1c97f440f06ce36705e4f2b843edb5925f4498` |
| Granite-3.1-3B-A800M-Instruct | https://huggingface.co/ibm-granite/granite-3.1-3b-a800m-instruct | `a02780686e08a03fe0d2679a293b5c74a90efa89` |
| MMLU (`all/{test,dev,validation}`) | https://huggingface.co/datasets/cais/mmlu | `c30699e8356da336a370243923dbaf21066bb9fe` |
| ARC-Challenge (`ARC-Challenge/{test,train}`) | https://huggingface.co/datasets/allenai/ai2_arc | `210d026faf9955653af8916fad021475a3f00453` |
| HellaSwag (`data/{validation,train}`) | https://huggingface.co/datasets/Rowan/hellaswag | `218ec52e09a7e7462a5400043bb9a69a41d06b76` |
| GSM8K (`main/{test,train}`) | https://huggingface.co/datasets/openai/gsm8k | `740312add88f781978c0658806c59bc2815b9866` |

Layout expected by the scripts (paths set in `run/env.sh`):

```
$TOKDELTA_WEIGHTS/OLMoE-1B-7B-0924-Instruct/        model files of the revision above
$TOKDELTA_WEIGHTS/granite-3.1-3b-a800m-instruct/
$TOKDELTA_RAW/mmlu/{test,dev,validation}.parquet
$TOKDELTA_RAW/arc/{test,train}.parquet
$TOKDELTA_RAW/hellaswag/{validation,train}.parquet
$TOKDELTA_RAW/gsm8k/{test,train}.parquet
```

## Reproducing the tables and figures

```
bash run/00_tests.sh                 # unit tests (CPU)
bash run/paper.sh                    # every number, Tables I, II, IV and V, Figs. 3 to 8 from paper_results/
bash run/paper.sh --recompute        # first rebuilds paper_results/derived/ from the raw records
```

`paper_numbers.py` prints one line per number of the paper with its location, the printed value, the recomputed value
and the rule (rounding, an approximation stated with "about", equality, or a bound). The figures go to `figures/`
(PDF and EPS per panel, shared legend strips, `figdata.json` with the plotted values); `--data` writes only the
plotted values.

| Paper item | Stored results | Analysis | Rerun |
|---|---|---|---|
| Fig. 3, Table I, Table II | `olmoe/eval`, `granite/eval`, `baselines/eval`, `outlier/` | `numbers.evaluate`, `recompute.outlier`, `recompute.thresholds` | run/05 to run/08 |
| Fig. 4, Table III | `olmoe/probe/pstats.json`, `xhw.json`, `ef.json`, `joint.json`, `twoproc/` | `numbers.calib_numbers`, `numbers.noise_model_numbers`, `offline_checks`, `recompute.twoproc` | run/02, run/09 |
| Fig. 5, Table IV | `olmoe/probe`, `granite/probe` | `numbers.calib_numbers`, `offline_checks` | run/02, run/03 |
| Fig. 6, Table V | `olmoe/probe`, `specs/`, `olmoe/eval` | `offline_checks` (rho sweep, Proposition 2, greedy against dynamic programming), `numbers.rho_test` | run/02, run/04, run/05 |
| Fig. 7 | `erasure/` | `recompute.erasure` | run/08 |
| Fig. 8 and the latency numbers | `olmoe/eval`, `specs/`, `timing/` | `numbers.system_numbers`, `numbers.derived_numbers`, `system.py` | run/05, run/10 |
| Model facts (Section II) | `models/` | | run/10 |

## Full rerun

The scripts write all outputs to `$OUT` (default `runs/`) in the layout of `paper_results/`, then `run/11_analysis.sh`
computes the numbers, tables and figures of the rerun from `$OUT`.

```
bash run/01_prepare.sh               # test questions and calibration texts (CPU)
bash run/02_probes_olmoe.sh          # hop table, joint and feedback configurations, predictors of OLMoE
bash run/03_probes_granite.sh        # the same for Granite
bash run/04_specs.sh                 # allocations and the other hop configurations (CPU)
bash run/05_eval_olmoe.sh            # test evaluation of OLMoE (SHARE=i:n splits it over several GPUs)
bash run/06_eval_granite.sh          # test evaluation of Granite
bash run/07_baselines.sh             # per-channel int and PCA + PQ
bash run/08_erasure_outliers.sh      # erasure links and fp16 outliers
bash run/09_two_processes.sh         # two processes on a CPU and a GPU
bash run/10_timing.sh                # V100 timings, greedy timing, model facts
bash run/11_analysis.sh              # numbers, tables and figures of the rerun (CPU)
```

The test evaluation is deterministic for a given GPU type and software stack; timings depend on the hardware.

## License

MIT, see `LICENSE`.
