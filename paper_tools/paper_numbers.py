# Token Communication Scheme Based on Mirrored Residual Streams for Wireless Distributed Mixture-of-Experts Inference
# Author: Huang Zhen
# Last modified: 2026-12-11
"""Every number of the paper text and tables, recomputed from paper_results/.

    python -m paper_tools.paper_numbers [--out paper_results/derived/paper_numbers.json]

Each entry gives the location in the paper, a fragment of the sentence, the printed value, the rule and the
expression. Rules: 'round n' (the value rounds to the printed one at n decimals), 'about t' (the printed
approximation lies within t of the value; the value itself is reported as well), 'eq' (equal), 'true' (a stated
property holds), 'lt', 'le', 'gt', 'ge' (bounds). Needs paper_results/derived/ from tokdelta.analysis.recompute and
paper_tools.figure_data.
"""
import argparse
import json
import math

import numpy as np

from tokdelta.analysis import numbers as RI
from tokdelta.analysis import offline_checks as OC
from .paper_common import (ABOVE_AFTER, ALLOC_BITS, B01, BITS_IN, CFG, CH, COND, DECR, E1P, ELL, ERED, FAMILY, FIG,
                           FSER, FY, GROWS, GTIME, HOP4, INFOARGMIN, JSONL, K, KINDS, KLSPEAR, KLXY, LADDER,
                           OP, P2DIV, PEFARGMIN, PEFBASES, PEFOK, PSA, RAW, SAMPLE, SAVE1, SAVE4, SAVES1,
                           SELFAM, SELGI, SHARE_EQ, SIG, SIXHOPS, SMALLEST, ST, STANDOUT, SV, TXT, UPLINK_SNR,
                           URATIO_FIG, URATIO_R4, XHW, XING)

ITEMS = []


def C(id_, loc, where, printed, rule, fn):
    ITEMS.append(dict(id=id_, loc=loc, where=where, printed=printed, rule=rule, fn=fn))


MIR_LINE = ("mir-P-a16k", "mir-P-a16k-r4-ef")
PS = "offline.prop2a_shares/mir-P-a16k|mir-P-a16k-r4-ef"
TD_FR = lambda: FSER("fig_frontier_olmoe", "a", "TokDelta")  # noqa: E731
SYS = lambda k, cond, p="a": FY(FSER("fig_sys", p, k, cond), 10.0)  # noqa: E731
EQ, R4 = "equal rates", "uplink four times slower"
MIRRORED = ("mirror", "TokDelta")
STRONGEST = lambda m: K(f"outlier.{m}/B01_outlier") < min(  # noqa: E731
    v["value"] for k, v in RAW("derived/numbers.json").items()
    if k.startswith(f"{m}.B0.1.") and not k[len(m) + 6:].startswith(MIRRORED))

# ------------------------------------------------------------------------------------------------ abstract
A = "Abstract"
C("A1", A, "reaches an answer divergence of 0.1 with 17.2% and 20.1% fewer bits than the strongest baseline", 17.2,
  "round 1", lambda: K("outlier.olmoe/saving_pct"))
C("A2", A, "reaches an answer divergence of 0.1 with 17.2% and 20.1% fewer bits than the strongest baseline", 20.1,
  "round 1", lambda: K("outlier.granite/saving_pct"))
C("A3", A, "the strongest baseline for OLMoE and Granite", "memoryless, all components with fp16 outliers has the "
  "lowest B_0.1 of the schemes without mirrored copies", "true", lambda: STRONGEST("olmoe") and STRONGEST("granite"))
C("A4", A, "At 20 MHz and 10 dB, it shortens the prefill of a 512-token prompt", [20e6, 10.0, 512], "eq",
  lambda: [SIG(RI.system_numbers, "W"), SIG(RI.system_numbers, "snr_db"), SIG(RI.system_numbers, "n")])
C("A5", A, "by about 20% to 74% against the baselines", 20, "about 0.5", lambda: 100 * min(SAVES1()))
C("A6", A, "by about 20% to 74% against the baselines", 74, "about 0.5", lambda: 100 * max(SAVES1()))
C("A7", A, "lowers the answer divergence of a memoryless split by about 49% to 85%", 49, "about 0.5",
  lambda: K("erasure.both/min_pct"))
C("A8", A, "lowers the answer divergence of a memoryless split by about 49% to 85%", 85, "about 0.6",
  lambda: K("erasure.both/max_pct"))

# ------------------------------------------------------------------------------------------------ introduction
I = "Section I"
C("I1", I, "a prompt of 512 tokens needs 7.8 s of airtime alone at 20 MHz", 7.8, "round 1",
  lambda: K("sys.p1/airtime_s"))
C("I2", I, "about 130 times the computing time of its layers", 130, "about 5", lambda: K("sys.p1/ratio"))
C("I3", I, "whose 16 layers process the prompt in 59 ms", 59, "round 0", lambda: K("sys.p1/compute_ms"))
C("I4", I, "whose 16 layers process the prompt in 59 ms", 16, "eq", lambda: CFG("olmoe")["num_hidden_layers"])
C("I5", I, "A token makes 32 hops and carries 1.05 Mbit in fp16", 32, "eq",
  lambda: 2 * CFG("olmoe")["num_hidden_layers"])
C("I6", I, "A token makes 32 hops and carries 1.05 Mbit in fp16", 1.05, "round 2",
  lambda: 2 * 16 * 16 * CFG("olmoe")["hidden_size"] / 1e6)
C("I7", I, "per-channel 8-bit quantization of both links of OLMoE loses over 4% in the mean accuracy", 4, "gt",
  lambda: -COND("olmoe", "base:M-u8-Dq")["dbar"])
C("I8", I, "floating-point linear predictors give different outputs on a GPU and a CPU in 94.6% of the entries", 94.6,
  "round 1", lambda: 100 * XHW()["total"]["float_diff"] / XHW()["total"]["entries"])
C("I9", I, "spans a factor of 56 over its 32 hops", 56, "round 0", lambda: max(HOP4().values()) / min(HOP4().values()))
C("I10", I, "spans a factor of 56 over its 32 hops", 32, "eq", lambda: len(HOP4()))
C("I11", I, "this increment holds less than 2% of the energy of the residual stream", 2, "lt",
  lambda: 100 * max(PSA("a_over_xp")[3:15]))
C("I12", I, "none of the 273 million compared entries of the two copies differs", 273, "round 0",
  lambda: K("twoproc/p0/entries") / 1e6 if K("twoproc/p0/diff") == 0 else -1)
C("I13", I, "which fits 126 configurations of OLMoE in logarithmic scale with R^2=0.991", 126, "eq",
  lambda: len(KLXY("olmoe")[0]))
C("I14", I, "which fits 126 configurations of OLMoE in logarithmic scale with R^2=0.991", 0.991, "round 3",
  lambda: K("olmoe.klfit/r2"))
C("I15", I, "every point of it from 8,000 to 20,000 bits per token and layer coincides with the discrete optimum",
  "largest relative gap of the greedy points from 8,000 to 20,000 bits to the optimum at most 1e-12", "true",
  lambda: abs(K("offline.greedy_vs_dp/max_gap")) <= 1e-12 and K("offline.greedy_vs_dp/n_points") > 0)
C("I16", I, "with 28.2% and 39.8% fewer bits than group-wise integer quantization", 28.2, "round 1",
  lambda: SV("olmoe", B01("olmoe", "TokDelta")))
C("I17", I, "with 28.2% and 39.8% fewer bits than group-wise integer quantization", 39.8, "round 1",
  lambda: SV("granite", B01("granite", "TokDelta")))
C("I18", I, "It also needs 17.2% and 20.1% fewer bits than the strongest split without mirrored copies", 17.2,
  "round 1", lambda: 100 * (1 - B01("olmoe", "TokDelta") / K("outlier.olmoe/B01_outlier")))
C("I19", I, "It also needs 17.2% and 20.1% fewer bits than the strongest split without mirrored copies", 20.1,
  "round 1", lambda: 100 * (1 - B01("granite", "TokDelta") / K("outlier.granite/B01_outlier")))
C("I20", I, "Over links that erase from 0.1% to 10% of the messages", 0.1, "round 1",
  lambda: 100 * min(E1P("olmoe") + E1P("granite")))
C("I21", I, "Over links that erase from 0.1% to 10% of the messages", 10, "round 0",
  lambda: 100 * max(E1P("olmoe") + E1P("granite")))
C("I22", I, "lowers the answer divergence of the memoryless split by about 49% to 85% with fewer bits", 49,
  "about 0.5", lambda: K("erasure.both/min_pct"))
C("I23", I, "lowers the answer divergence of the memoryless split by about 49% to 85% with fewer bits", 85,
  "about 0.6", lambda: K("erasure.both/max_pct"))
C("I24", I, "lowers the answer divergence of the memoryless split by about 49% to 85% with fewer bits",
  "TokDelta uses fewer bits than memoryless, all components (both models)", "true",
  lambda: K("erasure.olmoe/bits/mir-P-a16k-ef") < K("erasure.olmoe/bits/mem-P-a16k-ef")
  and K("erasure.granite/bits/mir-P-a14k-ef") < K("erasure.granite/bits/mem-P-a18k-ef"))
C("I25", I, "the airtime-aware bit allocation needs 3.9% less airtime than the allocation for equal rates", 3.9,
  "round 1", lambda: 100 * (1 - K("olmoe.table2/0.1/rho16") / K("olmoe.table2/0.1/equal")))
C("I26", I, "shortens the prefill of a 512-token prompt from about 8 s in fp16 to about 2.1 s", 8, "about 0.2",
  lambda: K("sys.fp16/prefill_s"))
C("I27", I, "shortens the prefill of a 512-token prompt from about 8 s in fp16 to about 2.1 s", 2.1, "about 0.05",
  lambda: K("sys.TokDelta/prefill_s"))
C("I28", I, "i.e., by about 74%, and by about 20% against group-wise integer quantization", 74, "about 0.5",
  lambda: 100 * SAVE1("fp16"))
C("I29", I, "i.e., by about 74%, and by about 20% against group-wise integer quantization", 20, "about 0.5",
  lambda: 100 * SAVE1("group int (memoryless)"))
C("I30", I, "It also supports about 4.1 times as many users as fp16", 4.1, "about 0.05",
  lambda: K("sys.TokDelta/users") / K("sys.fp16/users"))
C("F1", "Fig. 1", "in the allocation for equal rates at 16,000 bits per token and layer", 16000, "about 50",
  lambda: COND("olmoe", "mir-P-a16k-ef")["bits"])

# ------------------------------------------------------------------------------------------------ section II
S2 = "Section II"
C("S2-1", S2, "which is r=1 for OLMoE", 1, "eq", lambda: CFG("olmoe").get("residual_multiplier", 1))
C("S2-2", S2, "r=0.22 for Granite-3.1-3B-A800M", 0.22, "round 2", lambda: CFG("granite")["residual_multiplier"])
C("S2-3", S2, "the experts hold 93% of the 6.9 billion parameters, so the device keeps 0.47 billion parameters", 93,
  "round 0", lambda: 100 * ST()["experts"] / ST()["total"])
C("S2-4", S2, "the experts hold 93% of the 6.9 billion parameters, so the device keeps 0.47 billion parameters", 6.9,
  "round 1", lambda: ST()["total"] / 1e9)
C("S2-5", S2, "the experts hold 93% of the 6.9 billion parameters, so the device keeps 0.47 billion parameters", 0.47,
  "round 2", lambda: ST()["device"] / 1e9)

# ------------------------------------------------------------------------------------------------ section III
S3 = "Section III"
C("S3-1", S3, "the device sends the index of the token, i.e., ell^rm s=16 bits per token", 16, "eq",
  lambda: RAW("olmoe/eval/mir-P-a16k-ef/mmlu_meta.json")["bits_side"])
C("S3-2", S3, "the device sends the index of the token, i.e., ell^rm s=16 bits per token",
  "both vocabularies have at most 2^16 entries", "true",
  lambda: CFG("olmoe")["vocab_size"] <= 2 ** 16 and CFG("granite")["vocab_size"] <= 2 ** 16)

# ------------------------------------------------------------------------------------------------ section IV
S4 = "Section IV"
C("S4-1", S4, "shows the 16 group maxima of the MoE increment bm m_9 for one token", 16, "eq",
  lambda: len(SAMPLE()["m"]))
C("S4-2", S4, "The prediction lowers every group maximum", "innovation maximum below increment maximum in all 16 "
  "groups", "true", lambda: all(i < m for i, m in zip(SAMPLE()["im"], SAMPLE()["m"])))
C("S4-3", S4, "the rotation spreads the two groups that stand out in the innovation over all groups", 2, "eq",
  lambda: STANDOUT(SAMPLE()["im"]))
C("S4-4", S4, "Every inner sum is an integer of magnitude at most Gcdot127^2<2^24", "128 x 127^2 < 2^24", "true",
  lambda: 128 * 127 ** 2 < 2 ** 24)
C("S4-5", S4, "i.e., 8 MB per layer in 8-bit integers for d=2048", 8, "round 0", lambda: 2 * 2048 ** 2 / 2 ** 20)
C("S4-6", S4, "cB=2,3,4,5,6,8", [2, 3, 4, 5, 6, 8], "eq", lambda: list(OC.BITS))
C("S4-7", S4, "which is 8.15 for Gaussian entries", 8.15, "round 2", lambda: K("offline.gaussian_peak_factor"))
C("S4-8", S4, "one block of 2,048 entries for OLMoE", 2048, "eq", lambda: P2DIV(CFG("olmoe")["hidden_size"]))
C("S4-9", S4, "and three blocks of 512 for Granite", [3, 512], "eq",
  lambda: [CFG("granite")["hidden_size"] // P2DIV(CFG("granite")["hidden_size"]), P2DIV(CFG("granite")["hidden_size"])])
C("S4-10", S4, "brings the peak factor of every downlink message of OLMoE to at most about the Gaussian value", 8.2,
  "le", lambda: max(PSA("im_peakH")))
C("S4-11", S4, "G=128 entries", 128, "eq", lambda: OC.G)

# ------------------------------------------------------------------------------------------------ section V
S5 = "Section V"
C("S5-1", S5, "the allocation moves bits to the downlink hops when the uplink is four times slower",
  "the allocation for rho=4 has more downlink and fewer uplink bits than that for rho=1", "true",
  lambda: K(f"{PS}/mir-P-a16k-r4-ef/mean_dn") > K(f"{PS}/mir-P-a16k/mean_dn")
  and K(f"{PS}/mir-P-a16k-r4-ef/mean_up") < K(f"{PS}/mir-P-a16k/mean_up"))
C("S5-2", S5, "the uplink hops of layers 1 and 9 and the downlink hops of layers 2 and 16",
  "the four hops differ in 4-bit divergence and in decay rate", "true",
  lambda: len({round(HOP4()[k], 6) for k in (("up", 1), ("up", 9), ("dn", 2), ("dn", 16))}) == 4 and len({round(float(
      -np.polyfit([3, 4, 5, 6], np.log2([RI.hop_table("olmoe", "H", True)[("mirror", dr, l - 1)][b]
                                         for b in (3, 4, 5, 6)]), 1)[0]), 2)
      for dr, l in (("up", 1), ("up", 9), ("dn", 2), ("dn", 16))}) == 4)
C("S5-3", S5, "i.e., 192 passes and 7 minutes per mode on one V100 GPU for OLMoE", 192, "eq",
  lambda: 2 * 16 * len(OC.BITS))
C("S5-4", S5, "i.e., 192 passes and 7 minutes per mode on one V100 GPU for OLMoE", 7, "round 0",
  lambda: K("offline.table_minutes_per_mode"))
C("S5-5", S5, "obtains alpha=1.35 and c_0=0.99 with R^2=0.991 on 126 configurations of OLMoE", 1.35, "round 2",
  lambda: K("olmoe.klfit/slope"))
C("S5-6", S5, "obtains alpha=1.35 and c_0=0.99 with R^2=0.991 on 126 configurations of OLMoE", 0.99, "round 2",
  lambda: K("olmoe.klfit/c0"))
C("S5-7", S5, "obtains alpha=1.35 and c_0=0.99 with R^2=0.991 on 126 configurations of OLMoE", 0.991, "round 3",
  lambda: K("olmoe.klfit/r2"))
C("S5-8", S5, "obtains alpha=1.35 and c_0=0.99 with R^2=0.991 on 126 configurations of OLMoE", 126, "eq",
  lambda: K("olmoe.klfit/n"))
C("S5-9", S5, "which lowers the divergence of every configuration and keeps their order with a rank correlation of "
  "0.95", "every configuration with feedback lies below the same configuration without it", "true",
  lambda: PEFOK("olmoe"))
C("S5-10", S5, "keeps their order with a rank correlation of 0.95", 0.95, "round 2",
  lambda: K("offline.feedback_vs_line/spearman"))
C("S5-11", S5, "the decay rates of OLMoE range from 0.69 to 2.22", 0.69, "round 2", lambda: K("olmoe.beta.PH/min"))
C("S5-12", S5, "the decay rates of OLMoE range from 0.69 to 2.22", 2.22, "round 2", lambda: K("olmoe.beta.PH/max"))
C("S5-13", S5, "i.e., 1.6 bits for the median decay rate beta_kappa=1.24 of OLMoE", 1.6, "round 1",
  lambda: 2 / K("olmoe.beta.PH/median"))
C("S5-14", S5, "i.e., 1.6 bits for the median decay rate beta_kappa=1.24 of OLMoE", 1.24, "round 2",
  lambda: K("olmoe.beta.PH/median"))
C("S5-15", S5, "have an arithmetic mean of 1.44 times their geometric mean", 1.44, "round 2",
  lambda: float(np.mean(list(HOP4().values())) / math.exp(np.mean(np.log(list(HOP4().values()))))))
C("S5-16", S5, "so (c) gives 0.43 bits per entry and hop for beta=1.24", 0.43, "round 2",
  lambda: math.log2(K("olmoe.hop4.PH/am_gm")) / K("olmoe.beta.PH/median"))
C("S5-17", S5, "every move between 8,000 and 20,000 bits per token and layer adds 128 bits per token and layer", 128,
  "eq", lambda: K("olmoe.greedy_steps/step_min") if K("olmoe.greedy_steps/step_min")
  == K("olmoe.greedy_steps/step_max") else -1)
C("S5-18", S5, "i.e., about 0.3 ms on a CPU for 2L=32 hops", 0.3, "about 0.05", lambda: GTIME()["heap_ms_median"])
C("S5-19", S5, "i.e., about 0.3 ms on a CPU for 2L=32 hops", 32, "eq", lambda: GTIME()["n_hops"])
C("S5-20", S5, "sends the new bit width and coding mode of every hop, i.e., 5 bits per hop", 5, "eq",
  lambda: math.ceil(math.log2((len(OC.BITS) + 1) * 4)))

# ------------------------------------------------------------------------------------------------ setup
SA = "Section VI-A"
C("S6A-1", SA, "with L=16, d=2048, and the top 8 of 64 experts per layer", [16, 2048, 8, 64], "eq",
  lambda: [CFG("olmoe")[k] for k in ("num_hidden_layers", "hidden_size", "num_experts_per_tok", "num_experts")])
C("S6A-2", SA, "with L=32, d=1536, the top 8 of 40 experts, and r=0.22", [32, 1536, 8, 40, 0.22], "eq",
  lambda: [CFG("granite")[k] for k in ("num_hidden_layers", "hidden_size", "num_experts_per_tok",
                                       "num_local_experts", "residual_multiplier")])
C("S6A-3", SA, "We evaluate 1,000 questions of MMLU", 1000, "eq",
  lambda: len(RAW("data/selection.json")["test"]["mmlu"]))
C("S6A-4", SA, "drawn in proportion to its 57 subjects with five examples each", 57, "eq",
  lambda: len({r["subject"] for r in JSONL("olmoe/eval/ref/mmlu.jsonl")}))
C("S6A-5", SA, "drawn in proportion to its 57 subjects with five examples each", "five development examples per "
  "subject", "true", lambda: "assert all(len(v) == 5 for v in shots.values())" in TXT("tokdelta/prepare.py"))
C("S6A-6", SA, "and 500 questions each of ARC-Challenge", [500, 500], "eq",
  lambda: [len(RAW("data/selection.json")["test"][b]) for b in ("arc", "hellaswag")])
C("S6A-7", SA, "MMLU is scored by the largest log-probability of the four answer letters", 4, "eq",
  lambda: len(JSONL("olmoe/eval/ref/mmlu.jsonl")[0]["lp"])
  if len({len(r["lp"]) for r in JSONL("olmoe/eval/ref/mmlu.jsonl")}) == 1 else -1)
C("S6A-8", SA, "measured on 96 calibration texts with 16,927 token positions for OLMoE", [96, 16927], "eq",
  lambda: [RAW("olmoe/probe/pstats.json")["n_seqs"], RAW("olmoe/probe/pstats.json")["n_pos"]])
C("S6A-9", SA, "These are the first 24 texts of four sources", [24, 4], "eq",
  lambda: [RAW("olmoe/probe/pstats.json")["per_source"], len(K("offline.source_consistency/sources"))])
C("S6A-10", SA, "with the ridge weight chosen on a held-out fifth of them", 0.2, "about 0.02",
  lambda: RAW("olmoe/probe/predfit.json")["n_held_seqs"] / (RAW("olmoe/probe/predfit.json")["n_held_seqs"]
                                                            + RAW("olmoe/probe/predfit.json")["n_train_seqs"]))
C("S6A-11", SA, "The feedback weights are eta^up=0.5 and eta^dn=1 for both models", [[0.5, 1.0], [0.5, 1.0]], "eq",
  lambda: [RAW("specs/olmoe_pefalloc_info.json")["mirror_weights"],
           RAW("specs/granite_pefalloc_info.json")["mirror_weights"]])
C("S6A-12", SA, "i.e., the pair with the smallest mean log divergence over five uniform configurations",
  ["0.5-1", "0.5-1", "(0.5, 1.0)", "(0.5, 1.0)"], "eq",
  lambda: [PEFARGMIN("olmoe"), PEFARGMIN("granite"), INFOARGMIN("specs/olmoe_pefalloc_info.json"),
           INFOARGMIN("specs/granite_pefalloc_info.json")])
C("S6A-13", SA, "over five uniform configurations of the calibration texts", [5, 5], "eq",
  lambda: [PEFBASES("olmoe"), PEFBASES("granite")])
C("S6A-14", SA, "For Granite, the hop table covers the rotated modes, with and without prediction", [["H"], ["H"]],
  "eq", lambda: [KINDS("granite", "single_*of*.json"), KINDS("granite", "psingle_*of*.json")])
C("S6A-15", SA, "between 8,700 and 22,000 bits per token and layer for OLMoE", 8700, "about 50",
  lambda: min(ALLOC_BITS("olmoe")))
C("S6A-16", SA, "between 8,700 and 22,000 bits per token and layer for OLMoE", 22000, "about 50",
  lambda: max(ALLOC_BITS("olmoe")))
C("S6A-17", SA, "and between 6,500 and 19,700 bits for Granite", 6500, "about 50", lambda: min(ALLOC_BITS("granite")))
C("S6A-18", SA, "and between 6,500 and 19,700 bits for Granite", 19700, "about 50", lambda: max(ALLOC_BITS("granite")))
C("S6A-19", SA, "i.e., R_up=R_dn=69.2 Mbit per second", 69.2, "round 1", lambda: K("sys.rate_mbps"))
C("S6A-20", SA, "Every hop pays a user-plane latency of t_rm a=0.5 ms", 0.5, "round 1",
  lambda: 1e3 * SIG(RI.system_numbers, "ta"))
C("S6A-21", SA, "send the routing decision, i.e., 176 bits per token and layer", [176, 176], "eq",
  lambda: [COND("olmoe", "mem-G4-4")["bits"] - 2 * ELL(4, 2048), COND("granite", "mem-G4-4")["bits"] - 2 * ELL(4, 1536)])
C("S6A-22", SA, "sends every hop in fp16, i.e., 65,536 bits per token and layer for OLMoE", 65536, "eq",
  lambda: K("sys.fp16/bits_layer"))
C("S6A-23", SA, "quantizes the expert input with 4 or 8 bits per entry", [4, 8], "eq",
  lambda: BITS_IN("olmoe", "uplink only", r"^mem-G(\d+)-16$"))
C("S6A-24", SA, "with 2 to 8 bits per entry", [2, 8], "eq",
  lambda: [min(BITS_IN("olmoe", "per-channel int", r"-u(\d+)-")), max(BITS_IN("olmoe", "per-channel int", r"-u(\d+)-"))])
C("S6A-25", SA, "with 256 codewords per subvector", "256 codewords per subvector in the codec", "true",
  lambda: "nearest of 256 codewords" in TXT("tokdelta/codec.py"))
C("S6A-26", SA, "at 64 to 1,024 bits per message", [64, 1024], "eq",
  lambda: [min(BITS_IN("olmoe", "PCA + PQ", r"pq(\d+)")), max(BITS_IN("olmoe", "PCA + PQ", r"pq(\d+)"))])
C("S6A-27", SA, "uniform bit widths from 3 to 8 bits per entry for OLMoE and from 4 to 8 bits for Granite",
  [[3, 8], [4, 8]], "eq",
  lambda: [[min(BITS_IN(m, "group int (memoryless)", r"(\d+)")), max(BITS_IN(m, "group int (memoryless)", r"(\d+)"))]
           for m in ("olmoe", "granite")])
C("S6A-28", SA, "sends the eight entries of largest magnitude of every uplink message in fp16 with their indices",
  [216, 216], "eq",
  lambda: [K("outlier.olmoe/configs/mem-P-a16k-ef+O8H/bits") - COND("olmoe", "mem-P-a16k-ef")["bits"],
           K("outlier.granite/configs/mem-P-a16k-ef+O8H/bits") - COND("granite", "mem-P-a16k-ef")["bits"]])

# ------------------------------------------------------------------------------------------------ Table I
T1 = "Table I"
ROWS1 = [("fp16", "fp16"), ("Uplink only", "uplink only"), ("Group int", "group int (memoryless)"),
         ("+ rotation (memoryless)", "memoryless + rotation, uniform"), ("+ allocation (memoryless)",
                                                                         "memoryless + allocation"),
         ("+ prediction (memoryless)", "memoryless + prediction + allocation"),
         ("+ feedback (all components)", "memoryless + prediction + allocation + feedback"),
         ("+ fp16 outliers", None), ("Group int (mirrored)", "mirror, group int"),
         ("+ rotation (mirrored)", "mirror + rotation, uniform"), ("+ allocation (mirrored)", "mirror + allocation"),
         ("+ prediction (mirrored)", "TokDelta without feedback"), ("+ feedback (TokDelta)", "TokDelta")]
PRINTED1 = {
    "fp16": (65536, 231.8, 49152, 186.2), "Uplink only": (41907, 112.2, 33441, 94.7),
    "Group int": (19750, 0, 17173, 0), "+ rotation (memoryless)": (19017, -3.7, 15106, -12.0),
    "+ allocation (memoryless)": (18006, -8.8, 14090, -18.0), "+ prediction (memoryless)": (18131, -8.2, 13912, -19.0),
    "+ feedback (all components)": (17453, -11.6, 13147, -23.4), "+ fp16 outliers": (17136, -13.2, 12935, -24.7),
    "Group int (mirrored)": (18754, -5.0, 16225, -5.5), "+ rotation (mirrored)": (17124, -13.3, 13978, -18.6),
    "+ allocation (mirrored)": (17036, -13.7, 13157, -23.4), "+ prediction (mirrored)": (15370, -22.2, 11364, -33.8),
    "+ feedback (TokDelta)": (14187, -28.2, 10337, -39.8)}
WHERE1 = {"fp16": "fp16 & 65,536 & +231.8% & 49,152 & +186.2%", "Uplink only": "Uplink only & 41,907 & +112.2% & "
          "33,441 & +94.7%", "Group int": "Group int & 19,750 & 0 & 17,173 & 0",
          "+ rotation (memoryless)": "quad + rotation & 19,017 & -3.7% & 15,106 & -12.0%",
          "+ allocation (memoryless)": "quad + allocation & 18,006 & -8.8% & 14,090 & -18.0%",
          "+ prediction (memoryless)": "quad + prediction & 18,131 & -8.2% & 13,912 & -19.0%",
          "+ feedback (all components)": "quad + feedback (all components) & 17,453 & -11.6% & 13,147 & -23.4%",
          "+ fp16 outliers": "quad + fp16 outliers & 17,136 & -13.2% & 12,935 & -24.7%",
          "Group int (mirrored)": "Group int & 18,754 & -5.0% & 16,225 & -5.5%",
          "+ rotation (mirrored)": "quad + rotation & 17,124 & -13.3% & 13,978 & -18.6%",
          "+ allocation (mirrored)": "quad + allocation & 17,036 & -13.7% & 13,157 & -23.4%",
          "+ prediction (mirrored)": "quad + prediction & 15,370 & -22.2% & 11,364 & -33.8%",
          "+ feedback (TokDelta)": "quad + feedback (TokDelta) & textbf14,187 & bm-28.2% & textbf10,337 & bm-39.8%"}


def _b01(m, fam):
    return K(f"outlier.{m}/B01_outlier") if fam is None else B01(m, fam)


_n = 0
for row, fam in ROWS1:
    p = PRINTED1[row]
    for j, m in enumerate(("olmoe", "granite")):
        _n += 1
        C(f"T1-{_n:02d}", T1, WHERE1[row], p[2 * j], "round 0", lambda m=m, fam=fam: _b01(m, fam))
        _n += 1
        C(f"T1-{_n:02d}", T1, WHERE1[row], p[2 * j + 1], "round 1", lambda m=m, fam=fam: CH(m, _b01(m, fam)))

# ------------------------------------------------------------------------------------------------ Table II
T2 = "Table II"
for m, gi, td, sv in (("olmoe", (23577, 19750, 17046), (16739, 14187, 12668), (29.0, 28.2, 25.7)),
                      ("granite", (19300, 17173, 15660), (11719, 10337, 9235), (39.3, 39.8, 41.0))):
    for t, a, b, s in zip(("0.05", "0.1", "0.2"), gi, td, sv):
        C(f"T2-{m}-gi-{t}", T2, "Group int & 23,577 & 19,750 & 17,046 & 19,300 & 17,173 & 15,660", a, "round 0",
          lambda m=m, t=t: K(f"thresholds.{m}/B{t}/group_int"))
        C(f"T2-{m}-td-{t}", T2, "TokDelta & 16,739 & 14,187 & 12,668 & 11,719 & 10,337 & 9,235", b, "round 0",
          lambda m=m, t=t: K(f"thresholds.{m}/B{t}/TokDelta"))
        C(f"T2-{m}-sv-{t}", T2, "Saving & bm29.0% & bm28.2% & bm25.7% & bm39.3% & bm39.8% & bm41.0%", s, "round 1",
          lambda m=m, t=t: K(f"thresholds.{m}/saving_{t}_pct"))
C("T2-acc-olmoe", T2, "-0.93% at 16,001 bits", -0.93, "round 2", lambda: COND("olmoe", OP("olmoe", "TokDelta"))["dbar"])
C("T2-bits-olmoe", T2, "-0.93% at 16,001 bits", 16001, "round 0",
  lambda: COND("olmoe", OP("olmoe", "TokDelta"))["bits"])
C("T2-acc-granite", T2, "-0.67% at 10,512 bits", -0.67, "round 2",
  lambda: COND("granite", OP("granite", "TokDelta"))["dbar"])
C("T2-bits-granite", T2, "-0.67% at 10,512 bits", 10512, "round 0",
  lambda: COND("granite", OP("granite", "TokDelta"))["bits"])

# ------------------------------------------------------------------------------------------------ section VI-B
SB = "Section VI-B"
C("S6B-1", SB, "PCA+PQ loses more than 36% of the accuracy at 64 to 1,024 bits per message", 36, "gt",
  lambda: min(-COND("olmoe", c)["dbar"] for c in FAMILY("olmoe", "PCA + PQ")))
C("S6B-2", SB, "i.e., falls to the chance level", "mean accuracy of every PCA+PQ configuration within 25 +- 3%",
  "true", lambda: all(abs(float(np.mean([COND("olmoe", c)[b] for b in RI.BENCHES])) - 25) <= 3
                      for c in FAMILY("olmoe", "PCA + PQ")))
C("S6B-3", SB, "TokDelta stays above this line from about 14,000 bits per token and layer", 14000, "about 500",
  lambda: XING(TD_FR()["x"], TD_FR()["y"], -1.0))
C("S6B-4", SB, "TokDelta stays above this line from about 14,000 bits per token and layer",
  "the envelope stays above -1% after the crossing", "true",
  lambda: ABOVE_AFTER(TD_FR()["x"], TD_FR()["y"], -1.0))
C("S6B-5", SB, "per-channel int loses more than 4% of the accuracy with 8 bits per entry, i.e., about 33,000 bits", 4,
  "gt", lambda: -COND("olmoe", "base:M-u8-Dq")["dbar"])
C("S6B-6", SB, "per-channel int loses more than 4% of the accuracy with 8 bits per entry, i.e., about 33,000 bits",
  33000, "about 100", lambda: COND("olmoe", "base:M-u8-Dq")["bits"])
C("S6B-7", SB, "TokDelta reaches this line with the fewest bits", "TokDelta has the smallest B_0.1 of OLMoE", "true",
  lambda: B01("olmoe", "TokDelta") < min([v["value"] for k, v in RAW("derived/numbers.json").items()
                                          if k.startswith("olmoe.B0.1.") and k != "olmoe.B0.1.TokDelta"]
                                         + [K("outlier.olmoe/B01_outlier")]))
C("S6B-8", SB, "uplink only needs more than the 32,768 bits that its fp16 downlink alone takes", 32768, "eq",
  lambda: 16 * 2048 if B01("olmoe", "uplink only") > 16 * 2048 else -1)
C("S6B-9", SB, "TokDelta reaches an answer divergence of 0.1 with 14,187 and 10,337 bits", 14187, "round 0",
  lambda: B01("olmoe", "TokDelta"))
C("S6B-10", SB, "TokDelta reaches an answer divergence of 0.1 with 14,187 and 10,337 bits", 10337, "round 0",
  lambda: B01("granite", "TokDelta"))
C("S6B-11", SB, "These are 28.2% and 39.8% fewer bits than group int", 28.2, "round 1",
  lambda: K("thresholds.olmoe/saving_0.1_pct"))
C("S6B-12", SB, "These are 28.2% and 39.8% fewer bits than group int", 39.8, "round 1",
  lambda: K("thresholds.granite/saving_0.1_pct"))
C("S6B-13", SB, "and 17.2% and 20.1% fewer than memoryless, all components with fp16 outliers", 17.2, "round 1",
  lambda: K("outlier.olmoe/saving_pct"))
C("S6B-14", SB, "and 17.2% and 20.1% fewer than memoryless, all components with fp16 outliers", 20.1, "round 1",
  lambda: K("outlier.granite/saving_pct"))
C("S6B-15", SB, "the mirrored split needs 5.0% and 5.5% fewer bits than the memoryless split", 5.0, "round 1",
  lambda: SV("olmoe", B01("olmoe", "mirror, group int")))
C("S6B-16", SB, "the mirrored split needs 5.0% and 5.5% fewer bits than the memoryless split", 5.5, "round 1",
  lambda: SV("granite", B01("granite", "mirror, group int")))
for i, (m, fam, pv) in enumerate([("olmoe", "mirror + rotation, uniform", 13.3), ("olmoe", "mirror + allocation", 13.7),
                                  ("olmoe", "TokDelta without feedback", 22.2), ("olmoe", "TokDelta", 28.2),
                                  ("granite", "mirror + rotation, uniform", 18.6),
                                  ("granite", "mirror + allocation", 23.4),
                                  ("granite", "TokDelta without feedback", 33.8), ("granite", "TokDelta", 39.8)]):
    C(f"S6B-{17 + i}", SB, "raises the saving against group int to 13.3%, 13.7%, 22.2%, and 28.2% for OLMoE and to "
      "18.6%, 23.4%, 33.8%, and 39.8% for Granite", pv, "round 1", lambda m=m, fam=fam: SV(m, B01(m, fam)))
C("S6B-25", SB, "the prediction and the feedback save 16.7% of the bits on the mirrored split", 16.7, "round 1",
  lambda: 100 * K("olmoe.ladder/pred_fb_mirrored"))
C("S6B-26", SB, "against 3.1% on the memoryless split for OLMoE", 3.1, "round 1",
  lambda: 100 * K("olmoe.ladder/pred_fb_memoryless"))
C("S6B-27", SB, "and 21.4% against 6.7% for Granite", 21.4, "round 1", lambda: 100 * K("granite.ladder/pred_fb_mirrored"))
C("S6B-28", SB, "and 21.4% against 6.7% for Granite", 6.7, "round 1",
  lambda: 100 * K("granite.ladder/pred_fb_memoryless"))
C("S6B-29", SB, "every component of TokDelta lowers B_0.1 on the mirrored split",
  "the mirrored rows of Table I decrease for both models", "true",
  lambda: DECR(LADDER("olmoe", "mir")) and DECR(LADDER("granite", "mir")))
C("S6B-30", SB, "TokDelta needs from 25.7% to 29.0% fewer bits than group int for OLMoE", 25.7, "round 1",
  lambda: min(K(f"thresholds.olmoe/saving_{t}_pct") for t in ("0.05", "0.1", "0.2")))
C("S6B-31", SB, "TokDelta needs from 25.7% to 29.0% fewer bits than group int for OLMoE", 29.0, "round 1",
  lambda: max(K(f"thresholds.olmoe/saving_{t}_pct") for t in ("0.05", "0.1", "0.2")))
C("S6B-32", SB, "and from 39.3% to 41.0% fewer for Granite", 39.3, "round 1",
  lambda: min(K(f"thresholds.granite/saving_{t}_pct") for t in ("0.05", "0.1", "0.2")))
C("S6B-33", SB, "and from 39.3% to 41.0% fewer for Granite", 41.0, "round 1",
  lambda: max(K(f"thresholds.granite/saving_{t}_pct") for t in ("0.05", "0.1", "0.2")))
C("S6B-34", SB, "both configurations lose less than 1% of the accuracy", 1, "lt",
  lambda: max(-COND("olmoe", OP("olmoe", "TokDelta"))["dbar"], -COND("granite", OP("granite", "TokDelta"))["dbar"]))

# ------------------------------------------------------------------------------------------------ Table III
T3 = "Table III"
C("T3-1", T3, "against the measured error energy & within 0.6%", 0.6, "le", lambda: 100 * K("olmoe.noise_model/max_dev"))
C("T3-2", T3, "Integer against floating-point predictors & within 0.37% of energy", 0.37, "round 2",
  lambda: 100 * max(PSA("fixed_vs_float_up") + PSA("fixed_vs_float_dn")))
C("T3-3", T3, "Integer predictors, GPU against CPU & 0 of 268 million differ", 268, "round 0",
  lambda: XHW()["total"]["entries"] / 1e6 if XHW()["total"]["fixed_diff"] == 0 else -1)
C("T3-4", T3, "Floating-point predictors, GPU against CPU & 94.6% differ", 94.6, "round 1",
  lambda: 100 * XHW()["total"]["float_diff"] / XHW()["total"]["entries"])
C("T3-5", T3, "Two copies in two processes & 0 of 273 million differ", 273, "round 0",
  lambda: K("twoproc/p0/entries") / 1e6 if K("twoproc/p0/diff") == 0 else -1)
C("T3-6", T3, "Two copies with 10% of the messages erased & 0 of 273 million differ", 273, "round 0",
  lambda: K("twoproc/p0.1/entries") / 1e6 if K("twoproc/p0.1/diff") == 0 else -1)
C("T3-7", T3, "Two copies with 10% of the messages erased & 0 of 273 million differ", 10, "round 0",
  lambda: K("twoproc/p0.1/erased_frac_pct"))
C("T3-8", T3, "Error energy under unit feedback weights & changes by at most 1.0%", 1.0, "le",
  lambda: 100 * max(abs(x) for d in ("dist_up", "dist_dn") for x in K(f"offline.feedback_energy_change/{d}").values()))
C("T3-9", T3, "KL divergence without and with unit feedback & 0.068 and 0.036", 0.068, "round 3",
  lambda: K("offline.feedback_energy_change/kl_without"))
C("T3-10", T3, "KL divergence without and with unit feedback & 0.068 and 0.036", 0.036, "round 3",
  lambda: K("offline.feedback_energy_change/kl_with"))

# ------------------------------------------------------------------------------------------------ section VI-C
SC = "Section VI-C"
C("S6C-1", SC, "the attention increment carries from about 0.1% to 2% of the energy of the residual stream in layers "
  "4 to 15", 0.1, "about 0.015", lambda: min(FSER("fig_innov", "a", "att_inc")["y"][3:15]))
C("S6C-2", SC, "the attention increment carries from about 0.1% to 2% of the energy of the residual stream in layers "
  "4 to 15", 2, "about 0.25", lambda: max(FSER("fig_innov", "a", "att_inc")["y"][3:15]))
C("S6C-3", SC, "the uplink innovations keep from about 6% to 60% of the energy of the attention increments", 6,
  "about 0.5", lambda: min(FSER("fig_innov", "a", "up_inn")["y"]))
C("S6C-4", SC, "the uplink innovations keep from about 6% to 60% of the energy of the attention increments", 60,
  "about 3", lambda: max(FSER("fig_innov", "a", "up_inn")["y"]))
C("S6C-5", SC, "and the downlink innovations from about 4% to 80% of that of the MoE increments", 4, "about 0.3",
  lambda: min(FSER("fig_innov", "a", "dn_inn")["y"]))
C("S6C-6", SC, "and the downlink innovations from about 4% to 80% of that of the MoE increments", 80, "about 2",
  lambda: max(FSER("fig_innov", "a", "dn_inn")["y"]))
C("S6C-7", SC, "on the uplink of layers 1 and 16 and on the downlink of layers 2 to 4", [[1, 16], [2, 3, 4]], "eq",
  lambda: [sorted(SMALLEST(PSA("ia_over_a"), 2)), sorted(SMALLEST(PSA("im_over_m"), 3))])
C("S6C-8", SC, "the MoE increments of layers 2 to 5 and 9 to 11 have peak factors from about 50 to 130", 50,
  "about 2", lambda: min(FSER("fig_innov", "b", "inc")["y"][i - 1] for i in (2, 3, 4, 5, 9, 10, 11)))
C("S6C-9", SC, "the MoE increments of layers 2 to 5 and 9 to 11 have peak factors from about 50 to 130", 130,
  "about 3", lambda: max(FSER("fig_innov", "b", "inc")["y"][i - 1] for i in (2, 3, 4, 5, 9, 10, 11)))
C("S6C-10", SC, "The prediction leaves a peak factor of about 120 in the innovation of layer 3", 120, "about 2",
  lambda: FSER("fig_innov", "b", "inn")["y"][2])
C("S6C-11", SC, "the rotation brings every layer to at most about the dotted Gaussian value", 8.2, "le",
  lambda: max(FSER("fig_innov", "b", "rot")["y"]))
C("S6C-12", SC, "This is because the MoE increment of layer 3 writes the massive activations", 3, "eq",
  lambda: int(np.argmax([PSA("xp_energy")[i + 1] / PSA("xp_energy")[i] for i in range(15)])) + 1)
C("S6C-13", SC, "matches the measured error energy of all 32 hops within 0.6% for b from 3 to 8", 32, "eq",
  lambda: K("olmoe.noise_model/n") // len([b for b in OC.BITS if b >= 3]))
C("S6C-14", SC, "matches the measured error energy of all 32 hops within 0.6% for b from 3 to 8", 0.6, "le",
  lambda: 100 * K("olmoe.noise_model/max_dev"))
C("S6C-15", SC, "the integer predictors differ from the floating-point ones by at most 0.37% of their energy", 0.37,
  "round 2", lambda: 100 * max(PSA("fixed_vs_float_up") + PSA("fixed_vs_float_dn")))
C("S6C-16", SC, "and their 268 million outputs agree in every bit on the V100 GPU and on an x86 CPU", 268, "round 0",
  lambda: XHW()["total"]["entries"] / 1e6 if XHW()["total"]["fixed_diff"] == 0 else -1)
C("S6C-17", SC, "none of the 273 million entries of the two copies differs", 273, "round 0",
  lambda: K("twoproc/p0/entries") / 1e6 if K("twoproc/p0/diff") == 0 and K("twoproc/p0.1/diff") == 0 else -1)
C("S6C-18", SC, "With the device on the x86 CPU and the edge server on the V100 GPU in two processes",
  "device on an x86 CPU, edge server on a V100", "true",
  lambda: "x86" in K("twoproc/p0/device") and "V100" in K("twoproc/p0/edge"))
C("S6C-19", SC, "This holds with 10% of the messages erased", 10, "round 0", lambda: K("twoproc/p0.1/erased_frac_pct"))
C("S6C-20", SC, "so the floating-point predictors differ in 94.6% of the entries", 94.6, "round 1",
  lambda: 100 * XHW()["total"]["float_diff"] / XHW()["total"]["entries"])
C("S6C-21", SC, "unit feedback weights change the error energy of every link by at most 1.0%", 1.0, "le",
  lambda: 100 * max(abs(x) for d in ("dist_up", "dist_dn") for x in K(f"offline.feedback_energy_change/{d}").values()))
C("S6C-22", SC, "and lower the KL divergence from 0.068 to 0.036", 0.068, "round 3",
  lambda: K("offline.feedback_energy_change/kl_without"))
C("S6C-23", SC, "and lower the KL divergence from 0.068 to 0.036", 0.036, "round 3",
  lambda: K("offline.feedback_energy_change/kl_with"))

# ------------------------------------------------------------------------------------------------ Table IV
T4 = "Table IV"
C("T4-1", T4, "Single-hop divergence at 4 bits & multicolumn2r2.39times10^-4 & - & 1.33times10^-2", 2.39, "round 2",
  lambda: 1e4 * min(HOP4().values()))
C("T4-2", T4, "Single-hop divergence at 4 bits & multicolumn2r2.39times10^-4 & - & 1.33times10^-2", 1.33, "round 2",
  lambda: 1e2 * max(HOP4().values()))
C("T4-3", T4, "Decay rate beta_kappa & multicolumn2r0.69 & 1.24 & 2.22", 0.69, "round 2", lambda: K("olmoe.beta.PH/min"))
C("T4-4", T4, "Decay rate beta_kappa & multicolumn2r0.69 & 1.24 & 2.22", 1.24, "round 2",
  lambda: K("olmoe.beta.PH/median"))
C("T4-5", T4, "Decay rate beta_kappa & multicolumn2r0.69 & 1.24 & 2.22", 2.22, "round 2", lambda: K("olmoe.beta.PH/max"))
C("T4-6", T4, "OLMoE, 126 & 0.99 & 1.35 & 0.991 & 0.99", 126, "eq", lambda: K("olmoe.klfit/n"))
C("T4-7", T4, "OLMoE, 126 & 0.99 & 1.35 & 0.991 & 0.99", 0.99, "round 2", lambda: K("olmoe.klfit/c0"))
C("T4-8", T4, "OLMoE, 126 & 0.99 & 1.35 & 0.991 & 0.99", 1.35, "round 2", lambda: K("olmoe.klfit/slope"))
C("T4-9", T4, "OLMoE, 126 & 0.99 & 1.35 & 0.991 & 0.99", 0.991, "round 3", lambda: K("olmoe.klfit/r2"))
C("T4-10", T4, "OLMoE, 126 & 0.99 & 1.35 & 0.991 & 0.99", 0.99, "round 2", lambda: KLSPEAR("olmoe"))
C("T4-11", T4, "Granite, 75 & 0.75 & 1.49 & 0.953 & 0.94", 75, "eq", lambda: K("granite.klfit/n"))
C("T4-12", T4, "Granite, 75 & 0.75 & 1.49 & 0.953 & 0.94", 0.75, "round 2", lambda: K("granite.klfit/c0"))
C("T4-13", T4, "Granite, 75 & 0.75 & 1.49 & 0.953 & 0.94", 1.49, "round 2", lambda: K("granite.klfit/slope"))
C("T4-14", T4, "Granite, 75 & 0.75 & 1.49 & 0.953 & 0.94", 0.953, "round 3", lambda: K("granite.klfit/r2"))
C("T4-15", T4, "Granite, 75 & 0.75 & 1.49 & 0.953 & 0.94", 0.94, "round 2", lambda: KLSPEAR("granite"))
C("T4-16", T4, "OLMoE with feedback, 24 & - & 1.41 & 0.968 & 0.95", 24, "eq", lambda: K("offline.feedback_vs_line/n_feedback"))
C("T4-17", T4, "OLMoE with feedback, 24 & - & 1.41 & 0.968 & 0.95", 1.41, "round 2",
  lambda: K("offline.feedback_vs_line/slope"))
C("T4-18", T4, "OLMoE with feedback, 24 & - & 1.41 & 0.968 & 0.95", 0.968, "round 3",
  lambda: K("offline.feedback_vs_line/r2"))
C("T4-19", T4, "OLMoE with feedback, 24 & - & 1.41 & 0.968 & 0.95", 0.95, "round 2",
  lambda: K("offline.feedback_vs_line/spearman"))
C("T4-20", T4, "Hop order across sources & multicolumn4rSpearman at least 0.96", 0.96, "ge",
  lambda: K("offline.source_consistency/spearman_min"))
C("T4-21", T4, "Divergence ratio with feedback & multicolumn4r0.61 to 0.72", 0.61, "round 2",
  lambda: K("offline.feedback_vs_line/ratio/mirror:0.5-1/0"))
C("T4-22", T4, "Divergence ratio with feedback & multicolumn4r0.61 to 0.72", 0.72, "round 2",
  lambda: K("offline.feedback_vs_line/ratio/mirror:0.5-1/1"))

# ------------------------------------------------------------------------------------------------ section VI-C, allocation
SD = "Section VI-C (allocation)"
C("S6D-1", SD, "shows the divergence of six of the 32 single hops with rotation and prediction", 6, "eq",
  lambda: len(SIXHOPS()))
C("S6D-2", SD, "shows the divergence of six of the 32 single hops with rotation and prediction",
  "the plotted values equal the hop table", "true",
  lambda: all(abs(v - HOP4()[k]) <= 1e-12 * max(1.0, abs(v)) for k, v in SIXHOPS().items()))
C("S6D-3", SD, "the divergence of these six hops spans from about 2times10^-4 to 8times10^-3", 2e-4, "about 0.5e-4",
  lambda: min(SIXHOPS().values()))
C("S6D-4", SD, "the divergence of these six hops spans from about 2times10^-4 to 8times10^-3", 8e-3, "about 0.5e-3",
  lambda: max(SIXHOPS().values()))
C("S6D-5", SD, "shows the divergence of 126 configurations, with uniform and random bit widths", 126, "eq",
  lambda: len(KLXY("olmoe")[0]))
C("S6D-6", SD, "the points lie on the line (refeq:klmap) in logarithmic scale with slope 1.35", 1.35, "round 2",
  lambda: FIG()["fig_calib"]["b"]["fit"]["slope"])
C("S6D-7", SD, "the single-hop divergence at 4 bits per entry ranges over a factor of 56", 56, "round 0",
  lambda: max(HOP4().values()) / min(HOP4().values()))
C("S6D-8", SD, "the decay rate beta_kappa, fitted over b from 3 to 6, ranges from 0.69 to 2.22",
  "the decay rate is fitted over b = 3 to 6", "true",
  lambda: "np.array([3, 4, 5, 6], float)" in TXT("tokdelta/analysis/numbers.py"))
C("S6D-9", SD, "the fit of (refeq:klmap) has R^2=0.991 for OLMoE and R^2=0.953 for Granite", 0.991, "round 3",
  lambda: K("olmoe.klfit/r2"))
C("S6D-10", SD, "the fit of (refeq:klmap) has R^2=0.991 for OLMoE and R^2=0.953 for Granite", 0.953, "round 3",
  lambda: K("granite.klfit/r2"))
C("S6D-11", SD, "orders their configurations with rank correlations of 0.99 and 0.94", 0.99, "round 2",
  lambda: KLSPEAR("olmoe"))
C("S6D-12", SD, "orders their configurations with rank correlations of 0.99 and 0.94", 0.94, "round 2",
  lambda: KLSPEAR("granite"))
C("S6D-13", SD, "The order of the hops agrees across the four calibration sources, with rank correlations of at least "
  "0.96", 0.96, "ge", lambda: K("offline.source_consistency/spearman_min"))
C("S6D-14", SD, "the divergence of a configuration falls to between 0.61 and 0.72 of the value on the line", 0.61,
  "round 2", lambda: K("offline.feedback_vs_line/ratio/mirror:0.5-1/0"))
C("S6D-15", SD, "the divergence of a configuration falls to between 0.61 and 0.72 of the value on the line", 0.72,
  "round 2", lambda: K("offline.feedback_vs_line/ratio/mirror:0.5-1/1"))
C("S6D-16", SD, "and the rank correlation stays at 0.95", 0.95, "round 2", lambda: K("offline.feedback_vs_line/spearman"))
C("S6D-17", SD, "rho=4 and rho=16 correspond to uplink SNRs of 3.4 dB and -4.8 dB", 3.4, "round 1",
  lambda: UPLINK_SNR(4))
C("S6D-18", SD, "rho=4 and rho=16 correspond to uplink SNRs of 3.4 dB and -4.8 dB", -4.8, "round 1",
  lambda: UPLINK_SNR(16))
C("S6D-19", SD, "rho=4 and rho=16 correspond to uplink SNRs of 3.4 dB and -4.8 dB", [3.4, -4.8], "eq",
  lambda: [round(K("sys.uplink_snr_db/4"), 1), round(K("sys.uplink_snr_db/16"), 1)])
C("S6D-20", SD, "the uplink hops get about 0.4 fewer bits per entry on average", 0.4, "about 0.05",
  lambda: K(f"{PS}/mir-P-a16k/mean_up") - K(f"{PS}/mir-P-a16k-r4-ef/mean_up"))
C("S6D-21", SD, "and the downlink hops about 0.4 more", 0.4, "about 0.05",
  lambda: K(f"{PS}/mir-P-a16k-r4-ef/mean_dn") - K(f"{PS}/mir-P-a16k/mean_dn"))
C("S6D-22", SD, "so the gap between the two links widens by about 0.9 bits", 0.9, "about 0.05",
  lambda: -K(f"{PS}/gap_shift_bits"))
C("S6D-24", SD, "from about 53% at rho=1 to about 87% at rho=16 for the greedy allocation", 53, "about 0.5",
  lambda: FY(FSER("fig_alloc", "b", "greedy"), 1))
C("S6D-25", SD, "from about 53% at rho=1 to about 87% at rho=16 for the greedy allocation", 87, "about 0.5",
  lambda: FY(FSER("fig_alloc", "b", "greedy"), 16))
C("S6D-26", SD, "and from about 55% to 95% for Proposition refprop:alloc(a) with the measured decay rates", 55,
  "about 0.5", lambda: FY(FSER("fig_alloc", "b", "prop2a"), 1))
C("S6D-27", SD, "and from about 55% to 95% for Proposition refprop:alloc(a) with the measured decay rates", 95,
  "about 0.5", lambda: FY(FSER("fig_alloc", "b", "prop2a"), 16))
C("S6D-28", SD, "shows the uplink share of the summed hop divergence versus rho", "Fig. 6(b) equals the rho sweep at a summed divergence of 0.1",
  "true", lambda: all(abs(FY(FSER("fig_alloc", "b", "greedy"), r) - 100 * K(f"offline.rho_sweep/{r}/0.1/up_share"))
                      < 1e-9 and abs(FY(FSER("fig_alloc", "b", "prop2a"), r)
                                     - 100 * K(f"offline.rho_sweep/{r}/0.1/predicted_share")) < 1e-9
                      for r in (1, 2, 4, 8, 16)))
C("F6-1", "Fig. 6", "(a) Bit widths per layer at 16,000 bits per token and layer", 16000, "about 50",
  lambda: max(COND("olmoe", n)["bits"] for n in ("mir-P-a16k-ef", "mir-P-a16k-r4-ef")))

# ------------------------------------------------------------------------------------------------ Table V
T5 = "Table V"
C("T5-1", T5, "Gap widening for rho=4 (bits) & 0.88 & 1.25 & 1.38 & 1.6", 0.88, "round 2",
  lambda: -K("offline.prop2a_shares/mir-P-a16k|mir-P-a16k-r4-ef/gap_shift_bits"))
C("T5-2", T5, "Gap widening for rho=4 (bits) & 0.88 & 1.25 & 1.38 & 1.6", 1.25, "round 2",
  lambda: -K("offline.prop2a_shares/mir-P-a18k|mir-P-a18k-r4-ef/gap_shift_bits"))
C("T5-3", T5, "Gap widening for rho=4 (bits) & 0.88 & 1.25 & 1.38 & 1.6", 1.38, "round 2",
  lambda: -K("offline.prop2a_shares/mir-P-a20k-ef|mir-P-a20k-r4-ef/gap_shift_bits"))
C("T5-4", T5, "Gap widening for rho=4 (bits) & 0.88 & 1.25 & 1.38 & 1.6", 1.6, "round 1",
  lambda: 2 / K("olmoe.beta.PH/median"))
SAV = lambda n: [r["saving"] for r in K("offline.prop2c_table") if r["name"] == n][0]  # noqa: E731
C("T5-5", T5, "Saving against uniform (bits) & 0.14 & 0.25 & 0.29 & 0.43", 0.14, "round 2", lambda: SAV("mir-P-a16k"))
C("T5-6", T5, "Saving against uniform (bits) & 0.14 & 0.25 & 0.29 & 0.43", 0.25, "round 2", lambda: SAV("mir-P-a18k"))
C("T5-7", T5, "Saving against uniform (bits) & 0.14 & 0.25 & 0.29 & 0.43", 0.29, "round 2",
  lambda: SAV("mir-P-a20k-ef"))
C("T5-8", T5, "Saving against uniform (bits) & 0.14 & 0.25 & 0.29 & 0.43", 0.43, "round 2",
  lambda: K("offline.prop2c_prediction_bits"))
C("T5-9", T5, "Bits per token and layer & 16,000 & 18,000 & 20,000 & Predicted", [16000, 18000, 20000], "eq",
  lambda: [round(COND("olmoe", n)["bits"], -3) for n in ("mir-P-a16k", "mir-P-a18k", "mir-P-a20k-ef")])
C("T5-10", T5, "Gap to the optimum of (P1) & 0 & 0 & 0", "greedy equals the optimum at every visited point", "true",
  lambda: abs(K("offline.greedy_vs_dp/max_gap")) <= 1e-12)
for t, eq, r16, s in (("0.05", 130426, 123880, 5.0), ("0.1", 109807, 105574, 3.9), ("0.2", 100366, 94187, 6.2)):
    C(f"T5-eq-{t}", T5, "Airtime, equal-rate allocation & 130,426 & 109,807 & 100,366", eq, "round 0",
      lambda t=t: K(f"olmoe.table2/{t}/equal"))
    C(f"T5-r16-{t}", T5, "Airtime, allocation for rho=16 & 123,880 & 105,574 & 94,187", r16, "round 0",
      lambda t=t: K(f"olmoe.table2/{t}/rho16"))
    C(f"T5-sv-{t}", T5, "Airtime saving & bm5.0% & bm3.9% & bm6.2%", s, "round 1",
      lambda t=t: 100 * (1 - K(f"olmoe.table2/{t}/rho16") / K(f"olmoe.table2/{t}/equal")))
SE = "Section VI-C (Table V)"
C("S6E-1", SE, "the gap between the bit widths of the two links widens by 0.88 to 1.38 bits", 0.88, "round 2",
  lambda: -K("offline.prop2a_shares/mir-P-a16k|mir-P-a16k-r4-ef/gap_shift_bits"))
C("S6E-2", SE, "the gap between the bit widths of the two links widens by 0.88 to 1.38 bits", 1.38, "round 2",
  lambda: -K("offline.prop2a_shares/mir-P-a20k-ef|mir-P-a20k-r4-ef/gap_shift_bits"))
C("S6E-3", SE, "and approaches the 1.6 bits of Proposition refprop:alloc(b)", 1.6, "round 1",
  lambda: 2 / K("olmoe.beta.PH/median"))
C("S6E-4", SE, "the allocation for rho=1 saves from 0.14 to 0.29 bits per entry and hop", 0.14, "round 2",
  lambda: SAV("mir-P-a16k"))
C("S6E-5", SE, "the allocation for rho=1 saves from 0.14 to 0.29 bits per entry and hop", 0.29, "round 2",
  lambda: SAV("mir-P-a20k-ef"))
C("S6E-6", SE, "and approaches the 0.43 bits of Proposition refprop:alloc(c)", 0.43, "round 2",
  lambda: K("offline.prop2c_prediction_bits"))
C("S6E-7", SE, "every visited point between 8,000 and 20,000 bits per token and layer attains the optimum",
  "largest relative gap at most 1e-12", "true",
  lambda: abs(K("offline.greedy_vs_dp/max_gap")) <= 1e-12 and K("offline.greedy_vs_dp/n_points") > 0)
C("S6E-8", SE, "the allocation for rho=16 needs 5.0%, 3.9%, and 6.2% less airtime", [5.0, 3.9, 6.2], "eq",
  lambda: [round(100 * K(f"olmoe.table2/{t}/saving"), 1) for t in ("0.05", "0.1", "0.2")])

# ------------------------------------------------------------------------------------------------ section VI-D, erasures
SF = "Section VI-D"
C("S6F-1", SF, "We take p of 0.1%, 1%, 5%, and 10% and p_rm b of 1% and 10%, i.e., six settings",
  [[0.001, 0.01, 0.05, 0.1, 0.01, 0.1], 6], "eq",
  lambda: [sorted(E1P("olmoe")[:4]) + sorted(E1P("olmoe")[4:]), len(E1P("granite"))])
C("S6F-2", SF, "use 16,001, 16,176, and 21,168 bits per token and layer for OLMoE", [16001, 16176, 21168], "eq",
  lambda: [round(K(f"erasure.olmoe/bits/{c}")) for c in ("mir-P-a16k-ef", "mem-P-a16k-ef", "mem-G5-5")])
C("S6F-3", SF, "and 10,512, 13,664, and 18,992 for Granite", [10512, 13664, 18992], "eq",
  lambda: [round(K(f"erasure.granite/bits/{c}")) for c in ("mir-P-a14k-ef", "mem-P-a18k-ef", "mem-G6-6")])
C("S6F-4", SF, "All schemes keep their bits and see the same erasures", "bits unchanged under erasures", "true",
  lambda: K("erasure.olmoe/bits_equal_under_erasures") == 1 and K("erasure.granite/bits_equal_under_erasures") == 1)
C("S6F-5", SF, "TokDelta lowers the answer divergence of memoryless, all components by about 49% to 74%", 49,
  "about 0.5", lambda: min(ERED("olmoe", "mir-P-a16k-ef", "mem-P-a16k-ef")))
C("S6F-6", SF, "TokDelta lowers the answer divergence of memoryless, all components by about 49% to 74%", 74,
  "about 0.5", lambda: max(ERED("olmoe", "mir-P-a16k-ef", "mem-P-a16k-ef")))
C("S6F-7", SF, "and that of group int by about 12% to 73%", 12, "about 0.5",
  lambda: min(ERED("olmoe", "mir-P-a16k-ef", "mem-G5-5")))
C("S6F-8", SF, "and that of group int by about 12% to 73%", 73, "about 0.5",
  lambda: max(ERED("olmoe", "mir-P-a16k-ef", "mem-G5-5")))
C("S6F-9", SF, "the two reductions are about 58% to 85% and 60% to 96%", 58, "about 0.5",
  lambda: min(ERED("granite", "mir-P-a14k-ef", "mem-P-a18k-ef")))
C("S6F-10", SF, "the two reductions are about 58% to 85% and 60% to 96%", 85, "about 0.6",
  lambda: max(ERED("granite", "mir-P-a14k-ef", "mem-P-a18k-ef")))
C("S6F-11", SF, "the two reductions are about 58% to 85% and 60% to 96%", 60, "about 0.5",
  lambda: min(ERED("granite", "mir-P-a14k-ef", "mem-G6-6")))
C("S6F-12", SF, "the two reductions are about 58% to 85% and 60% to 96%", 96, "about 0.5",
  lambda: max(ERED("granite", "mir-P-a14k-ef", "mem-G6-6")))
C("S6F-13", SF, "use 16,001, 16,176, and 21,168 bits per token and layer for OLMoE",
  "the erasure configurations of TokDelta and group int are the operating points", "true",
  lambda: OP("olmoe", "TokDelta") == "mir-P-a16k-ef" and OP("olmoe", "group int (memoryless)") == "mem-G5-5"
  and OP("granite", "TokDelta") == "mir-P-a14k-ef" and OP("granite", "group int (memoryless)") == "mem-G6-6")

# ------------------------------------------------------------------------------------------------ section VI-D, latency
SG = "Section VI-D (latency)"
C("S6G-1", SG, "(b) Users at 10 tokens per second", 10.0, "eq", lambda: SIG(RI.system_numbers, "nu"))
C("S6G-2", SG, "with equal rates at 10 dB, TokDelta shortens the prefill", "Fig. 8 at 10 dB equals the system numbers", "true",
  lambda: all(abs(SYS(k, EQ, p) - K(f"sys.{f}/{v}")) < 1e-9 and abs(SYS(k, R4, p) - K(f"sys.rho4/{f}/{v}")) < 1e-9
              for k, f in (("fp16", "fp16"), ("uponly", "uplink only"), ("group", "group int (memoryless)"),
                           ("TokDelta", "TokDelta")) for p, v in (("a", "prefill_s"), ("b", "users"))))
C("S6G-3", SG, "For group int, this configuration uses 5 bits per entry on both links",
  ["mem-G5-5", "mem-G5-5", "mem-G5-5"], "eq",
  lambda: [K("sys.group int (memoryless)/config"), SELGI(1), SELGI(4)])
C("S6G-4", SG, "it is the allocation for equal rates or for rho=4 with 16,001 bits per token and layer",
  ["mir-P-a16k-ef", "mir-P-a16k-r4-ef", 16001, 16001], "eq",
  lambda: [SELFAM("TokDelta"), SELFAM("TokDelta (rho 4)"), round(COND("olmoe", "mir-P-a16k-ef")["bits"]),
           round(K("sys.rho4/TokDelta/bits_up_layer") + K("sys.rho4/TokDelta/bits_dn_layer"))])
C("S6G-5", SG, "TokDelta shortens the prefill from about 8 s in fp16, 6 s with uplink only, and 2.6 s with group int "
  "to about 2.1 s", 8, "about 0.2", lambda: SYS("fp16", EQ))
C("S6G-6", SG, "TokDelta shortens the prefill from about 8 s in fp16, 6 s with uplink only, and 2.6 s with group int "
  "to about 2.1 s", 6, "about 0.1", lambda: SYS("uponly", EQ))
C("S6G-7", SG, "TokDelta shortens the prefill from about 8 s in fp16, 6 s with uplink only, and 2.6 s with group int "
  "to about 2.1 s", 2.6, "round 1", lambda: SYS("group", EQ))
C("S6G-8", SG, "TokDelta shortens the prefill from about 8 s in fp16, 6 s with uplink only, and 2.6 s with group int "
  "to about 2.1 s", 2.1, "about 0.05", lambda: SYS("TokDelta", EQ))
C("S6G-9", SG, "i.e., by about 74% against fp16 and 20% against group int", 74, "about 0.5",
  lambda: 100 * SAVE1("fp16"))
C("S6G-10", SG, "i.e., by about 74% against fp16 and 20% against group int", 20, "about 0.5",
  lambda: 100 * SAVE1("group int (memoryless)"))
C("S6G-11", SG, "it shortens the prefill from about 19 s in fp16, 12 s with uplink only, and 6 s with group int to "
  "about 4 s", 19, "about 0.5", lambda: SYS("fp16", R4))
C("S6G-12", SG, "it shortens the prefill from about 19 s in fp16, 12 s with uplink only, and 6 s with group int to "
  "about 4 s", 12, "about 0.1", lambda: SYS("uponly", R4))
C("S6G-13", SG, "it shortens the prefill from about 19 s in fp16, 12 s with uplink only, and 6 s with group int to "
  "about 4 s", 6, "about 0.4", lambda: SYS("group", R4))
C("S6G-14", SG, "it shortens the prefill from about 19 s in fp16, 12 s with uplink only, and 6 s with group int to "
  "about 4 s", 4, "about 0.35", lambda: SYS("TokDelta", R4))
C("S6G-15", SG, "i.e., by about one third against group int", 100 / 3, "about 1",
  lambda: 100 * SAVE4("group int (memoryless)"))
C("S6G-16", SG, "the airtime takes about 91% of the prefill of TokDelta and 99% of that of fp16", 91, "about 0.5",
  lambda: 100 * SHARE_EQ("TokDelta"))
C("S6G-17", SG, "the airtime takes about 91% of the prefill of TokDelta and 99% of that of fp16", 99, "about 0.5",
  lambda: 100 * SHARE_EQ("fp16"))
C("S6G-18", SG, "the airtime takes about 91% of the prefill of TokDelta and 99% of that of fp16", [91, 99], "eq",
  lambda: [round(100 * K("sys.airtime_share/TokDelta")), round(100 * K("sys.airtime_share/fp16"))])
C("S6G-19", SG, "TokDelta sends about 41% fewer uplink bits than group int", 41, "about 0.5",
  lambda: 100 * K("sys.rho4_derived/uplink_bits_saving_vs_group_int"))
C("S6G-20", SG, "TokDelta supports about 27 users, against about 7, 9, and 20 with fp16, uplink only, and group int",
  27, "about 0.5", lambda: SYS("TokDelta", EQ, "b"))
C("S6G-21", SG, "TokDelta supports about 27 users, against about 7, 9, and 20 with fp16, uplink only, and group int",
  7, "about 0.5", lambda: SYS("fp16", EQ, "b"))
C("S6G-22", SG, "TokDelta supports about 27 users, against about 7, 9, and 20 with fp16, uplink only, and group int",
  9, "about 0.5", lambda: SYS("uponly", EQ, "b"))
C("S6G-23", SG, "TokDelta supports about 27 users, against about 7, 9, and 20 with fp16, uplink only, and group int",
  20, "about 0.5", lambda: SYS("group", EQ, "b"))
C("S6G-24", SG, "TokDelta supports about 4.1 times as many users as fp16 at every SNR", 4.1, "about 0.05",
  lambda: min(URATIO_FIG(EQ)))
C("S6G-25", SG, "TokDelta supports about 4.1 times as many users as fp16 at every SNR", 4.1, "about 0.05",
  lambda: max(URATIO_FIG(EQ)))
C("S6G-26", SG, "and about 4.7 times as many for rho=4", 4.7, "about 0.05", lambda: min(URATIO_R4()))
C("S6G-27", SG, "and about 4.7 times as many for rho=4", 4.7, "about 0.05", lambda: max(URATIO_R4()))
C("S6G-28", SG, "and its saving against fp16 and group int grows when the uplink is slower",
  "prefill saving and user ratio against fp16 and group int grow from rho=1 to rho=4", "true", lambda: GROWS())

# ------------------------------------------------------------------------------------------------ conclusion
K_ = "Section VII"
C("K1", K_, "reached an answer divergence of 0.1 with 17.2% and 20.1% fewer bits than the strongest baseline", 17.2,
  "round 1", lambda: K("outlier.olmoe/saving_pct"))
C("K2", K_, "reached an answer divergence of 0.1 with 17.2% and 20.1% fewer bits than the strongest baseline", 20.1,
  "round 1", lambda: K("outlier.granite/saving_pct"))
C("K3", K_, "it shortened the prefill of a 512-token prompt by about 20% to 74% against the baselines", 20,
  "about 0.5", lambda: 100 * min(SAVES1()))
C("K4", K_, "it shortened the prefill of a 512-token prompt by about 20% to 74% against the baselines", 74,
  "about 0.5", lambda: 100 * max(SAVES1()))
C("K5", K_, "lowered the answer divergence of a memoryless split by about 49% to 85%", 49, "about 0.5",
  lambda: K("erasure.both/min_pct"))
C("K6", K_, "lowered the answer divergence of a memoryless split by about 49% to 85%", 85, "about 0.6",
  lambda: K("erasure.both/max_pct"))


# ------------------------------------------------------------------------------------------------ runner
def judge(rule, printed, v):
    kind, _, arg = rule.partition(" ")
    if kind == "round":
        return abs(v - printed) <= 0.5 * 10 ** (-int(arg)) * (1 + 1e-9)
    if kind == "about":
        return abs(v - printed) <= float(arg) * (1 + 1e-9)
    if kind == "eq":
        return v == printed
    if kind == "true":
        return bool(v)
    if kind == "lt":
        return v < printed
    if kind == "le":
        return v <= printed * (1 + 1e-12)
    if kind == "gt":
        return v > printed
    if kind == "ge":
        return v >= printed * (1 - 1e-12)
    raise ValueError(rule)


def plain(v):
    if isinstance(v, (np.floating, np.integer, np.bool_)):
        return v.item()
    if isinstance(v, (list, tuple)):
        return [plain(x) for x in v]
    if isinstance(v, set):
        return sorted(plain(x) for x in v)
    return v


def run():
    out = []
    for it in ITEMS:
        try:
            v = plain(it["fn"]())
            ok = judge(it["rule"], it["printed"], v)
            st = "PASS" if ok else "FAIL"
        except Exception as e:  # noqa: BLE001
            v, st = f"{type(e).__name__}: {e}", "ERROR"
        out.append(dict(id=it["id"], loc=it["loc"], where=it["where"], printed=it["printed"], rule=it["rule"],
                        value=v, status=st))
    return out


def fmt(v):
    if isinstance(v, float):
        return f"{v:.6g}"
    s = str(v)
    return s if len(s) < 120 else s[:117] + "..."


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    res = run()
    for r in res:
        print(f"{r['status']:5s} {r['id']:16s} {r['loc']:26s} printed={fmt(r['printed'])} value={fmt(r['value'])} "
              f"rule={r['rule']}")
    cnt = {s: sum(r["status"] == s for r in res) for s in ("PASS", "FAIL", "ERROR")}
    print(f"SUMMARY PASS={cnt['PASS']} FAIL={cnt['FAIL']} ERROR={cnt['ERROR']} total={len(res)}")
    if a.out:
        with open(a.out, "w") as fh:
            json.dump(dict(summary=cnt, total=len(res), results=res), fh, indent=1, default=str)
    return 1 if cnt["FAIL"] or cnt["ERROR"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
