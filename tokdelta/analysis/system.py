# Token Communication Scheme Based on Mirrored Residual Streams for Wireless Distributed Mixture-of-Experts Inference
# Author: Huang Zhen
# Last modified: 2026-12-11
"""Per-token latency, prompt latency and user capacity of the attention-expert split (numpy only), Section II.

Link model: each hop pays an access latency t_a (scheduling and processing, the same for every scheme) plus the airtime
bits / R with R = W log2(1 + SNR) (bit/s). Compute times are the V100 measurements of timing/layers.json (CUDA graph):
  device, decode:  attention 205.9 us per layer (batch 1, 512 cached positions)
  edge, decode:    router 32.1 us, 8 experts x 26.4 us per layer
  prefill (512 tokens): attention 621.9 us, router 83.7 us, experts 64 x 46.4 us per layer (64 tokens per expert on
                   average)
The coding times (quantizers and predictors) come from timing/coding.json (code_times).
Decoding latency per token (sequential layers):
  T = sum_l [t_dev + b_u,l / R_u + t_a + t_edge + b_d,l / R_d + t_a]
Prompt latency for N tokens (one pass per layer, all tokens of the prompt in one message batch):
  T_p = sum_l [t_dev(N) + N b_u,l / R_u + t_a + t_edge(N) + N b_d,l / R_d + t_a]
User capacity on a shared TDD carrier (every user decodes r tokens per second):
  K = 1 / (r sum_l (b_u,l / R_u + b_d,l / R_d))
Side bits (routing 176 bits per layer for the memoryless split, 16 bits per token for the mirrored split) are on the
uplink.
"""
import numpy as np

T_ATT, T_ROUTER, T_EXP1, N_ACT = 205.9e-6, 32.1e-6, 26.4e-6, 8
P_ATT, P_ROUTER, P_EXP = 621.9e-6, 83.7e-6, 64 * 46.4e-6


def rate(W, snr_db):
    return W * np.log2(1 + 10 ** (np.asarray(snr_db, float) / 10))


def decode_latency(bu, bd, Ru, Rd, t_code, ta=0.5e-3):
    """bu, bd: per-layer uplink and downlink bits (side bits included in bu). t_code: coding time per layer at each
    end (s)."""
    L = len(bu)
    dev = T_ATT + t_code
    edge = T_ROUTER + N_ACT * T_EXP1 + t_code
    return sum(dev + bu[l] / Ru + ta + edge + bd[l] / Rd + ta for l in range(L))


def prompt_latency(bu, bd, Ru, Rd, t_code, n=512, ta=0.5e-3):
    L = len(bu)
    return sum(P_ATT + t_code + n * bu[l] / Ru + ta + P_ROUTER + P_EXP + t_code + n * bd[l] / Rd + ta
               for l in range(L))


def code_times(timing, scheme):
    """Coding time per layer at each end (decode n = 1, prefill n = 512) from timing/coding.json (CUDA graph, us):
    fp16 none; uplink only one group quantizer; group int two group quantizers (send and receive); TokDelta two rotated
    quantizers and both predictors at each end, all on the critical path."""
    g = lambda k: timing[k]["graph"] * 1e-6  # noqa: E731
    if scheme == "fp16":
        return 0.0, 0.0
    if scheme == "uplink only":
        return g("quant_G4_n1"), g("quant_G4_n512")
    if scheme == "group int":
        return 2 * g("quant_G4_n1"), 2 * g("quant_G4_n512")
    if scheme == "TokDelta":
        return (2 * g("quant_H4_n1") + g("pred_up_n1") + g("pred_dn_n1"),
                2 * g("quant_H4_n512") + g("pred_up_n512") + g("pred_dn_n512"))
    raise ValueError(scheme)


def capacity(bu, bd, Ru, Rd, r=10.0):
    return 1.0 / (r * (sum(bu) / Ru + sum(bd) / Rd))


def per_layer_bits(spec, d, side_per_layer):
    """(uplink bits per layer list incl. side bits, downlink bits per layer list) of a spec."""
    def mb(b):
        if isinstance(b, str):
            b = int(b.lstrip("PGHX"))
        return 16 * d if b >= 16 else d * b + (d // 128) * 16
    bu = [mb(b) + side_per_layer for b in spec["bu"]]
    bd = [mb(b) for b in spec["bd"]]
    return bu, bd
