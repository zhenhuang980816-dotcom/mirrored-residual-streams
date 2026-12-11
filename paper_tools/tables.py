# Token Communication Scheme Based on Mirrored Residual Streams for Wireless Distributed Mixture-of-Experts Inference
# Author: Huang Zhen
# Last modified: 2026-12-11
"""Rows of Tables I, II, IV and V of the paper, printed from the recomputed numbers (paper_results/derived/).

    python -m paper_tools.tables

Table III lists measured checks; paper_numbers.py recomputes its entries (T3-*).
"""
from .paper_common import B01, CH, COND, HOP4, K, KLSPEAR, OP


def n0(v):
    return f"{v:,.0f}"


def pct(v):
    return "0" if abs(v) < 0.05 else f"{v:+.1f}%"


def table1():
    rows = [("fp16", "fp16"), ("Uplink only", "uplink only"), ("Group int", "group int (memoryless)"),
            ("  + rotation", "memoryless + rotation, uniform"), ("  + allocation", "memoryless + allocation"),
            ("  + prediction", "memoryless + prediction + allocation"),
            ("  + feedback (all components)", "memoryless + prediction + allocation + feedback"),
            ("  + fp16 outliers", None), None, ("Group int", "mirror, group int"),
            ("  + rotation", "mirror + rotation, uniform"), ("  + allocation", "mirror + allocation"),
            ("  + prediction", "TokDelta without feedback"), ("  + feedback (TokDelta)", "TokDelta")]
    print("Table I: bits per token and layer at an answer divergence of 0.1 (B_0.1) and change against group int")
    print(f"{'Scheme':32s} {'OLMoE':>9s} {'Change':>9s} {'Granite':>9s} {'Change':>9s}")
    print("Memoryless split")
    for r in rows:
        if r is None:
            print("Mirrored split")
            continue
        lab, fam = r
        cells = []
        for m in ("olmoe", "granite"):
            b = K(f"outlier.{m}/B01_outlier") if fam is None else B01(m, fam)
            cells += [n0(b), pct(CH(m, b))]
        print(f"{lab:32s} {cells[0]:>9s} {cells[1]:>9s} {cells[2]:>9s} {cells[3]:>9s}")


def table2():
    print("\nTable II: bits per token and layer at three answer divergences")
    ts = ("0.05", "0.1", "0.2")
    for lab, key in (("Group int", "group_int"), ("TokDelta", "TokDelta")):
        print(f"{lab:16s} " + " ".join(f"{n0(K(f'thresholds.{m}/B{t}/{key}')):>8s}" for m in ("olmoe", "granite")
                                         for t in ts))
    print(f"{'Saving':16s} " + " ".join(f"{K(f'thresholds.{m}/saving_{t}_pct'):7.1f}%" for m in ("olmoe", "granite")
                                         for t in ts))
    for m in ("olmoe", "granite"):
        e = COND(m, OP(m, "TokDelta"))
        print(f"Accuracy change {m}: {e['dbar']:.2f}% at {n0(e['bits'])} bits")


def table4():
    print("\nTable IV: hop table of OLMoE and fits of the hop-wise KL model")
    h = HOP4().values()
    print(f"Single-hop divergence at 4 bits: smallest {min(h):.3g}, largest {max(h):.3g}")
    print(f"Decay rate: smallest {K('olmoe.beta.PH/min'):.2f}, median {K('olmoe.beta.PH/median'):.2f}, "
          f"largest {K('olmoe.beta.PH/max'):.2f}")
    for m in ("olmoe", "granite"):
        f = K(f"{m}.klfit")
        print(f"{m}, {f['n']}: c0 {f['c0']:.2f}, slope {f['slope']:.2f}, R2 {f['r2']:.3f}, Spearman {KLSPEAR(m):.2f}")
    f = K("offline.feedback_vs_line")
    print(f"OLMoE with feedback, {f['n_feedback']}: slope {f['slope']:.2f}, R2 {f['r2']:.3f}, "
          f"Spearman {f['spearman']:.2f}")
    print(f"Hop order across sources: Spearman at least {K('offline.source_consistency/spearman_min'):.2f}")
    r = f["ratio"]["mirror:0.5-1"]
    print(f"Divergence ratio with feedback: {r[0]:.2f} to {r[1]:.2f}")


def table5():
    print("\nTable V: validation of the bit allocation for OLMoE")
    pairs = ("mir-P-a16k|mir-P-a16k-r4-ef", "mir-P-a18k|mir-P-a18k-r4-ef", "mir-P-a20k-ef|mir-P-a20k-r4-ef")
    print("Gap widening for rho=4 (bits): " + ", ".join(f"{-K(f'offline.prop2a_shares/{p}/gap_shift_bits'):.2f}"
                                                         for p in pairs)
          + f"; predicted {2 / K('olmoe.beta.PH/median'):.1f}")
    sav = {r["name"]: r["saving"] for r in K("offline.prop2c_table")}
    print("Saving against uniform (bits): " + ", ".join(f"{sav[n]:.2f}" for n in ("mir-P-a16k", "mir-P-a18k",
                                                                                  "mir-P-a20k-ef"))
          + f"; predicted {K('offline.prop2c_prediction_bits'):.2f}")
    print(f"Gap to the optimum of (P1): largest relative gap {K('offline.greedy_vs_dp/max_gap'):.1e}")
    for t in ("0.05", "0.1", "0.2"):
        e = K(f"olmoe.table2/{t}")
        print(f"Answer divergence {t}: airtime equal-rate {n0(e['equal'])}, rho=16 {n0(e['rho16'])}, "
              f"saving {100 * e['saving']:.1f}%")


def main():
    table1()
    table2()
    table4()
    table5()


if __name__ == "__main__":
    main()
