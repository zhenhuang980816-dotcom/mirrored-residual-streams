# Token Communication Scheme Based on Mirrored Residual Streams for Wireless Distributed Mixture-of-Experts Inference
# Author: Huang Zhen
# Last modified: 2026-12-11
"""Result figures of the paper (Figs. 3 to 8), drawn from the values of figure_data.py.

    python -m paper_tools.figures [--out figures] [--data] [--from paper_results/derived/figure_data.json]

Output: per panel a PDF (fonts embedded as TrueType) and an EPS (600 dpi), the shared legend strips of Figs. 3, 7 and
8, PNG previews in preview/, and figdata.json (plotted values, style and layout of every panel). With --data, only
figdata.json is written (no drawing). The font is Times New Roman: set TOKDELTA_FONT to the path of its .ttf file if
matplotlib does not find it.

Style: Times New Roman text, STIX mathematics, axis labels 8 pt, tick labels 7 pt, legends 6.5 pt with a #808080 frame
of 0.5 pt on white; ticks inward on all four sides; grid #d9d9d9; lines 1.0, markers 3.0, marker edges 0.7. Schemes
(Okabe-Ito, the same colour, marker and line style in every figure): TokDelta #D55E00 filled circle; Memoryless, all
components #0072B2 square, Group int #009E73 up triangle, Uplink only #E69F00 diamond, Per-channel int #CC79A7 down
triangle, fp16 #882255 P, all hollow. Figs. 7 and 8 use the dashed line for the second condition (burst erasures, an
uplink four times slower). Every panel file is 1.70 x 1.55 in with the axes box 1.22 x 1.17 in at fixed margins; the
shared legend strips are 3.487 in wide (the column width of the IEEE journal template).
"""
import argparse
import json
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.cbook import STEP_LOOKUP_MAP  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.text import Text  # noqa: E402
from matplotlib.ticker import (FixedFormatter, FixedLocator, LogFormatterSciNotation, NullFormatter,  # noqa: E402
                               NullLocator)

from . import figure_data as FDM  # noqa: E402

FONT = os.environ.get("TOKDELTA_FONT", "")
OUT = "figures"

# ---------------------------------------------------------------------------------------------- geometry
W, H = 1.70, 1.55                          # panel file (in)
ML, MB, MR, MT = 0.42, 0.33, 0.06, 0.05    # fixed margins (in)
AXW, AXH = W - ML - MR, H - MB - MT        # axes box 1.22 x 1.17 in
DPI = 100                                  # canvas dpi of the layout tests
W2 = 252 / 72.27                           # legend strip = \columnwidth (252 pt = 3.4869 in); panels at 0, W2 - W
LEG_CX = (ML + (W2 - W + ML + AXW)) / 2.0 / W2   # centre of the two axes areas, fraction of the strip width
LEG_EDGE = 0.02                            # least clearance (in) of the legend box from the strip edges

# ---------------------------------------------------------------------------------------------- style
LW, MS, MEW = 1.0, 3.0, 0.7
DASH = (0, (4, 2))
LEGEND_KW = dict(fontsize=6.5, title_fontsize=6.5, frameon=True, framealpha=1.0, facecolor="white", edgecolor="#808080",
                 fancybox=False, handlelength=1.5, handletextpad=.4, columnspacing=.8, labelspacing=.2, borderpad=.3,
                 borderaxespad=.3)
LEG_FRAME_LW = 0.5
REF = dict(color="#7F7F7F", lw=0.8, ls=":", zorder=1.5)    # reference lines (dotted), below the curves
# key: label, colour, marker, line style, filled, zorder
STY = {
    # schemes (Figs. 3, 7, 8), legend order
    "TokDelta": ("TokDelta", "#D55E00", "o", "-", True, 4),
    "memall": ("Memoryless, all components", "#0072B2", "s", "-", False, 3),
    "group": ("Group int", "#009E73", "^", "-", False, 3),
    "uponly": ("Uplink only", "#E69F00", "D", "-", False, 2),
    "perch": ("Per-channel int", "#CC79A7", "v", "-", False, 2),
    "fp16": ("fp16", "#882255", "P", "-", False, 2),
    # categories (Figs. 4 to 6)
    "att_inc": ("Attention increment", "#7F7F7F", "x", "-", False, 2),
    "up_inn": ("Uplink innovation", "#0072B2", "s", "-", False, 3),
    "dn_inn": ("Downlink innovation", "#009E73", "^", "-", False, 3),
    "inc": ("Increment", "#7F7F7F", "x", "-", False, 2),
    "inn": ("Innovation", "#009E73", "^", "-", False, 3),
    "rot": ("Rotated innovation", "#E69F00", "D", "-", False, 3),
    "up1": ("Up 1", "#0072B2", "o", "-", False, 3),
    "up9": ("Up 9", "#0072B2", "s", "-", False, 3),
    "up15": ("Up 15", "#0072B2", "^", "-", False, 3),
    "dn2": ("Down 2", "#009E73", "o", DASH, False, 3),
    "dn9": ("Down 9", "#009E73", "s", DASH, False, 3),
    "dn16": ("Down 16", "#009E73", "^", DASH, False, 3),
    "c_mem": ("Memoryless", "#0072B2", "s", "None", False, 3),
    "c_mir": ("Mirrored", "#E69F00", "D", "None", False, 3),
    "c_pred": ("With prediction", "#CC79A7", "v", "None", False, 3),
    "fit": ("Fit", "black", "None", "-", False, 4),
    "up_r1": (r"Uplink, $\rho=1$", "#0072B2", "None", "-", False, 3),
    "up_r4": (r"Uplink, $\rho=4$", "#0072B2", "None", DASH, False, 3),
    "dn_r1": (r"Downlink, $\rho=1$", "#009E73", "None", "-", False, 3),
    "dn_r4": (r"Downlink, $\rho=4$", "#009E73", "None", DASH, False, 3),
    "prop2a": ("Proposition 2(a)", "black", "None", DASH, False, 3),
    "greedy": ("Greedy allocation", "#D55E00", "o", "-", True, 4),
}
FAM_KEY = {"fp16": "fp16", "uplink only": "uponly", "per-channel int": "perch", "group int (memoryless)": "group",
           "memoryless + prediction + allocation + feedback": "memall", "TokDelta": "TokDelta"}
SCHEME_ORDER = ("TokDelta", "memall", "group", "uponly", "perch", "fp16")
LOCS = ("lower left", "lower right", "upper right", "upper left", "center right", "center left", "lower center",
        "upper center")


def setup():
    """Times New Roman from the file TOKDELTA_FONT if given (e.g. a Times New Roman .ttf), else the first installed
    font of the serif list."""
    if FONT:
        font_manager.fontManager.addfont(FONT)
        name = font_manager.FontProperties(fname=FONT).get_name()
    else:
        name = ["Times New Roman", "Liberation Serif", "Nimbus Roman", "DejaVu Serif"]
    plt.rcParams.update({
        "font.family": name, "mathtext.fontset": "stix",
        "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 6.5,
        "legend.title_fontsize": 6.5, "axes.linewidth": .6, "lines.linewidth": LW, "lines.markersize": MS,
        "lines.markeredgewidth": MEW, "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True,
        "ytick.right": True, "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.minor.size": 1.3,
        "ytick.minor.size": 1.3, "xtick.major.width": .6, "ytick.major.width": .6, "xtick.minor.width": .5,
        "ytick.minor.width": .5, "axes.grid": True, "grid.color": "#d9d9d9", "grid.linewidth": .5, "grid.alpha": 1.0,
        "axes.axisbelow": True, "axes.edgecolor": "black", "axes.labelcolor": "black", "xtick.color": "black",
        "ytick.color": "black", "axes.unicode_minus": True, "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 600,
        "savefig.bbox": None, "savefig.pad_inches": 0, "savefig.transparent": False, "figure.facecolor": "white",
        "savefig.facecolor": "none", "axes.facecolor": "white"})
    # savefig.facecolor "none": the page area outside the axes is not painted (no alpha, so EPS is unaffected), so the
    # panels set under the legend strip with a small overlap do not hide the bottom frame line of the strip.
    return name


def newfig():
    fig = plt.figure(figsize=(W, H), dpi=DPI)
    ax = fig.add_axes([ML / W, MB / H, AXW / W, AXH / H])
    ax.tick_params(which="both", direction="in", top=True, right=True, pad=2.0)
    ax.xaxis.labelpad = 2.0
    ax.yaxis.labelpad = 2.5
    return fig, ax


def _ms(mk):
    return MS * (0.9 if mk == "D" else 1.0)


def line(ax, x, y, key, ls=None, label=None, store=None, extra=None, nolegend=False):
    """draw one series in the style of key; ls overrides the line style (second condition), label=None keeps the
    style label; store: panel record that gets the plotted values"""
    lab, col, mk, ls0, filled, z = STY[key]
    lab = lab if label is None else label
    ln = ax.plot(x, y, color=col, ls=ls0 if ls is None else ls, lw=LW, marker=mk, ms=_ms(mk),
                 mfc=col if filled else "white", mec=col, mew=MEW, label="_nolegend_" if nolegend else lab, zorder=z,
                 clip_on=True)[0]
    if store is not None:
        rec = {"key": key, "label": lab, "color": col, "marker": mk, "linestyle": _ls_name(ls0 if ls is None else ls),
               "filled": filled, "x": np.asarray(x, float).tolist(), "y": np.asarray(y, float).tolist()}
        if extra:
            rec.update(extra)
        store.setdefault("series", []).append(rec)
    return ln


def _ls_name(ls):
    return {"-": "solid", "None": "none", "-.": "dash-dot", ":": "dotted"}.get(ls, "dashed (4, 2)") \
        if isinstance(ls, str) or ls == DASH else str(ls)


def proxy(key):
    lab, col, mk, ls, filled, _ = STY[key]
    return Line2D([], [], color=col, ls=ls, lw=LW, marker=mk, ms=_ms(mk), mfc=col if filled else "white", mec=col,
                  mew=MEW, label=lab)


def ref(ax, yv, store):
    ax.axhline(yv, **REF)
    store.setdefault("refs", []).append({"y": float(yv), "style": "dotted #7F7F7F 0.8"})


def logaxis(axis, ticks, labels=None, sci=False):
    """log scale with fixed major ticks (plain labels, or 10^n if sci) and unlabelled minor ticks"""
    ax_ = axis.axes
    (ax_.set_xscale if axis is ax_.xaxis else ax_.set_yscale)("log")
    axis.set_major_locator(FixedLocator(ticks))
    if sci:
        axis.set_major_formatter(LogFormatterSciNotation())
    else:
        axis.set_major_formatter(FixedFormatter(labels if labels is not None else [f"{t:g}" for t in ticks]))
    axis.set_minor_formatter(NullFormatter())


def linaxis(axis, ticks, fmt="{:g}"):
    axis.set_major_locator(FixedLocator(ticks))
    axis.set_major_formatter(FixedFormatter([fmt.format(t).replace("-", "−") for t in ticks]))
    axis.set_minor_locator(NullLocator())


# ---------------------------------------------------------------------------------------------- legend placement
def _overlap(fig, ax, bb):
    """True if the legend box bb (display px) comes within 2 px of a drawn segment (plus half its width, step lines
    with their steps, reference lines across the axes) or of a marker (plus half its size and edge width)"""
    px = fig.dpi / 72.0
    for ln in ax.lines:
        x, y = np.asarray(ln.get_xdata(), float), np.asarray(ln.get_ydata(), float)
        if len(x) == 0:
            continue
        tr = ln.get_transform()
        with np.errstate(all="ignore"):
            pts = tr.transform(np.column_stack([x, y]))
            ds = ln.get_drawstyle() or "default"
            path = tr.transform(np.asarray(STEP_LOOKUP_MAP[ds](x, y), float).T) if ds != "default" else pts
        if ln.get_linestyle() not in ("None", "none", " ", ""):
            m = 2.0 + ln.get_linewidth() * px / 2.0
            t = np.linspace(0.0, 1.0, 400)[:, None]
            for i in range(len(path) - 1):
                if not (np.all(np.isfinite(path[i])) and np.all(np.isfinite(path[i + 1]))):
                    continue
                s = path[i] + t * (path[i + 1] - path[i])
                if np.any((s[:, 0] >= bb.x0 - m) & (s[:, 0] <= bb.x1 + m) & (s[:, 1] >= bb.y0 - m) & (s[:, 1] <= bb.y1 + m)):
                    return True
        if ln.get_marker() not in (None, "None", "none", "", " "):
            m = 2.0 + (ln.get_markersize() / 2.0 + ln.get_markeredgewidth() / 2.0) * px
            ok = np.all(np.isfinite(pts), axis=1)
            p = pts[ok]
            if np.any((p[:, 0] >= bb.x0 - m) & (p[:, 0] <= bb.x1 + m) & (p[:, 1] >= bb.y0 - m) & (p[:, 1] <= bb.y1 + m)):
                return True
    return False


def _mk_legend(ax, handles, **kw):
    lg = ax.legend(handles=handles, **dict(LEGEND_KW, **kw))
    lg.get_frame().set_linewidth(LEG_FRAME_LW)
    return lg


def _try_positions(fig, ax, handles, locs, ncols):
    for nc in ncols:
        for loc in locs:
            lg = _mk_legend(ax, handles, loc=loc, ncol=nc)
            fig.canvas.draw()
            bb, axb = lg.get_window_extent(), ax.get_window_extent()
            inside = bb.x0 >= axb.x0 and bb.x1 <= axb.x1 and bb.y0 >= axb.y0 and bb.y1 <= axb.y1
            if inside and not _overlap(fig, ax, bb):
                return loc, nc, lg
            lg.remove()
    return None


def legend_inside(fig, ax, handles, prefer=None, ncols=(1, 2)):
    """first free position (preferred location first, then the order of LOCS; one column, then two); if none, extend the
    upper (then the lower) y limit in steps of 2% of the range (of the log range on a log axis) until one is free; the
    tick positions are fixed, so no tick moves"""
    locs = ([prefer] if prefer else []) + [lc for lc in LOCS if lc != prefer]
    y0, y1 = ax.get_ylim()
    r = _try_positions(fig, ax, handles, locs, ncols)
    if r is not None:
        return {"legend": f"inside, {r[0]}, {r[1]} column(s)", "ylim_changed": False, "ylim": [y0, y1]}
    log = ax.get_yscale() == "log"
    for k in range(1, 61):
        for side in ("upper", "lower"):
            if log:
                l0, l1 = np.log10(y0), np.log10(y1)
                d = 0.02 * k * (l1 - l0)
                lim = (y0, 10 ** (l1 + d)) if side == "upper" else (10 ** (l0 - d), y1)
            else:
                d = 0.02 * k * (y1 - y0)
                lim = (y0, y1 + d) if side == "upper" else (y0 - d, y1)
            ax.set_ylim(*lim)
            r = _try_positions(fig, ax, handles, locs, ncols)
            if r is not None:
                return {"legend": f"inside, {r[0]}, {r[1]} column(s)", "ylim_changed": True, "ylim_old": [y0, y1],
                        "ylim": [float(v) for v in lim], "headroom": f"{side} limit extended ({2 * k}% of the "
                                                                     f"{'log ' if log else ''}range)"}
    ax.set_ylim(y0, y1)
    return {"legend": "NO FREE POSITION", "ylim_changed": False, "ylim": [y0, y1]}


# ---------------------------------------------------------------------------------------------- audit, capture, save
def audit(fig, ax):
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    fb = fig.bbox
    a = {}
    tb = (ax.get_tightbbox(rend) if ax is not None else fig.get_tightbbox(rend).transformed(fig.dpi_scale_trans))
    a["overhang_in"] = {"left": round((fb.x0 - tb.x0) / fig.dpi, 4), "bottom": round((fb.y0 - tb.y0) / fig.dpi, 4),
                        "right": round((tb.x1 - fb.x1) / fig.dpi, 4), "top": round((tb.y1 - fb.y1) / fig.dpi, 4)}
    a["inside_canvas"] = all(v <= 1e-6 for v in a["overhang_in"].values())
    a["min_edge_margin_in"] = round(-max(a["overhang_in"].values()), 4)
    if ax is not None:
        a["axes_box_in"] = [round(v, 4) for v in (ax.get_position().x0 * W, ax.get_position().y0 * H,
                                                  ax.get_position().width * W, ax.get_position().height * H)]
    sizes = sorted({t.get_fontsize() for t in fig.findobj(Text) if t.get_visible() and t.get_text().strip()})
    a["font_sizes_pt"] = sizes
    a["texts"] = sorted({t.get_text() for t in fig.findobj(Text) if t.get_visible() and t.get_text().strip()})
    a["fig_in"] = [round(float(v), 4) for v in fig.get_size_inches()]
    return a


def save(fig, name):
    for ext in ("pdf", "eps"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), format=ext, dpi=600, bbox_inches=None, pad_inches=0)
    fig.savefig(os.path.join(OUT, "preview", f"{name}.png"), format="png", dpi=300, bbox_inches=None, pad_inches=0,
                facecolor="white")


def finish(figname, tag, fig, ax, rec, legend=None):
    """legend: None (shared strip) or dict(handles=..., prefer=..., ncols=...) for a legend inside the axes"""
    if legend is None:
        lay = {"legend": f"none (shared strip {figname}_legend)", "ylim_changed": False, "ylim": list(ax.get_ylim())}
    else:
        lay = legend_inside(fig, ax, legend["handles"], legend.get("prefer"), legend.get("ncols", (1, 2)))
    rec["xlim"] = [float(v) for v in ax.get_xlim()]
    rec["ylim"] = [float(v) for v in ax.get_ylim()]
    rec["xscale"], rec["yscale"] = ax.get_xscale(), ax.get_yscale()
    rec["xticks"] = [float(t) for t in ax.get_xticks() if rec["xlim"][0] <= t <= rec["xlim"][1]]
    rec["yticks"] = [float(t) for t in ax.get_yticks() if min(rec["ylim"]) <= t <= max(rec["ylim"])]
    rec["xlabel"], rec["ylabel"] = ax.get_xlabel(), ax.get_ylabel()
    rec["layout"] = dict(lay, audit=audit(fig, ax))
    save(fig, f"{figname}_{tag}")
    DATA.setdefault(figname, {}).setdefault("panels", {})[tag] = rec
    plt.close(fig)


STRIP_TOP, STRIP_BOTTOM = 0.01, 0.04   # white space (in) above and below the box; the panels overlap 0.026 in of it


def strip(figname, keys, cands):
    """legend strip W2 wide, box centred at LEG_CX; first candidate (ncol, description, handle order, extra kw) whose box
    keeps LEG_EDGE from both strip edges; file height = box height + STRIP_TOP + STRIP_BOTTOM (the bottom space leaves
    0.014 in visible above the panels, which overlap the strip by 0.026 in)"""
    fig = plt.figure(figsize=(W2, 0.6), dpi=DPI)
    hs = {k: proxy(k) for k in keys}
    tried = []
    for i, (nc, how, order, kw) in enumerate(cands):
        lg = fig.legend(handles=[hs[k] for k in order], loc="center", bbox_to_anchor=(LEG_CX, 0.5),
                        bbox_transform=fig.transFigure, ncol=nc, **dict(LEGEND_KW, borderaxespad=0.0, **kw))
        lg.get_frame().set_linewidth(LEG_FRAME_LW)
        fig.canvas.draw()
        bb = lg.get_window_extent()
        fits = bb.x0 / fig.dpi >= LEG_EDGE and bb.x1 / fig.dpi <= W2 - LEG_EDGE
        tried.append([how, round(bb.width / fig.dpi, 4)])
        if fits or i == len(cands) - 1:
            break
        lg.remove()
    plt.close(fig)
    lw_, lh = bb.width / DPI, bb.height / DPI
    h = round(lh + STRIP_TOP + STRIP_BOTTOM, 4)
    fig = plt.figure(figsize=(W2, h), dpi=DPI)
    lg = fig.legend(handles=[hs[k] for k in order], loc="center", bbox_to_anchor=(LEG_CX, (STRIP_BOTTOM + lh / 2) / h),
                    bbox_transform=fig.transFigure, ncol=nc, **dict(LEGEND_KW, borderaxespad=0.0, **kw))
    lg.get_frame().set_linewidth(LEG_FRAME_LW)
    fig.canvas.draw()
    bb = lg.get_window_extent()
    fb = fig.bbox
    a = audit(fig, None)
    save(fig, f"{figname}_legend")
    DATA.setdefault(figname, {})["legend"] = {
        "file_in": [W2, h], "legend_box_in": [round(lw_, 4), round(lh, 4)], "layout": f"{how}, {nc} column(s)",
        "box_bottom_top_space_in": [round(bb.y0 / fig.dpi, 4), round((fb.height - bb.y1) / fig.dpi, 4)],
        "entries": [STY[k][0] for k in keys], "box_centre_x_frac": round((bb.x0 + bb.x1) / 2 / fb.width, 4),
        "left_right_clearance_in": [round(bb.x0 / fig.dpi, 4), round((fb.width - bb.x1) / fig.dpi, 4)],
        "fits_edge_clearance": bool(fits), "tried": tried, "audit": a}
    plt.close(fig)


def rowmajor(keys, ncol):
    """matplotlib fills legends column by column; reorder so that the entries read row by row"""
    nrow = -(-len(keys) // ncol)
    grid = [keys[r * ncol:(r + 1) * ncol] for r in range(nrow)]
    return [grid[r][c] for c in range(ncol) for r in range(nrow) if c < len(grid[r])]



DATA = {}      # figure name -> {"panels": {tag: {...}}, ...}
FD = {}        # plotted values of figure_data.build()


def draw_series(ax, s, rec, ls=None, nolegend=False, label=None):
    extra = {k: v for k, v in s.items() if k not in ("key", "x", "y")}
    return line(ax, s["x"], s["y"], s["key"], ls=ls, label=label, store=rec, extra=extra, nolegend=nolegend)


# ---------------------------------------------------------------------------------------------- Fig. 3 frontier
def fig_frontier():
    name = "fig_frontier_olmoe"
    src = FD[name]
    fa, ax = newfig()
    fb, bx = newfig()
    ra, rb = {}, {}
    for s in src["a"]["series"]:
        draw_series(ax, s, ra)
    for s in src["b"]["series"]:
        draw_series(bx, s, rb)
    ref(ax, src["a"]["refs"][0], ra)
    ref(bx, src["b"]["refs"][0], rb)
    for a_ in (ax, bx):
        logaxis(a_.xaxis, [8000, 16000, 32000, 65536], ["8k", "16k", "32k", "65k"])
        a_.set_xlim(7000, 75000)
        a_.set_xlabel("Bits per token and layer")
    ax.set_ylim(-6.5, 1.0)
    linaxis(ax.yaxis, [-6, -4, -2, 0])
    ax.set_ylabel("Accuracy change (%)")
    logaxis(bx.yaxis, [0.01, 0.1, 1], ["0.01", "0.1", "1"])
    bx.set_ylim(0.002, 3.0)
    bx.set_ylabel("Answer KL divergence")
    finish(name, "a", fa, ax, ra)
    finish(name, "b", fb, bx, rb)
    keys = list(SCHEME_ORDER)
    strip(name, keys, [(6, "one row", keys, {}),
                       (3, "two rows of three (row-major)", rowmajor(keys, 3), {})])


# ---------------------------------------------------------------------------------------------- Fig. 4 innovations
def fig_innov():
    name = "fig_innov"
    src = FD[name]
    fa, ax = newfig()
    ra = {}
    la = [draw_series(ax, s, ra) for s in src["a"]["series"]]
    logaxis(ax.yaxis, [0.1, 1, 10, 100, 1000, 10000], ["0.1", "1", "10", "100", "1000", "10000"])
    ax.set_ylim(0.05, 200)
    ax.set_xlabel("Layer")
    ax.set_ylabel("Energy ratio (%)")
    linaxis(ax.xaxis, [1, 4, 8, 12, 16])
    ax.set_xlim(0.25, 16.75)
    finish(name, "a", fa, ax, ra, legend=dict(handles=la, prefer="upper center", ncols=(1,)))
    fb, bx = newfig()
    rb = {}
    lb = [draw_series(bx, s, rb) for s in src["b"]["series"]]
    ref(bx, src["b"]["refs"][0], rb)                       # Gaussian peak factor
    logaxis(bx.yaxis, [1, 10, 100], ["1", "10", "100"])
    bx.set_ylim(0.5, 300)
    bx.set_xlabel("Layer")
    bx.set_ylabel("Peak factor, downlink")
    linaxis(bx.xaxis, [1, 4, 8, 12, 16])
    bx.set_xlim(0.25, 16.75)
    finish(name, "b", fb, bx, rb, legend=dict(handles=lb, prefer="lower right", ncols=(1,)))


# ---------------------------------------------------------------------------------------------- Fig. 5 KL model
def fig_calib():
    name = "fig_calib"
    src = FD[name]
    fa, ax = newfig()
    ra = {}
    bits = [2, 3, 4, 5, 6, 8]
    la = [draw_series(ax, s, ra) for s in src["a"]["series"]]
    logaxis(ax.yaxis, [10.0 ** e for e in range(-8, 1)], sci=True)
    ax.set_ylim(1.2e-7, 0.4)
    ax.set_xlabel("Bits per entry")
    ax.set_ylabel("KL divergence, one hop")
    linaxis(ax.xaxis, bits)
    ax.set_xlim(1.7, 8.3)
    finish(name, "a", fa, ax, ra, legend=dict(handles=la, prefer="lower left", ncols=(2,)))
    fb, bx = newfig()
    fit = src["b"]["fit"]
    rb = {"fit": dict(fit)}
    lb = []
    for s in src["b"]["series"]:
        lab = f"Fit, slope {fit['slope']:.2f}" if s["key"] == "fit" else None
        lb.append(draw_series(bx, s, rb, label=lab))
    pts = [s for s in src["b"]["series"] if s["key"] != "fit"]
    xs = np.concatenate([s["x"] for s in pts])
    ys = np.concatenate([s["y"] for s in pts])
    logaxis(bx.xaxis, [10.0 ** e for e in range(-3, 2)], sci=True)
    logaxis(bx.yaxis, [10.0 ** e for e in range(-3, 2)], sci=True)
    bx.set_xlim(xs.min() / 1.35, xs.max() * 1.35)
    bx.set_ylim(ys.min() / 1.35, ys.max() * 1.35)
    bx.set_xlabel("Sum of hop KL divergences")
    bx.set_ylabel("KL divergence, all hops")
    finish(name, "b", fb, bx, rb, legend=dict(handles=lb, prefer="upper left", ncols=(1,)))


# ---------------------------------------------------------------------------------------------- Fig. 6 allocation
def fig_alloc():
    name = "fig_alloc"
    src = FD[name]
    fa, ax = newfig()
    ra = {}
    la = []
    for s in src["a"]["series"]:
        lab, col, mk, lst, filled, z = STY[s["key"]]
        ln = ax.step(s["x"], s["y"], where="mid", color=col, lw=LW, ls=lst, label=lab, zorder=z)[0]
        la.append(ln)
        ra.setdefault("series", []).append(dict(s, label=lab, color=col, marker="None", linestyle=_ls_name(lst)))
    ax.set_xlabel("Layer")
    ax.set_ylabel("Bits per entry")
    linaxis(ax.xaxis, [1, 4, 8, 12, 16])
    ax.set_xlim(0.25, 16.75)
    linaxis(ax.yaxis, [2, 3, 4, 5, 6, 7, 8])
    ax.set_ylim(1.5, 8.7)
    finish(name, "a", fa, ax, ra, legend=dict(handles=la, prefer="upper right", ncols=(1,)))
    fb, bx = newfig()
    rb = {}
    lb = [draw_series(bx, s, rb) for s in src["b"]["series"]]
    rhos = src["b"]["series"][0]["x"]
    bx.set_xscale("log", base=2)
    bx.xaxis.set_major_locator(FixedLocator(rhos))
    bx.xaxis.set_major_formatter(FixedFormatter([f"{r:g}" for r in rhos]))
    bx.xaxis.set_minor_locator(NullLocator())
    bx.set_xlim(2 ** -0.25, 2 ** 4.25)
    linaxis(bx.yaxis, [40, 50, 60, 70, 80, 90, 100])
    bx.set_ylim(40, 100)
    bx.set_xlabel(r"Airtime ratio $\rho$")
    bx.set_ylabel("Uplink share of the sum (%)")
    finish(name, "b", fb, bx, rb, legend=dict(handles=lb, prefer="lower right", ncols=(1,)))


# ---------------------------------------------------------------------------------------------- Fig. 7 erasures
def fig_erase():
    name = "fig_erase"
    for tag in ("a", "b"):
        src = FD[name][tag]
        f, ax = newfig()
        rec = {"model": src["model"]}
        for s in src["series"]:
            burst = s["erasure"] == "burst"
            draw_series(ax, s, rec, ls=DASH if burst else None, nolegend=burst)
        # 0.05 keeps its tick and grid line without a label: at 7 pt "0.05" and "0.1" would touch
        logaxis(ax.xaxis, [1e-3, 1e-2, 5e-2, 1e-1], ["0.001", "0.01", "", "0.1"])
        ax.set_xlim(7e-4, 1.4e-1)
        logaxis(ax.yaxis, [0.1, 1, 10], ["0.1", "1", "10"])
        ax.set_ylim(0.05, 40)
        ax.set_xlabel("Erasure probability")
        ax.set_ylabel("Answer KL divergence")
        finish(name, tag, f, ax, rec)
    keys = ["TokDelta", "memall", "group"]
    strip(name, keys, [(3, "one row", keys, {})])


# ---------------------------------------------------------------------------------------------- Fig. 8 latency
def fig_sys():
    name = "fig_sys"
    src = FD[name]
    fa, ax = newfig()
    fb, bx = newfig()
    ra, rb = {}, {}
    for sa, sb in zip(src["a"]["series"], src["b"]["series"]):
        slow = sa["condition"] != "equal rates"
        draw_series(ax, sa, ra, ls=DASH if slow else None, nolegend=slow)
        draw_series(bx, sb, rb, ls=DASH if slow else None, nolegend=slow)
    for a_ in (ax, bx):
        linaxis(a_.xaxis, [0, 5, 10, 15, 20, 25])
        a_.set_xlim(-1.25, 26.25)
        a_.set_xlabel("Downlink SNR (dB)")
    logaxis(ax.yaxis, [1, 2, 5, 10, 20, 50], ["1", "2", "5", "10", "20", "50"])
    ax.set_ylim(0.7, 110)
    ax.set_ylabel("Prefill of 512 tokens (s)")
    linaxis(bx.yaxis, [0, 10, 20, 30, 40, 50, 60])
    bx.set_ylim(-2, 68)
    bx.set_ylabel("Users at 10 tokens$/$s")
    finish(name, "a", fa, ax, ra)
    finish(name, "b", fb, bx, rb)
    keys = ["TokDelta", "group", "uponly", "fp16"]
    strip(name, keys, [(4, "one row", keys, {})])


# ---------------------------------------------------------------------------------------------- main
def main():
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--data", action="store_true", help="write figdata.json with the plotted values only")
    ap.add_argument("--from", dest="src", default="", help="draw from a stored figure_data.json instead of computing")
    a = ap.parse_args()
    OUT = a.out
    os.makedirs(OUT, exist_ok=True)
    FD.update(json.load(open(a.src)) if a.src else FDM.build())
    path = os.path.join(OUT, "figdata.json")
    if a.data:
        json.dump({"figures": {k: {"panels": v} for k, v in FD.items() if k != "operating_points"},
                   "operating_points": FD["operating_points"]}, open(path, "w"), indent=1)
        print(f"plotted values written to {path}")
        return
    os.makedirs(os.path.join(OUT, "preview"), exist_ok=True)
    fam = setup()
    fig_frontier()
    fig_innov()
    fig_calib()
    fig_alloc()
    fig_erase()
    fig_sys()
    fd = {"font": fam, "mathtext": "stix", "panel_in": [W, H], "axes_box_in": [round(AXW, 4), round(AXH, 4)],
          "margins_in": {"left": ML, "bottom": MB, "right": MR, "top": MT}, "legend_strip_width_in": W2,
          "style": {"line_width": LW, "marker_size": MS, "marker_edge_width": MEW, "label_pt": 8, "tick_pt": 7,
                    "legend_pt": 6.5, "schemes": {k: {"label": v[0], "color": v[1], "marker": v[2],
                                                      "linestyle": _ls_name(v[3]), "filled": v[4]}
                                                  for k, v in STY.items()}},
          "figures": DATA, "operating_points": FD["operating_points"]}
    json.dump(fd, open(path, "w"), indent=1, default=float)
    for n, d in DATA.items():
        for tag, rec in d.get("panels", {}).items():
            lay = rec["layout"]
            print(f"{n}_{tag}: legend {lay['legend']}, inside canvas {lay['audit']['inside_canvas']}")
    print(f"figures written to {OUT}")


if __name__ == "__main__":
    main()
