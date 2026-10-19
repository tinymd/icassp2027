"""Figure 5: odor_val200 -- what SLA moves, and on which axis.

The section makes three claims of three different strengths, and a single table
of six columns hid that ordering.  The figure separates them:

(a) where each arm sits on an *absolute* pair-accuracy axis, because the first
    half of the stereo claim is a position, not a difference: no control ranks
    the pair (a model that cannot ranks 0.5 by construction; two sit below that
    and MolKGNN's 0.504 is 84% ties) and every SLA arm is above it, which is why
    the tie column is printed next to the rows.  Means only, no spread:
    the seeds are paired, and an unpaired s.d. drawn here would overlap across
    chance and so understate a difference that panel (b) measures correctly.

(b) the second half, and every other metric, as a paired delta against the
    control -- the only frame in which a +0.001 macro-AUC shift is readable at
    this size, and the frame the significance actually lives in.  Jaccard
    is split by stratum on purpose: its gain is largest on *achiral* molecules,
    where there is no configuration to get right, so it is evidence of decision
    quality at the 0.5 threshold and not of stereochemistry.  Burying that split
    would leave the one thing a reviewer recomputes first.

Numbers are read directly from per-seed test_common of the
six cells in runs/odor_val200/: 5 paired seeds per backbone,
all split_version 5, 32 tasks, 567 test molecules, 62 stereoisomer pairs.
"""
import pathlib
import statistics as st
import sys

import matplotlib as mpl
import matplotlib.pyplot as plt

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from figstyle import COL_W, C_ACH, C_UNR, C_RES, INK, MUTE, LINE  # noqa: E402
sys.path.insert(0, str(HERE.parents[1]))
from stereobs.paper_results import PaperResults  # noqa: E402

W, H = COL_W, 2.24

# One hue per backbone.  Amber is the "problem state" hue elsewhere in the
# paper, so it is not used here: nothing in this figure is a failure.
BB = [("ChiENN", C_RES), ("D-MPNN", C_ACH), ("MolKGNN", "#7D5BA6")]

# Rows of (b), listed top-down and reversed at draw time.  Pair accuracy leads:
# its delta is on the same 1e-2 scale as Jaccard's, so one axis serves both and
# the stereo claim is measured in the same frame as everything it is weighed
# against.  The two strata are indented (grey) as a decomposition of the row
# above them, not as three independent results.
ROWS_B = [
    ("Pair accuracy",      "pair_accuracy",     False),
    ("Macro AUC",          "macro_auc",         False),
    ("Jaccard",            "jaccard",           False),
    ("Jaccard, specified", "specified_jaccard", True),
    ("Jaccard, achiral",   "achiral_jaccard",   True),
]


AX_X, AX_W = 0.86, 1.94      # shared left edge and width: (a) sits over (b)
# Margin columns are right-aligned to a fixed page position rather than placed
# at a fraction of the axes width: the first pass used fractions, and the widest
# string then ran off the page edge (the audit caught four).
COL_TIE_R = 3.120           # right edge of the tie-fraction column, (a) only
COL_WINS_R = 3.352          # right edge of the "n/N seeds" column


def frac(x0, y0, w, h):
    return [x0 / W, y0 / H, w / W, h / H]


def mfrac(x_in: float) -> float:
    """Page inches -> axes-fraction x, for text in the right margin."""
    return 1.0 + (x_in - (AX_X + AX_W)) / AX_W


def guard(fig, artists):
    """Assert every margin string is inside the page, with the real metrics."""
    r = fig.canvas.get_renderer()
    for t in artists:
        x1 = t.get_window_extent(r).x1 / fig.dpi
        assert x1 <= W - 0.008, (
            f"{t.get_text()!r} ends at {x1:.3f} in, past the {W:.3f} in page")


def spans(fig, x, y, runs, size=6.4):
    """Draw a run of differently-coloured words as one line (as in Fig. 3).

    Returns the pen position and the artists, so a caller can both continue the
    line and hand its last token to ``guard``.
    """
    r = fig.canvas.get_renderer()
    arts = []
    for s, col, weight in runs:
        t = fig.text(x / W, y / H, s, size=size, color=col, weight=weight,
                     ha="left", va="bottom")
        x += t.get_window_extent(r).width / fig.dpi
        arts.append(t)
    return x, arts


def paired(d, bb, metric):
    """Per-seed (base, ours) and the paired delta, in seed order."""
    b, o = d[bb]["base"], d[bb]["ours"]
    seeds = b["seeds"]
    assert seeds == o["seeds"], f"{bb}: seed sets differ"
    assert {b["rows"][str(s)]["split_version"] for s in seeds} == {5}
    assert {o["rows"][str(s)]["split_version"] for s in seeds} == {5}
    bv = [b["rows"][str(s)][metric] for s in seeds]
    ov = [o["rows"][str(s)][metric] for s in seeds]
    return bv, ov, [y - x for x, y in zip(bv, ov)]


def main():
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "font.size": 6.4,
        "text.usetex": False,
        "text.hinting": "none",
        "axes.linewidth": 0.6,
    })
    d = PaperResults().odor_snapshot()
    fig = plt.figure(figsize=(W, H))
    margin = []

    # ---- (a) pair accuracy, absolute -----------------------------------------
    fig.text(0.010, (H - 0.105) / H, "(a)", size=6.8, weight="bold", color=INK,
             ha="left", va="bottom")
    spans(fig, 0.155, H - 0.105, [
        ("Stereoisomer pair accuracy: ", INK, "normal"),
        ("control", MUTE, "bold"),
        (" $\\rightarrow$ ", INK, "normal"),
        ("+SLA", INK, "bold"),
    ])

    ax = fig.add_axes(frac(AX_X, H - 0.70, AX_W, 0.42))
    # Narrow window on purpose.  The claim is about a 0.02 move around chance;
    # on a 0-to-1 axis it would be three invisible dots, and the axis is
    # labelled so the reader can see the window for what it is.
    ax.set_xlim(0.481, 0.534)
    ax.set_ylim(-0.60, len(BB) - 0.42)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(LINE)
    ax.tick_params(axis="x", length=2, width=0.5, colors=MUTE, pad=1.6,
                   labelsize=5.6)
    ax.set_yticks([])
    ax.set_xticks([0.49, 0.50, 0.51, 0.52, 0.53])
    ax.set_xticklabels(["0.49", "0.50", "0.51", "0.52", "0.53"])
    # Chance is the reference the claim is about, so it is a full-height rule
    # while the other ticks stay dotted below the rows.
    ax.axvline(0.5, color=INK, lw=0.6, ls=(0, (2.4, 1.8)), zorder=1)
    # Label set *outside* the axes, keyed to the rule through transData rather
    # than to a hardcoded inch.  Every position inside the rectangle either
    # grazed its top edge (which the audit reports) or sat on a row's connector.
    fig.canvas.draw()
    x_line = ax.transData.transform((0.5, 0))[0] / fig.dpi
    fig.text((x_line + 0.016) / W, (H - 0.255) / H, "chance", size=5.2,
             color=INK, ha="left", va="bottom", style="italic")

    yt = ax.get_yaxis_transform()
    for i, (bb, col) in enumerate(reversed(BB)):
        bv, ov, dv = paired(d, bb, "pair_accuracy")
        mb, mo = st.fmean(bv), st.fmean(ov)
        # Connector drawn here, unlike Fig. 3(a): with no whiskers to span the
        # gap it is the only thing that states the direction of travel.
        ax.plot([mb, mo], [i, i], color=col, lw=0.8, alpha=0.55, zorder=2,
                solid_capstyle="round")
        ax.plot([mb], [i], "o", ms=3.4, mfc="white", mec=col, mew=0.8, zorder=5)
        ax.plot([mo], [i], "o", ms=3.8, mfc=col, mec="white", mew=0.5, zorder=6)
        ax.text(-0.022, i, bb, size=5.9, color=INK, ha="right", va="center",
                transform=yt, clip_on=False)
        assert min(mb, mo) > 0.481 and max(mb, mo) < 0.534, f"{bb} off-axis"
        # Tie fraction of the control, printed because it decides how to read
        # that row.  MolKGNN's control is the only one *above* chance, and it is
        # there because it ties 84% of the comparisons and a tie scores 0.5:
        # the number is a signature of an encoder that barely separates the two
        # stereoisomers, not of one that ranks them correctly.
        tie = st.fmean([d[bb]["base"]["rows"][str(s)]["pair_tie_frac"]
                        for s in d[bb]["base"]["seeds"]])
        margin += [
            ax.text(mfrac(COL_TIE_R), i, f"{tie:.2f}", size=5.4,
                    color=C_UNR if tie > 0.5 else MUTE, transform=yt,
                    ha="right", va="center", clip_on=False),
            ax.text(mfrac(COL_WINS_R), i, f"{sum(x > 0 for x in dv)}/5",
                    size=5.4, color=MUTE, transform=yt, ha="right",
                    va="center", clip_on=False),
        ]

    # Column headings, set once above (a)'s top row.
    for x_in, lab in ((COL_TIE_R, "ties"), (COL_WINS_R, "n/N")):
        fig.text(x_in / W, (H - 0.255) / H, lab, size=5.0, color=MUTE,
                 ha="right", va="bottom")

    # ---- (b) paired deltas ---------------------------------------------------
    fig.text(0.010, 1.245 / H, "(b)", size=6.8, weight="bold", color=INK,
             ha="left", va="bottom")
    spans(fig, 0.155, 1.245, [
        ("Paired $\\Delta$ (+SLA $-$ control) $\\times10^{-2}$, mean $\\pm$ s.e.",
         INK, "normal"),
    ])

    bx = fig.add_axes(frac(AX_X, 0.35, AX_W, 0.83))
    bx.set_xlim(-0.014, 0.042)
    bx.set_ylim(-0.62, len(ROWS_B) - 0.38)
    for side in ("top", "right", "left"):
        bx.spines[side].set_visible(False)
    bx.spines["bottom"].set_color(LINE)
    bx.tick_params(axis="x", length=2, width=0.5, colors=MUTE, pad=1.6,
                   labelsize=5.6)
    bx.set_yticks([])
    # Axis in units of 1e-2: at three decimals the tick labels collide, and the
    # exponent in the panel title costs one token instead.
    bx.set_xticks([-0.01, 0.0, 0.01, 0.02, 0.03, 0.04])
    bx.set_xticklabels(["$-$1", "0", "+1", "+2", "+3", "+4"])
    bx.axvline(0.0, color=INK, lw=0.6, zorder=1)
    for xt in (-0.01, 0.01, 0.02, 0.03, 0.04):
        bx.plot([xt, xt], [-0.42, len(ROWS_B) - 0.42], color=LINE, lw=0.4,
                ls=(0, (1, 2.2)), zorder=0, clip_on=False)

    byt = bx.get_yaxis_transform()
    for i, (lab, metric, sub) in enumerate(reversed(ROWS_B)):
        pooled = []
        for k, (bb, col) in enumerate(BB):
            _, _, dv = paired(d, bb, metric)
            pooled += dv
            # Three backbones stacked within the row, top-down in BB order.
            yj = i + (1 - k) * 0.215
            m, se = st.fmean(dv), st.stdev(dv) / len(dv) ** 0.5
            assert m - se > -0.014 and m + se < 0.042, f"{bb}/{metric} clipped"
            bx.errorbar(m, yj, xerr=se, fmt="none", ecolor=col, elinewidth=0.6,
                        capsize=1.0, capthick=0.5, zorder=3)
            bx.plot([m], [yj], "o", ms=2.6, mfc=col, mec="white", mew=0.4,
                    zorder=4)
        bx.text(-0.022, i, lab, size=5.9, color=MUTE if sub else INK,
                ha="right", va="center", transform=byt, clip_on=False)
        # Sign agreement over the 15 paired seeds.  Not emphasised by a
        # significance rule: pooled |t| >= 2 with only 8/15 seeds positive would
        # then print a bold 8/15, which reads as the opposite of what it means.
        margin.append(bx.text(
            mfrac(COL_WINS_R), i, f"{sum(x > 0 for x in pooled)}/15", size=5.9,
            color=INK, transform=byt, ha="right", va="center", clip_on=False))

    # ---- key -----------------------------------------------------------------
    # Starts at the page's left edge, not at the axes: the backbone names plus
    # the count gloss are wider than the plotting area.
    x = 0.010
    for n, (bb, col) in enumerate(BB):
        x, _ = spans(fig, x, 0.070, [(("  " if n else "") + bb, col, "bold")],
                     size=5.4)
    _, arts = spans(fig, x, 0.070, [
        ("    ties: control comparisons scored 0.5; n/N: seeds with "
         "$\\Delta>0$", MUTE, "normal"),
    ], size=5.4)
    guard(fig, margin + arts)

    out = HERE / "odor.pdf"
    fig.savefig(out, format="pdf")
    fig.savefig(HERE / "odor.png", format="png", dpi=600)
    plt.close(fig)
    print("wrote", out)


if __name__ == "__main__":
    main()
