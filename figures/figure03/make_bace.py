"""Figure 3: BACE-1 results as a figure instead of a full-width table.

The wide table carried seven numeric columns for nine rows; at that density the
two claims the section actually makes were invisible.  This figure states them
directly: (a) every backbone moves the same way under SLA, on an absolute AUC
axis so the reader still sees where each model stands; (b) on the stereoisomer
diagnostic, appending configuration to a blind network is worse than chance --
the gain is the observation model, not the input.

All plotted values and seed counts are recomputed from runs/ at execution time.
"""
import pathlib
import sys

import matplotlib.pyplot as plt
import matplotlib as mpl

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from figstyle import COL_W, C_UNR, C_RES, C_BAD, INK, MUTE, LINE  # noqa: E402
sys.path.insert(0, str(HERE.parents[1]))
from stereobs.paper_results import BACE_PAIRS, CONTROL, SLA, PaperResults  # noqa: E402

W, H = COL_W, 1.74

# (label, control mean, control sd, sla mean, sla sd, delta, seeds)
RESULTS = PaperResults()
ROWS = []
for backbone, (control, sla) in BACE_PAIRS.items():
    p = RESULTS.paired("bace", control, sla, "macro_auc")
    label = "ChiENN+$E$/$Z$" if backbone == "ChiENN+E/Z" else backbone
    ROWS.append((label, p["control_mean"], p["control_sd"], p["sla_mean"], p["sla_sd"],
                 f"{p['delta']:+.4f}", f"{p['wins']}/{p['n']}"))
# The D-MPNN control is the +stereo arm; the blind network sits apart from it.
DMPNN_BLIND = RESULTS.mean_sd("bace", "dmpnn", "macro_auc")

# (label, pair accuracy, sd, ties, colour)
PAIRS = []
for label, model, colour in (("+ SLA", SLA, C_RES), ("+ stereo input", CONTROL, C_BAD),
                             ("D-MPNN (blind)", "dmpnn", C_UNR)):
    mean, sd = RESULTS.mean_sd("bace", model, "pair_accuracy")
    ties, _ = RESULTS.mean_sd("bace", model, "pair_tie_frac")
    PAIRS.append((label, mean, sd, f"{ties:.2f}", colour))


def frac(x0, y0, w, h):
    return [x0 / W, y0 / H, w / W, h / H]


def spans(fig, x, y, runs, size=6.4):
    """Draw a run of differently-coloured words as one line of text.

    A legend would have to sit inside the axes, where the dotted grid crosses
    its labels; the panel title already names the two series, so it carries the
    colour key instead.  Widths are measured, not estimated.
    """
    r = fig.canvas.get_renderer()
    for s, col, weight in runs:
        t = fig.text(x / W, y / H, s, size=size, color=col, weight=weight,
                     ha="left", va="bottom")
        x += t.get_window_extent(r).width / fig.dpi
    return x


def main():
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "font.size": 6.4,
        "text.usetex": False,
        "axes.linewidth": 0.6,
    })
    fig = plt.figure(figsize=(W, H))

    # ---- (a) paired AUC dumbbells ------------------------------------------
    fig.text(0.010, (H - 0.105) / H, "(a)", size=6.8, weight="bold", color=INK,
             ha="left", va="bottom")
    spans(fig, 0.20, H - 0.105, [
        ("Held-out AUC, ", INK, "normal"),
        ("control", C_UNR, "bold"),
        (" $\\rightarrow$ ", INK, "normal"),
        ("+SLA", C_RES, "bold"),
        ("  (mean $\\pm$ sd, 5 seeds)", MUTE, "normal"),
    ])

    ax = fig.add_axes(frac(0.625, 0.94, 2.271, 0.62))
    # Low enough to hold MolKGNN's whisker (0.8558 - 0.0182), which otherwise
    # runs out of the axes and straight through the row label.
    ax.set_xlim(0.831, 0.945)
    ax.set_ylim(-0.74, len(ROWS) - 0.38)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(LINE)
    ax.tick_params(axis="x", length=2, width=0.5, colors=MUTE, pad=1.6,
                   labelsize=5.6)
    ax.set_yticks([])
    ax.set_xticks([0.84, 0.86, 0.88, 0.90, 0.92, 0.94])
    ax.set_xticklabels(["0.84", "0.86", "0.88", "0.90", "0.92", "0.94"])
    # Grid stops at the lowest row rather than spanning the axes, leaving the
    # strip below it clear for the key.
    for xt in (0.84, 0.86, 0.88, 0.90, 0.92, 0.94):
        ax.plot([xt, xt], [-0.42, len(ROWS) - 0.42], color=LINE, lw=0.4,
                ls=(0, (1, 2.2)), zorder=0, clip_on=False)

    # Labels and annotations sit outside the data range, so they are placed in
    # the blended (axes-x, data-y) frame -- mixing that transform with data-x
    # coordinates is what put them inside the plot on the first pass.
    yt = ax.get_yaxis_transform()
    for i, (lab, c, csd, s, ssd, dl, sd_seeds) in enumerate(ROWS):
        # No connector between the two dots: the whiskers already span the gap
        # and would hide it, and the coloured title carries the direction.
        ax.errorbar(c, i, xerr=csd, fmt="none", ecolor=C_UNR, elinewidth=0.6,
                    capsize=1.0, capthick=0.5, zorder=3)
        ax.errorbar(s, i, xerr=ssd, fmt="none", ecolor=C_RES, elinewidth=0.6,
                    capsize=1.0, capthick=0.5, zorder=3)
        ax.plot([c], [i], "o", ms=3.0, mfc=C_UNR, mec="white", mew=0.5, zorder=4)
        ax.plot([s], [i], "o", ms=3.4, mfc=C_RES, mec="white", mew=0.5, zorder=5)
        ax.text(-0.020, i, lab, size=5.9, color=INK, ha="right", va="center",
                transform=yt, clip_on=False)
        ax.text(1.015, i, dl, size=5.9, color=C_RES, weight="bold",
                transform=yt, ha="left", va="center", clip_on=False)
        ax.text(1.145, i, f"({sd_seeds})", size=5.4, color=MUTE,
                transform=yt, ha="left", va="center", clip_on=False)

    # the stereo-blind D-MPNN, which is not the row's control
    ib = 2
    ax.plot([DMPNN_BLIND[0]], [ib - 0.30], "s", ms=2.6, mfc="white", mec=MUTE,
            mew=0.6, zorder=6)
    ax.annotate("blind", xy=(DMPNN_BLIND[0], ib - 0.30), xycoords="data",
                xytext=(DMPNN_BLIND[0] - 0.0135, ib - 0.60), textcoords="data",
                size=5.1, color=MUTE, style="italic", ha="right", va="center",
                arrowprops=dict(arrowstyle="-", color=MUTE, lw=0.4,
                                shrinkA=1.0, shrinkB=1.6))

    # ---- (b) stereoisomer pair accuracy ------------------------------------
    fig.text(0.010, 0.695 / H, "(b)", size=6.8, weight="bold", color=INK,
             ha="left", va="bottom")
    fig.text(0.058, 0.695 / H,
             "Stereoisomer pair accuracy, D-MPNN (ties in grey)",
             size=6.4, color=INK, ha="left", va="bottom")

    bx = fig.add_axes(frac(0.625, 0.23, 2.271, 0.44))
    bx.set_xlim(0, 0.98)
    bx.set_ylim(-0.62, len(PAIRS) - 0.38)
    for side in ("top", "right", "left"):
        bx.spines[side].set_visible(False)
    bx.spines["bottom"].set_color(LINE)
    bx.tick_params(axis="x", length=2, width=0.5, colors=MUTE, pad=1.6,
                   labelsize=5.6)
    bx.set_yticks([])
    bx.set_xticks([0, 0.25, 0.5, 0.75])
    bx.set_xticklabels(["0", "0.25", "0.50", "0.75"])
    bx.axvline(0.5, color=MUTE, lw=0.6, ls=(0, (2.4, 1.8)), zorder=1)
    # Inside the axes, in the gap between the two shorter bars, so it clears
    # both the panel title above and every bar.
    bx.text(0.512, len(PAIRS) - 1.5, "chance", size=5.2, color=MUTE,
            ha="left", va="center", style="italic", zorder=6)

    byt = bx.get_yaxis_transform()
    for i, (lab, v, sd, ties, col) in enumerate(PAIRS):
        bx.barh(i, v, height=0.46, color=col, ec="none", zorder=3)
        if sd > 0:
            bx.errorbar(v, i, xerr=sd, fmt="none", ecolor=INK, elinewidth=0.5,
                        capsize=1.0, capthick=0.45, zorder=4)
        bx.text(-0.020, i, lab, size=5.9, color=INK, ha="right", va="center",
                transform=byt, clip_on=False)
        # Value and tie fraction go in fixed columns outside the axes, so the
        # error bar of the widest row cannot run into them.
        bx.text(1.015, i, f"{v:.3f}", size=5.9, color=INK, weight="bold",
                transform=byt, ha="left", va="center", clip_on=False)
        bx.text(1.145, i, ties, size=5.4, color=MUTE,
                transform=byt, ha="left", va="center", clip_on=False)

    out = HERE / "bace.pdf"
    fig.savefig(out, format="pdf")
    fig.savefig(HERE / "bace.png", format="png", dpi=600)
    plt.close(fig)
    print("wrote", out)


if __name__ == "__main__":
    main()
