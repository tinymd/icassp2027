"""Figure 4: the configuration-drop stress test on BACE.

Two panels, one x-axis: the fraction of the 222 *specified* training molecules
handed to the featurizer with their configuration erased.  Validation and test
are untouched, so every point is scored on the same 82 inhibitors.

  (a) held-out AUC -- SLA's margin over its own control never closes
  (b) stereoisomer pair accuracy -- the metric that actually reads
      configuration.  The control is pinned below chance at every rate, i.e.
      erasing configuration costs it nothing it was using; SLA pays a real
      price yet stays above the control throughout.

Numbers are recomputed from runs/bace/dmpnn-stereo-recipe-do10-wd05[-cdropXX]
and its ours- counterpart (5 seeds each, split v4) at execution time.

  python figures/figure04/make_cdrop.py
"""
import pathlib
import sys

import matplotlib as mpl
import matplotlib.pyplot as plt

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from figstyle import COL_W, C_UNR, C_RES, INK, MUTE, LINE  # noqa: E402
sys.path.insert(0, str(HERE.parents[1]))
from stereobs.paper_results import CONTROL, SLA, RATES, PaperResults  # noqa: E402

#: Single column.  A double-column float looks roomier but is dearer: it
#: displaces its own height from *both* columns, so at this page budget the
#: cheap placement is the narrow one.
W, H = COL_W, 1.22

X = list(RATES)

# mean, sd over 5 seeds
RESULTS = PaperResults()


def summaries(model, metric):
    return [RESULTS.mean_sd("bace", model + (f"-cdrop{r}" if r else ""), metric) for r in X]


AUC_C = summaries(CONTROL, "macro_auc")
AUC_S = summaries(SLA, "macro_auc")
PAIR_C = summaries(CONTROL, "pair_accuracy")
PAIR_S = summaries(SLA, "pair_accuracy")


def frac(x0, y0, w, h):
    return [x0 / W, y0 / H, w / W, h / H]


def axes(ax, ylim, yticks, ylab):
    # No horizontal grid: at this size every gridline spans the panel and would
    # cross the few in-axes labels the panels need.  Ticks carry the scale.
    ax.set_xlim(-6, 96)
    ax.set_ylim(*ylim)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("bottom", "left"):
        ax.spines[side].set_color(LINE)
    ax.tick_params(length=2, width=0.5, colors=MUTE, pad=1.5, labelsize=5.4)
    ax.set_xticks([0, 30, 60, 90])
    ax.set_yticks(yticks)
    ax.set_ylabel(ylab, size=5.9, color=INK, labelpad=1.6)
    for t in ax.get_yticklabels() + ax.get_xticklabels():
        t.set_color(MUTE)


def spans(fig, x, y, runs, size=6.4):
    """One line of text in several colours; widths measured, not estimated.

    ``get_window_extent`` reports at the figure's screen dpi while the PDF
    backend lays the page out at 72, so a gap added here in inches comes out
    scaled by 72/dpi -- i.e. invisible.  The word gaps therefore live inside the
    strings, as *leading* spaces of the following run: a trailing space is not
    reliably part of the measured extent, a leading one always is.
    """
    r = fig.canvas.get_renderer()
    for s, col, weight in runs:
        t = fig.text(x / W, y / H, s, size=size, color=col, weight=weight,
                     ha="left", va="bottom")
        x += t.get_window_extent(r).width / fig.dpi
    return x


def series(ax, vals, colour, ms=2.6, z=3):
    m = [v[0] for v in vals]
    s = [v[1] for v in vals]
    ax.errorbar(X, m, yerr=s, fmt="none", ecolor=colour, elinewidth=0.55,
                capsize=1.0, capthick=0.45, alpha=0.75, zorder=z)
    ax.plot(X, m, "-o", color=colour, lw=0.85, ms=ms, mfc=colour, mec="white",
            mew=0.4, zorder=z + 1)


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

    # The colour key rides on the two panel titles rather than a legend box:
    # inside the axes it would sit on the curves, and outside it would cost a
    # strip of a figure that already has two y-axis labels.
    fig.text(0.012, (H - 0.092) / H, "(c)", size=6.8, weight="bold", color=INK,
             ha="left", va="bottom")
    spans(fig, 0.190, H - 0.092, [
        ("Held-out AUC:", INK, "normal"),
        ("  control", C_UNR, "bold"),
        ("  vs", MUTE, "normal"),
        ("  $+$SLA", C_RES, "bold"),
    ], size=6.0)

    ax = fig.add_axes(frac(0.355, 0.285, 1.225, 0.720))
    axes(ax, (0.833, 0.935), [0.85, 0.88, 0.91], "AUC")
    ax.set_yticklabels(["0.85", "0.88", "0.91"])
    # The margin itself, shaded: it is the quantity the panel is about, and it
    # is what the eye otherwise has to subtract point by point.
    ax.fill_between(X, [v[0] for v in AUC_C], [v[0] for v in AUC_S],
                    color=C_RES, alpha=0.12, lw=0, zorder=1)
    series(ax, AUC_C, C_UNR)
    series(ax, AUC_S, C_RES, ms=2.9, z=5)

    # ---- (b) pair accuracy -------------------------------------------------
    fig.text(1.735 / W, (H - 0.092) / H, "(d)", size=6.8, weight="bold",
             color=INK, ha="left", va="bottom")
    spans(fig, 1.905, H - 0.092, [
        ("Pair accuracy", INK, "normal"),
        ("   (dashed: chance)", MUTE, "normal"),
    ], size=6.0)

    bx = fig.add_axes(frac(2.085, 0.285, 1.225, 0.720))
    axes(bx, (0.10, 1.02), [0.25, 0.50, 0.75, 1.00], "pair acc.")
    bx.set_yticklabels(["0.25", "0.50", "0.75", "1.00"])
    # Chance is the reading line of this panel, so it is drawn under the data
    # and named in the panel title: every strip inside the axes wide enough for
    # the word is crossed by one of the two curves or its whiskers.
    bx.axhline(0.5, color=MUTE, lw=0.6, ls=(0, (2.4, 1.8)), zorder=2)
    series(bx, PAIR_C, C_UNR)
    series(bx, PAIR_S, C_RES, ms=2.9, z=5)

    for a in (ax, bx):
        a.set_xticklabels(["0", "30", "60", "90"])
    # One shared x label: at single-column width the phrase is wider than a
    # panel, so it is centred under both.
    fig.text(0.5, 0.018 / H, "specified training molecules degraded (%)",
             size=5.9, color=INK, ha="center", va="bottom")

    out = HERE / "cdrop.pdf"
    fig.savefig(out, format="pdf")
    fig.savefig(HERE / "cdrop.png", format="png", dpi=600)
    plt.close(fig)
    print("wrote", out)


if __name__ == "__main__":
    main()
