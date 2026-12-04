"""Matplotlib chart builders for the dashboard. Pure functions: data in, Figure out.

Keeping charts here (not inside app.py) makes them importable and testable without Streamlit.
Design rules: one y-axis per chart, zero-based axes for rates and counts, recessive grid,
a fixed color per entity (model = blue, baseline = orange), denominators shown on the chart.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from sklearn.metrics import precision_recall_curve  # noqa: E402

from src.config import PM25_STANDARD  # noqa: E402

BLUE, ORANGE, AQUA, VIOLET = "#257de0", "#f47230", "#00b894", "#6a4ce2"
RED = "#d03b3b"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
# fixed colour per model entity, identical in every chart
MODEL_COLORS = {"Gradient boosting": BLUE, "Logistic regression": VIOLET,
                "Persistence baseline": ORANGE, "Majority-class baseline": TEXT2}
SEQ_BLUE = LinearSegmentedColormap.from_list(
    "seq_blue", ["#f4f8fd", "#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])

plt.rcParams.update({
    "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.edgecolor": "#bdbdbd", "axes.labelcolor": TEXT2, "xtick.color": TEXT2,
    "ytick.color": TEXT2, "text.color": TEXT, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "legend.frameon": False, "figure.dpi": 110,
})


def _fig(w=7.0, h=3.6):
    fig, ax = plt.subplots(figsize=(w, h), layout="constrained")
    return fig, ax


def _pct_axis(ax, axis="y", top=1.0):
    fmt = matplotlib.ticker.PercentFormatter(1.0, decimals=0)
    if axis == "y":
        ax.set_ylim(0, top); ax.yaxis.set_major_formatter(fmt)
    else:
        ax.set_xlim(0, top); ax.xaxis.set_major_formatter(fmt)


# ------------------------------------------------------------------ View 1
def missing_by_column(missing: dict, total_rows: int):
    s = pd.Series(missing, dtype=float).sort_values() / total_rows
    fig, ax = _fig(6.5, 3.6)
    ax.barh(s.index, s.values, color=BLUE, height=0.65)
    for y, v in enumerate(s.values):
        ax.text(v, y, f"  {v:.1%}", va="center", fontsize=8.5, color=TEXT)
    _pct_axis(ax, "x", top=max(0.08, s.max() * 1.25))
    ax.grid(axis="y", visible=False)
    ax.set_title(f"Missing hourly readings by column (denominator: {total_rows:,} station-hours)")
    return fig


def missing_heatmap(miss: pd.DataFrame, variable: str):
    m = miss.assign(rate=miss[variable] / miss["n_hours"]).pivot(
        index="station", columns="month", values="rate")
    fig, ax = plt.subplots(figsize=(10, 3.9), layout="constrained")
    im = ax.imshow(m.to_numpy(), aspect="auto", cmap=SEQ_BLUE, vmin=0, vmax=1,
                   interpolation="nearest")
    ax.set_yticks(range(len(m.index)), m.index)
    ticks = [i for i, c in enumerate(m.columns) if c.endswith(("-01", "-07"))]
    ax.set_xticks(ticks, [m.columns[i] for i in ticks], rotation=0)
    ax.grid(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
    cb.ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    cb.set_label("share of hours missing", color=TEXT2)
    ax.set_title(f"`{variable}` missingness by station and month (dark = more missing)")
    return fig


# ------------------------------------------------------------------ View 2
def monthly_exceedance(df: pd.DataFrame):
    valid = df[df["pm25_mean"].notna()]
    g = valid.groupby(valid["date"].dt.to_period("M"))
    rate = g["pm25_mean"].apply(lambda s: (s >= PM25_STANDARD).mean())
    n = g.size()
    fig, ax = _fig(7.5, 3.4)
    x = rate.index.to_timestamp()
    ax.plot(x, rate.values, color=BLUE, lw=2, marker="o", ms=3.5)
    _pct_axis(ax, "y", 1.0)
    ax.set_ylabel("station-days above 75 ug/m3")
    ax.set_title(f"Monthly exceedance rate (n = {int(n.sum()):,} station-days with a valid daily mean)")
    if len(rate):
        i = int(np.argmax(rate.values))
        ax.annotate(f"peak {rate.values[i]:.0%}\n({x[i]:%b %Y}, n={int(n.iloc[i])})",
                    (x[i], rate.values[i]), xytext=(8, -4), textcoords="offset points",
                    fontsize=8.5, color=TEXT, va="top")
    return fig


def station_distribution(df: pd.DataFrame):
    valid = df[df["pm25_mean"].notna()]
    order = valid.groupby("station")["pm25_mean"].median().sort_values().index.tolist()
    data = [valid.loc[valid["station"] == s, "pm25_mean"].to_numpy() for s in order]
    fig, ax = _fig(7.5, 3.8)
    # matplotlib >= 3.10 uses `orientation`; older versions use `vert`
    horiz = ({"orientation": "horizontal"} if tuple(int(x) for x in matplotlib.__version__.split(".")[:2])
             >= (3, 10) else {"vert": False})
    bp = ax.boxplot(data, showfliers=False, widths=0.6, patch_artist=True,
                    medianprops={"color": TEXT, "lw": 1.5}, **horiz)
    for patch in bp["boxes"]:
        patch.set(facecolor="#cce3fd", edgecolor=BLUE)
    ax.set_yticks(range(1, len(order) + 1), [f"{s} (n={len(d):,})" for s, d in zip(order, data)])
    ax.axvline(PM25_STANDARD, color=RED, ls="--", lw=1.3)
    ax.text(PM25_STANDARD, 0.55, " 75 ug/m3 standard", color=RED, fontsize=8.5, va="top")
    ax.set_xlim(left=0)
    ax.set_xlabel("daily mean PM2.5 (ug/m3), whiskers 1.5 IQR, outliers hidden")
    ax.grid(axis="y", visible=False)
    ax.set_title("Daily mean PM2.5 by station (sorted by median)")
    return fig


def wind_vs_next_day(df: pd.DataFrame):
    d = df[df["wspm_mean"].notna() & df["target_exceed_next_day"].notna()]
    bins = [0, 1, 1.5, 2, 3, 20]
    labels = ["<1", "1-1.5", "1.5-2", "2-3", ">=3"]
    cut = pd.cut(d["wspm_mean"], bins=bins, labels=labels, right=False)
    g = d.groupby(cut, observed=False)["target_exceed_next_day"]
    rate, n = g.mean(), g.size()
    fig, ax = _fig(6.0, 3.4)
    ax.bar(labels, rate.fillna(0).values, color=AQUA, width=0.62)
    for i, (r, k) in enumerate(zip(rate.values, n.values)):
        if k:
            ax.text(i, r, f"{r:.0%}\nn={k:,}", ha="center", va="bottom", fontsize=8.5)
    _pct_axis(ax, "y", 1.0)
    ax.grid(axis="x", visible=False)
    ax.set_xlabel("today's mean wind speed (m/s)")
    ax.set_ylabel("share exceeding tomorrow")
    ax.set_title("Tomorrow's exceedance rate vs today's wind speed")
    return fig


# ------------------------------------------------------------------ View 3
def pr_curves(y_true, curves: dict[str, np.ndarray], point: tuple[float, float] | None = None):
    fig, ax = _fig(5.2, 3.9)
    for name, probs in curves.items():
        c = MODEL_COLORS.get(name, TEXT2)
        p, r, _ = precision_recall_curve(y_true, probs)
        ax.plot(r, p, color=c, lw=2, label=name, drawstyle="steps-post")
    base = float(np.mean(y_true))
    ax.axhline(base, color=TEXT2, ls=":", lw=1)
    ax.text(0.01, base, f"base rate {base:.0%}", color=TEXT2, fontsize=8, va="bottom")
    if point:
        ax.plot(point[0], point[1], "o", ms=9, color=BLUE, mec="white", mew=2, zorder=5)
        ax.annotate("current threshold", point, xytext=(10, 6), textcoords="offset points",
                    fontsize=8.5)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
    ax.set_xlabel("recall"); ax.set_ylabel("precision")
    ax.legend(loc="lower left", fontsize=8.5)
    ax.set_title("Precision-recall: model vs baselines")
    return fig


def threshold_tradeoff(tt: pd.DataFrame, t_star: float, t_cur: float):
    fig, ax = _fig(5.8, 3.9)
    for col, c in (("precision", "#0e3d7e"), ("recall", AQUA), ("f1", "#999999")):
        ax.plot(tt["threshold"], tt[col], color=c, lw=2, label=col)
        last = tt[col].dropna()
        if len(last):
            ax.text(tt.loc[last.index[-1], "threshold"] + 0.01, last.iloc[-1], col, color=TEXT,
                    fontsize=8.5, va="center")
    ax.axvline(t_star, color=TEXT2, ls=":", lw=1.2)
    ax.text(t_star, 1.03, f"t*={t_star:.2f} (val)", ha="center", fontsize=8, color=TEXT2)
    ax.axvline(t_cur, color=TEXT, lw=1.5)
    ax.set_xlim(0, 1.08); ax.set_ylim(0, 1.08)
    ax.set_xlabel("decision threshold"); ax.legend(loc="lower left", fontsize=8.5)
    ax.set_title("Threshold trade-off")
    return fig


def confusion(tp: int, fp: int, fn: int, tn: int):
    m = np.array([[tn, fp], [fn, tp]])
    total = m.sum()
    fig, ax = plt.subplots(figsize=(3.9, 3.4), layout="constrained")
    ax.imshow(m, cmap=SEQ_BLUE, vmin=0, vmax=max(1, m.max()))
    names = [["true negative", "false alarm (FP)"], ["missed (FN)", "true positive"]]
    for i in range(2):
        for j in range(2):
            dark = m[i, j] > m.max() * 0.55
            ax.text(j, i, f"{m[i, j]:,}\n{m[i, j] / total:.1%}\n{names[i][j]}", ha="center",
                    va="center", fontsize=9, color="white" if dark else TEXT)
    ax.set_xticks([0, 1], ["no advisory", "advisory"]); ax.set_yticks([0, 1], ["no exceed", "exceed"])
    ax.set_xlabel("predicted"); ax.set_ylabel("actual next day")
    ax.grid(False)
    ax.set_title(f"Confusion matrix (n={total:,})")
    return fig


def cost_curve(tt: pd.DataFrame, t_cur: float):
    fig, ax = _fig(5.2, 3.4)
    ax.plot(tt["threshold"], tt["cost"], color=BLUE, lw=2)
    best = tt.loc[tt["cost"].idxmin()]
    ax.plot(best["threshold"], best["cost"], "o", ms=8, color=BLUE, mec="white", mew=2)
    ax.annotate(f"min cost at t={best['threshold']:.2f}", (best["threshold"], best["cost"]),
                xytext=(6, 10), textcoords="offset points", fontsize=8.5)
    ax.axvline(t_cur, color=TEXT, lw=1.5)
    ax.set_ylim(bottom=0); ax.set_xlim(0, 1)
    ax.set_xlabel("decision threshold"); ax.set_ylabel("total cost (cost units)")
    ax.set_title("Expected cost on test split")
    return fig


def subgroup_rates(audit: pd.DataFrame, by: str):
    a = audit.sort_values("miss_rate_FNR")
    y = np.arange(len(a))
    fig, ax = _fig(7.0, 0.36 * len(a) + 1.6)
    ax.barh(y + 0.2, a["miss_rate_FNR"].fillna(0), height=0.38, color=ORANGE,
            label="miss rate (FN / actual exceedances)")
    ax.barh(y - 0.2, a["false_alarm_rate_FPR"].fillna(0), height=0.38, color=BLUE,
            label="false-alarm rate (FP / actual clean days)")
    ax.set_yticks(y, a[by].astype(str))
    _pct_axis(ax, "x", top=max(0.5, float(np.nanmax(a[["miss_rate_FNR", "false_alarm_rate_FPR"]]
                                                     .to_numpy())) * 1.15))
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, fontsize=8)
    ax.set_title(f"Error rates by {by} at current threshold", pad=24)
    return fig
