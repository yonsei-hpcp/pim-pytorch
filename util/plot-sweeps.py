#!/usr/bin/env python3
"""Plot the CSVs written by util/sweep-channels.sh and util/sweep-schemes.sh.

  python3 util/plot-sweeps.py                 # both CSVs -> PNGs in rst/
  python3 util/plot-sweeps.py -o out -f pdf   # PDFs in out/
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

RST_DIR = Path(__file__).resolve().parent.parent / "rst"

# matplotlib's default color cycle; a phase keeps its color in every figure
PHASES = {
    "load_weight": "C0",
    "copy_weight": "C1",
    "run_PIM": "C2",
    "copy_result": "C3",
    "store_result": "C4",
}
# not used by the phases drawn next to them in the channel figure
CYCLES_COLOR, SPEEDUP_COLOR = "C0", "C5"

plt.rcParams.update({
    "axes.axisbelow": True,
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
})


def human(n):
    for div, suffix in ((1e6, "M"), (1e3, "K")):
        if n >= div:
            return f"{n / div:.3g}{suffix}"
    return f"{n:.0f}"


def used_phases(df):
    """Phases measured in at least one run (load/store are empty without DRAM buffers)."""
    return [p for p in PHASES if df[p].notna().any()]


def stacked_bars(ax, df, phases):
    """One horizontal stacked bar per row of df, first row on top."""
    left = pd.Series(0.0, index=df.index)
    for p in phases:
        width = df[p].fillna(0)
        ax.barh(range(len(df)), width, left=left, height=0.65, label=p,
                color=PHASES[p])
        left += width
    ax.set_ylim(len(df) - 0.5, -0.5)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x")


def phase_legend(fig, ax):
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.0),
               ncol=len(labels))


def plot_channels(df):
    """One column per size: cycles (bars) with speedup (right axis), then the phase breakdown."""
    df = df.dropna(subset=["total"])
    sizes = list(df["size"].unique())
    if not sizes:
        return None
    phases = used_phases(df)
    fig, axes = plt.subplots(2, len(sizes), figsize=(5.8 * len(sizes), 7),
                             squeeze=False, layout="constrained")

    for c, size in enumerate(sizes):
        d = df[df["size"] == size].sort_values("channels").reset_index(drop=True)
        x = range(len(d))
        speedup = d["total"].iloc[0] / d["total"]

        ax = axes[0][c]
        bars = ax.bar(x, d["total"], width=0.6, color=CYCLES_COLOR, label="total cycles")
        ax.set_xticks(x, d["channels"])
        ax.set_ylim(0, d["total"].max() * 1.12)
        ax.yaxis.set_major_formatter(lambda v, _: human(v))
        ax.grid(axis="y")
        ax.set_xlabel("channels")
        ax.set_ylabel("total cycles")
        ax.set_title(size)

        ax2 = ax.twinx()
        line, = ax2.plot(x, speedup, "o-", color=SPEEDUP_COLOR, linewidth=2, markersize=6,
                         label=f"speedup vs. {d['channels'].iloc[0]}-channel")
        for i, v in enumerate(speedup):
            ax2.annotate(f"{v:.1f}x", (i, v), xytext=(3, 7), textcoords="offset points",
                         ha="right")
        ax2.set_ylim(0, speedup.max() * 1.12)
        ax2.set_ylabel("speedup (x)")
        ax.legend(handles=[bars, line], loc="upper center")

        ax = axes[1][c]
        stacked_bars(ax, d[phases].div(d["total"], axis=0) * 100, phases)
        ax.set_yticks(x, d["channels"])
        ax.set_xlim(0, 100)
        ax.set_xlabel("share of total cycles (%)")
        ax.set_ylabel("channels")
        ax.set_title(f"Breakdown, {size}")
    phase_legend(fig, axes[1][0])
    fig.suptitle("GEMV channel sweep")
    return fig


def plot_schemes(df, channels):
    """Stacked cycles per scheme; rows are DRAM buffer off/on, columns are sizes."""
    bufs = sorted(df["dram_buf"].unique())
    sizes = list(df["size"].unique())
    phases = used_phases(df)
    fig, axes = plt.subplots(len(bufs), len(sizes), squeeze=False, layout="constrained",
                             figsize=(5.5 * len(sizes), 3.4 * len(bufs)))

    for r, buf in enumerate(bufs):
        for c, size in enumerate(sizes):
            ax = axes[r][c]
            d = df[(df["dram_buf"] == buf) & (df["size"] == size)]
            d = d.sort_values("scheme").reset_index(drop=True)
            stacked_bars(ax, d, phases)
            for y, row in d.iterrows():
                ok = pd.notna(row["total"])
                ax.annotate(human(row["total"]) if ok else row["result"],
                            (row["total"] if ok else 0, y), xytext=(4, 0),
                            textcoords="offset points", va="center")
            # room for the labels; each panel has its own scale
            top = d["total"].max()
            ax.set_xlim(0, top * 1.15 if pd.notna(top) else 1)
            ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5))
            ax.xaxis.set_major_formatter(lambda v, _: human(v))
            ax.set_yticks(range(len(d)), d["scheme"])
            ax.set_xlabel("cycles")
            ax.set_ylabel("scheme")
            ax.set_title(f"{size}, DRAM buffer {'on' if buf else 'off'}")
    phase_legend(fig, axes[0][0])
    fig.suptitle(f"GEMV address mapping scheme sweep, {channels} channels (x-axes differ)")
    return fig


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--channels-csv", type=Path, default=RST_DIR / "sweep-channels.csv")
    ap.add_argument("--schemes-csv", type=Path, default=RST_DIR / "sweep-schemes.csv")
    ap.add_argument("-o", "--out-dir", type=Path, default=RST_DIR)
    ap.add_argument("-f", "--format", default="png", choices=["png", "pdf", "svg"])
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    figs = {}
    if args.channels_csv.exists():
        figs["sweep-channels"] = plot_channels(pd.read_csv(args.channels_csv))
    else:
        print(f"skipping {args.channels_csv}: not found")
    if args.schemes_csv.exists():
        df = pd.read_csv(args.schemes_csv)
        channels = df["channels"].unique()
        for ch in channels:
            name = "sweep-schemes" if len(channels) == 1 else f"sweep-schemes-{ch}ch"
            figs[name] = plot_schemes(df[df["channels"] == ch], ch)
    else:
        print(f"skipping {args.schemes_csv}: not found")

    for name, fig in figs.items():
        if fig is None:
            print(f"skipping {name}: no finished runs")
            continue
        out = args.out_dir / f"{name}.{args.format}"
        fig.savefig(out)
        print(f"wrote {out}")


if __name__ == "__main__":
    main()
