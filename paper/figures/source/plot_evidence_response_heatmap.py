#!/usr/bin/env python3
"""Plot the joint target/control response distribution learned by BC-OPD."""

from pathlib import Path
import glob

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, LogNorm
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
DATA_ROOT = ROOT / "data" / "evidence_response"
OUT_PDF = ROOT / "evidence_response_heatmap.pdf"
OUT_PNG = ROOT / "evidence_response_heatmap.png"

COLORS = ["#fef3e8", "#d06c9d", "#a597b6", "#453370", "#211a3e"]
CMAP = LinearSegmentedColormap.from_list("bcopd_density", COLORS)


def load_shards(name: str) -> pd.DataFrame:
    files = sorted(glob.glob(str(DATA_ROOT / name / "shard-*.csv")))
    if not files:
        raise FileNotFoundError(f"No evidence-response shards found for {name}")
    frame = pd.concat((pd.read_csv(path) for path in files), ignore_index=True)
    frame = frame.loc[frame["status"].eq("ok")].copy()
    for column in ("delta_target", "delta_control", "evidence_lift"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame.dropna(subset=["delta_target", "delta_control", "evidence_lift"])


def main() -> None:
    mpl.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "Nimbus Roman No9 L"],
            "mathtext.fontset": "custom",
            "mathtext.rm": "Times New Roman",
            "mathtext.it": "Times New Roman:italic",
            "mathtext.bf": "Times New Roman:bold",
            "mathtext.sf": "Times New Roman",
            "font.size": 8.8,
            "axes.titlesize": 9.6,
            "axes.labelsize": 8.8,
            "xtick.labelsize": 7.8,
            "ytick.labelsize": 7.8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    frame = load_shards("bc_opd")
    all_values = frame[["delta_control", "delta_target"]].to_numpy().ravel()
    low, high = np.quantile(all_values, [0.01, 0.99])
    pad = 0.04 * (high - low)
    limits = (float(low - pad), float(high + pad))
    bins = 46

    hist, x_edges, y_edges = np.histogram2d(
        frame["delta_control"],
        frame["delta_target"],
        bins=bins,
        range=[limits, limits],
    )
    density = hist / len(frame) * 100.0
    max_density = float(density.max())
    positive = [value for value in density.ravel() if value > 0]
    min_density = max(min(positive), 0.04)
    norm = LogNorm(vmin=min_density, vmax=max_density)

    fig, axis = plt.subplots(figsize=(2.78, 2.16))
    masked = np.ma.masked_where(density.T <= 0, density.T)
    mesh = axis.pcolormesh(x_edges, y_edges, masked, cmap=CMAP, norm=norm, shading="flat")

    axis.plot(limits, limits, color="#211a3e", linewidth=1.2, linestyle=(0, (4, 3)), zorder=4)
    axis.axvline(0, color="#453370", linewidth=0.65, alpha=0.42, zorder=3)
    axis.axhline(0, color="#453370", linewidth=0.65, alpha=0.42, zorder=3)
    axis.scatter(
        frame["delta_control"].mean(),
        frame["delta_target"].mean(),
        marker="X",
        s=46,
        color="white",
        edgecolor="#211a3e",
        linewidth=0.8,
        zorder=5,
    )

    positive_rate = 100.0 * float((frame["evidence_lift"] > 0).mean())
    axis.text(
        0.035,
        0.955,
        f"{positive_rate:.1f}% positive lift",
        transform=axis.transAxes,
        ha="left",
        va="top",
        color="#211a3e",
        fontsize=8.4,
        bbox={"boxstyle": "round,pad=0.23", "facecolor": "white", "edgecolor": "#a597b6", "alpha": 0.93},
    )

    axis.set_xlim(limits)
    axis.set_ylim(limits)
    axis.set_aspect("equal", adjustable="box")
    axis.set_xlabel(r"Matched-control response  $\Delta_{\mathrm{control}}$")
    axis.set_ylabel(r"Target response  $\Delta_{\mathrm{target}}$")
    axis.grid(False)
    for spine in axis.spines.values():
        spine.set_color("#453370")
        spine.set_linewidth(0.75)

    cbar = fig.colorbar(mesh, ax=axis, fraction=0.055, pad=0.035)
    cbar.set_label("Pair density (%)", rotation=270, labelpad=10)
    cbar.outline.set_linewidth(0.65)

    fig.subplots_adjust(left=0.215, right=0.855, top=0.995, bottom=0.165)
    fig.savefig(OUT_PDF, bbox_inches="tight")
    fig.savefig(OUT_PNG, dpi=300, bbox_inches="tight")

    print(
        f"BC-OPD: n={len(frame)}, "
        f"mean_target={frame['delta_target'].mean():.6f}, "
        f"mean_control={frame['delta_control'].mean():.6f}, "
        f"mean_lift={frame['evidence_lift'].mean():.6f}, "
        f"positive_lift_rate={(frame['evidence_lift'] > 0).mean():.6f}"
    )


if __name__ == "__main__":
    main()
