"""Generate publication-quality CPU cache-residency, NUMA, and perf stat plot (Job 1729839)."""

import pathlib
import numpy as np
import matplotlib.pyplot as plt

REPO = pathlib.Path(__file__).resolve().parent.parent

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9.2,
    "axes.titlesize": 10.6,
    "axes.labelsize": 9.8,
    "legend.fontsize": 7.9,
    "xtick.labelsize": 8.6,
    "ytick.labelsize": 8.6,
    "figure.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.06,
})


def make_cpu_cache_plot(out_path: pathlib.Path) -> None:
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(9.2, 3.35),
        gridspec_kw={"width_ratios": [1.55, 1.0], "wspace": 0.30},
    )

    # Exact measurements from DelftBlue compute-p1 Job 1729839 (--cpu-bind=cores)
    P = np.array([1, 2, 4, 6, 8, 10, 12, 16, 24, 32, 48])

    # Parallel efficiency E(P) = 100 * T(1) / (P * T(P))
    E_800 = np.array([100.00, 99.68, 100.61, 95.50, 95.21, 93.18, 89.98, 85.09, 75.98, 73.24, 61.87])
    E_1200 = np.array([100.00, 99.94, 97.58, 95.58, 96.02, 93.39, 93.74, 88.12, 79.56, 79.47, 68.88])
    E_1600 = np.array([100.00, 99.62, 97.69, 95.66, 94.46, 93.22, 93.31, 88.97, 70.90, 74.52, 68.18])

    # --- Left panel: Strong-scaling efficiency across 3 memory footprints ---
    ax1.axhline(100.0, ls="--", color="#666666", lw=1.1, zorder=1)
    ax1.axvline(24, ls=":", color="#555555", lw=1.15, zorder=1)
    ax1.axvspan(24, 50, color="#eef4f8", alpha=0.55, zorder=0)

    ax1.plot(P, E_800, "-o", color="#006d77", lw=2.0, ms=4.8,
             label=r"$800{\times}200$ (23 MB, 1-sock L3)")
    ax1.plot(P, E_1200, "-s", color="#e07a5f", lw=1.9, ms=4.6,
             label=r"$1200{\times}300$ (52 MB, 2-sock L3)")
    ax1.plot(P, E_1600, "-^", color="#1b4965", lw=2.0, ms=5.0,
             label=r"$1600{\times}400$ (92 MB, $>$L3)")

    # Highlight superlinear peak on 800x200 at P=4
    ax1.scatter([4], [100.61], s=75, facecolors="none", edgecolors="#006d77", lw=1.6, zorder=6)
    ax1.annotate(
        r"Superlinear: $S=4.02\times$" + "\n" + r"$E(4)=100.61\%$",
        xy=(4, 101.2), xytext=(1.2, 105.0),
        fontsize=7.5, fontweight="bold", color="#00555d",
        bbox=dict(facecolor="white", edgecolor="#006d77", alpha=0.94, lw=0.7, pad=1.8),
        arrowprops=dict(arrowstyle="->", color="#006d77", lw=1.0),
    )

    # Highlight Socket-0 saturation dip & Socket-1 DDR4 recovery on 1600x400
    ax1.annotate(
        r"$1600{\times}400$ NUMA jump:" + "\n" + r"$70.9\% \to 74.5\%$ (+6 DDR4 ch.)",
        xy=(24, 70.90), xytext=(1.8, 63.0),
        fontsize=7.5, color="#1b4965",
        bbox=dict(facecolor="white", edgecolor="#1b4965", alpha=0.94, lw=0.7, pad=1.8),
        arrowprops=dict(arrowstyle="->", color="#1b4965", lw=0.95),
    )

    # Highlight 1200x300 2-socket L3 plateau across P=24->32
    ax1.annotate(
        r"$1200{\times}300$ flat ($79.5\%$)" + "\nfits 71.5 MB L3",
        xy=(32, 79.47), xytext=(30.0, 84.8),
        fontsize=7.4, color="#b84a2d",
        bbox=dict(facecolor="white", edgecolor="#e07a5f", alpha=0.94, lw=0.7, pad=1.6),
        arrowprops=dict(arrowstyle="->", color="#e07a5f", lw=0.95),
    )

    ax1.text(24.7, 58.6, "2nd socket active\n(71.5 MB L3, 12 ch.)",
             fontsize=7.2, color="#444444", va="bottom")

    ax1.set_title("CPU Strong-Scaling Efficiency vs. Footprint")
    ax1.set_xlabel("MPI Ranks $P$ (pinned to physical cores)")
    ax1.set_ylabel("Parallel Efficiency $E(P)$ (%)")
    ax1.set_xlim(0, 50)
    ax1.set_ylim(57.5, 113.5)
    ax1.set_xticks([1, 4, 8, 12, 16, 24, 32, 48])
    ax1.grid(True, ls="--", alpha=0.30)
    ax1.legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=7.5)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # --- Right panel: perf stat hardware counters on 800x200 (1,000 steps) ---
    P_perf = ["1", "8", "16", "48"]
    x = np.arange(len(P_perf))
    # Mean cache-miss rate (%) from perf stat (sampled ranks at P=8,16,48; single rank at P=1)
    cm_mean = np.array([23.33, 5.03, 8.90, 27.83])
    cm_err = np.array([0.0, 0.74, 0.61, 0.20])
    ipc_mean = np.array([1.34, 1.345, 1.245, 0.895])

    bars = ax2.bar(
        x, cm_mean, width=0.52,
        color=["#457b9d", "#2a9d8f", "#52b788", "#e07a5f"],
        edgecolor="#222222", lw=0.75, zorder=3,
        yerr=cm_err, capsize=3, error_kw=dict(lw=0.9, ecolor="#222222"),
        label="Cache-miss rate (%)",
    )
    for b, val, err in zip(bars, cm_mean, cm_err):
        ax2.text(
            b.get_x() + b.get_width() / 2, val + err + 0.9,
            f"{val:.1f}%", ha="center", va="bottom",
            fontsize=7.8, fontweight="bold", color="#222222",
        )

    ax2.annotate(
        r"$\sim 5\times$ fewer" + "\ncache misses",
        xy=(1, 9.6), xytext=(1.1, 17.8),
        ha="center", fontsize=7.6, fontweight="bold", color="#00555d",
        bbox=dict(facecolor="white", edgecolor="#2a9d8f", alpha=0.94, lw=0.7, pad=1.6),
        arrowprops=dict(arrowstyle="->", color="#2a9d8f", lw=1.0),
    )

    ax2.set_title(r"\texttt{perf stat} on $800{\times}200$ (1k steps)" if False else r"perf stat on $800{\times}200$ (1k steps)")
    ax2.set_xlabel("MPI Ranks $P$")
    ax2.set_ylabel("Hardware Cache-Miss Rate (%)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(P_perf)
    ax2.set_ylim(0, 34.5)
    ax2.grid(True, axis="y", ls="--", alpha=0.30, zorder=0)
    ax2.spines["top"].set_visible(False)

    ax2_r = ax2.twinx()
    line_ipc = ax2_r.plot(
        x, ipc_mean, "--D", color="#1d3557", lw=1.6, ms=4.8,
        zorder=5, label="IPC (insn/cycle)",
    )
    ax2_r.set_ylabel("Instructions / Cycle (IPC)", color="#1d3557")
    ax2_r.tick_params(axis="y", labelcolor="#1d3557")
    ax2_r.set_ylim(0.55, 1.58)
    ax2_r.spines["top"].set_visible(False)

    # Combined legend for right panel
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper left", frameon=True, framealpha=0.92, fontsize=7.4)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


if __name__ == "__main__":
    pdf_out = REPO / "docs" / "cpu_cache_scaling.pdf"
    make_cpu_cache_plot(pdf_out)
    print(f"Saved {pdf_out}")
