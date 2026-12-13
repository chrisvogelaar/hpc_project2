"""Generate publication-quality CPU and GPU FP64 Roofline plots for the WI4049TU report."""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FixedFormatter

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9.5,
    "axes.titlesize": 11.5,
    "axes.labelsize": 10.5,
    "legend.fontsize": 8.0,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "figure.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.08,
})

F_FLOPS = 142.0
B_ALG = 144.0
B_RFO = 216.0
I_ALG = F_FLOPS / B_ALG      # 0.9861 FLOP/B
I_RFO = F_FLOPS / B_RFO      # 0.6574 FLOP/B

PILL = dict(facecolor="white", edgecolor="none", alpha=0.88, pad=1.2)


def mlups_to_gflops(mlups: float) -> float:
    return mlups * F_FLOPS / 1000.0


def roofline(I: np.ndarray, bw_gbps: float, peak_gflops: float) -> np.ndarray:
    return np.minimum(bw_gbps * I, peak_gflops)


def make_cpu_roofline(out_path: str, rfo_on_largest_grid: bool = False) -> None:
    """CPU roofline. rfo_on_largest_grid=True (slides) draws the write-allocate shift for the
    pure-DRAM 4000x1000 grid instead of the cache-assisted 1600x400 grid (report default)."""
    fig, ax = plt.subplots(figsize=(8.4, 4.4))

    I = np.logspace(np.log10(0.25), np.log10(35.0), 600)
    bw_node, peak_node = 264.0, 3840.0
    bw_sock, peak_sock = 132.0, 1920.0
    ridge = peak_node / bw_node  # 14.55 FLOP/B

    ax.loglog(I, roofline(I, bw_node, peak_node), color="#1b4965", lw=2.4,
              label="Full node: 264 GB/s, 3.84 TFLOP/s (48 cores)")
    ax.loglog(I, roofline(I, bw_sock, peak_sock), color="#62b6cb", lw=1.8, ls="--",
              label="1 socket: 132 GB/s, 1.92 TFLOP/s (24 cores)")

    # Vertical intensity lines
    ax.axvline(I_ALG, color="#555555", ls=":", lw=1.3, zorder=1)
    ax.axvline(I_RFO, color="#b56576", ls="-.", lw=1.1, alpha=0.85, zorder=1)

    ax.text(I_ALG * 0.92, 2.2, r"$I_{\mathrm{alg}} = 0.99$ FLOP/B",
            rotation=90, va="bottom", ha="right", fontsize=8.2, color="#444444")
    ax.text(I_RFO * 0.91, 2.2, r"$I_{\mathrm{RFO}} = 0.66$ FLOP/B (RFO)",
            rotation=90, va="bottom", ha="right", fontsize=8.0, color="#9e3a50")

    # Ridge marker cleanly placed below 1-socket roof in empty whitespace
    ax.scatter([ridge], [peak_node], color="#1b4965", s=44, zorder=5)
    ax.annotate(r"Ridge $I^* = 14.5$ FLOP/B",
                xy=(ridge, peak_node * 0.92), xytext=(15.5, 1050.0),
                fontsize=8.5, color="#1b4965", ha="center", bbox=PILL,
                arrowprops=dict(arrowstyle="->", color="#1b4965", lw=1.0))

    # Node BW roof annotation at I_alg
    roof_at_alg = bw_node * I_ALG  # 260.3 GFLOP/s
    ax.plot([I_ALG * 0.93, I_ALG * 1.07], [roof_at_alg, roof_at_alg], color="#1b4965", lw=2.2)
    ax.annotate("Node BW roof: 260 GFLOP/s",
                xy=(I_ALG * 0.97, roof_at_alg * 1.04), xytext=(0.27, 450),
                fontsize=8.5, fontweight="bold", color="#1b4965", bbox=PILL,
                arrowprops=dict(arrowstyle="->", color="#1b4965", lw=1.0))

    # Strong scaling points on 1600x400
    cpu_pts = [
        (48, 966.0, "#b8e186", r"$P=48$ ($1600{\times}400$): 137.2 GF/s (52.7% alg. / 79% RFO)"),
        (32, 698.6, "#7fbc41", r"$P=32$: 99.2 GF/s (38.1%)"),
        (16, 417.8, "#35978f", r"$P=16$: 59.3 GF/s (22.8%)"),
        (8,  221.8, "#2c7bb6", r"$P=8$: 31.5 GF/s"),
        (4,  114.7, "#3288bd", r"$P=4$: 16.3 GF/s"),
        (1,   29.3, "#542788", r"$P=1$: 4.2 GF/s"),
    ]
    label_y = {48: 195.0, 32: 120.0, 16: 56.0, 8: 31.5, 4: 16.3, 1: 4.2}

    for P, mlups, col, lbl in cpu_pts:
        gf = mlups_to_gflops(mlups)
        ax.scatter([I_ALG], [gf], color=col, edgecolor="black", linewidth=0.8, s=56, zorder=6)
        ax.annotate(lbl, xy=(I_ALG * 1.05, gf), xytext=(1.48, label_y[P]),
                    fontsize=8.2, va="center", color="#222222", bbox=PILL,
                    arrowprops=dict(arrowstyle="-", color="#777777", lw=0.75))

    # P=48 pure-DRAM 4000x1000 point
    gf_4000 = mlups_to_gflops(682.5)  # 96.9 GFLOP/s
    ax.scatter([I_ALG], [gf_4000], marker="D", color="#f4a261", edgecolor="black",
               linewidth=0.8, s=46, zorder=7)
    ax.annotate(r"$P=48$ ($4000{\times}1000$, DRAM): 96.9 GF/s (37.2% alg.)",
                xy=(I_ALG * 1.05, gf_4000), xytext=(1.48, 82.0),
                fontsize=8.1, va="center", color="#8c3b00", bbox=PILL,
                arrowprops=dict(arrowstyle="-", color="#c06c2b", lw=0.75))

    # RFO horizontal shift marker for P=48: 1600x400 (report) or 4000x1000 (slides)
    if rfo_on_largest_grid:
        gf_48 = gf_4000
        pct_rfo = 100.0 * gf_4000 / (bw_node * I_RFO)  # ~56% of physical DRAM roof
        txt_rfo = f"{pct_rfo:.0f}% of\nphys. roof"
    else:
        gf_48 = mlups_to_gflops(966.0)
        txt_rfo = "79% of\nphys. roof"
    ax.scatter([I_RFO], [gf_48], facecolors="none", edgecolors="#9e3a50", linewidth=1.5, s=62, zorder=6)
    ax.annotate("", xy=(I_RFO * 1.06, gf_48), xytext=(I_ALG * 0.93, gf_48),
                arrowprops=dict(arrowstyle="->", color="#9e3a50", lw=1.1, ls="--"))
    ax.text(I_RFO * 0.89, gf_48 * 1.15, txt_rfo,
            fontsize=7.6, color="#9e3a50", ha="right", va="bottom", bbox=PILL)

    ax.set_xlim(0.25, 35.0)
    ax.set_ylim(1.8, 7500.0)
    ax.xaxis.set_major_locator(FixedLocator([0.5, 1, 2, 5, 10, 20]))
    ax.xaxis.set_major_formatter(FixedFormatter(["0.5", "1", "2", "5", "10", "20"]))
    ax.grid(True, which="major", ls="--", alpha=0.32)
    ax.set_xlabel(r"Arithmetic Intensity $I$ (FLOP/byte)")
    ax.set_ylabel("Attainable Performance (GFLOP/s)")
    ax.set_title("CPU Node FP64 Roofline (DelftBlue compute-p1: 2× Xeon Gold 6248R)")
    ax.legend(loc="upper left", frameon=True, framealpha=0.94)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.savefig(out_path)
    plt.close(fig)


def make_gpu_roofline(out_path: str, strong_only: bool = False) -> None:
    """GPU roofline. strong_only=True (slides) omits the weak-scaling points."""
    fig, ax = plt.subplots(figsize=(8.8, 5.1))

    I = np.logspace(np.log10(0.30), np.log10(26.0), 600)

    # Hardware ceilings
    ax.loglog(I, roofline(I, 8 * 2400.0, 8 * 30000.0), color="#006d77", lw=2.1, ls="--",
              label="8× H100 94GB HBM2e (Helma): 19.2 TB/s, 240 TF/s")
    ax.loglog(I, roofline(I, 2400.0, 30000.0), color="#006d77", lw=1.9, ls="-",
              label="1× H100 94GB HBM2e (Helma): 2.40 TB/s, 30 TF/s")

    ax.loglog(I, roofline(I, 2 * 1935.0, 2 * 9700.0), color="#1d3557", lw=2.0, ls="--",
              label="2× A100 80GB PCIe (DelftBlue): 3.87 TB/s, 19.4 TF/s")
    ax.loglog(I, roofline(I, 1935.0, 9700.0), color="#2a6f97", lw=1.9, ls="-",
              label="1× A100 80GB PCIe (DelftBlue): 1.94 TB/s, 9.7 TF/s")

    ax.loglog(I, roofline(I, 2 * 241.9, 2 * 1257.0), color="#d95f02", lw=1.7, ls="--",
              label="2× MIG 1g.10gb (DelftBlue): 484 GB/s, 2.51 TF/s")
    ax.loglog(I, roofline(I, 241.9, 1257.0), color="#d95f02", lw=1.9, ls="-",
              label="1× MIG 1g.10gb (DelftBlue): 242 GB/s, 1.26 TF/s")
    ax.loglog(I, roofline(I, 213.1, 1257.0), color="#d95f02", lw=1.2, ls=":",
              label="1× MIG empirical STREAM Triad: 213 GB/s")

    # Vertical I_alg line
    ax.axvline(I_ALG, color="#555555", ls=":", lw=1.3, zorder=1)
    ax.text(I_ALG * 0.90, 560.0, r"$I_{\mathrm{alg}} = 0.99$ FLOP/B",
            rotation=90, va="center", ha="right", fontsize=8.0, color="#444444", bbox=PILL)

    # Ridge markers placed cleanly in open right-hand whitespace
    ax.scatter([5.01], [9700.0], color="#2a6f97", s=40, zorder=5)
    ax.annotate(r"A100 ridge $I^* = 5.0$",
                xy=(5.15, 9400.0), xytext=(11.5, 5200.0),
                fontsize=8.2, color="#2a6f97", bbox=PILL,
                arrowprops=dict(arrowstyle="->", color="#2a6f97", lw=0.95))

    ax.scatter([12.5], [30000.0], color="#006d77", s=40, zorder=5)
    ax.annotate(r"H100 ridge $I^* = 12.5$",
                xy=(12.5, 31500.0), xytext=(11.5, 68000.0),
                fontsize=8.2, color="#006d77", bbox=PILL,
                arrowprops=dict(arrowstyle="->", color="#006d77", lw=0.95))

    # Measured GPU points (compact labels with white pills, well left of right-side ridge annotations)
    pts = [
        (87544.3, "s", "#006d77",
         r"8× H100 weak ($11314{\times}2828$): 12,431 GF/s (65.7%)", 23000.0),
        (78612.5, "D", "#2a9d8f",
         r"8× H100 strong ($8000{\times}2000$): 11,163 GF/s (59.0%)", 11200.0),
        (44905.4, "^", "#52b788",
         r"4× H100 strong ($8000{\times}2000$): 6,377 GF/s (67.4%)", 5400.0),
        (18081.0, "s", "#1d3557",
         r"2× A100 ($8000{\times}2000$): 2,568 GF/s (67.3%)", 2600.0),
        (12885.0, "o", "#006d77",
         r"1× H100 ($8000{\times}2000$): 1,830 GF/s (77.3%)", 1420.0),
        (9858.0,  "o", "#2a6f97",
         r"1× A100 ($8000{\times}2000$): 1,400 GF/s (73.4%)", 780.0),
        (2709.2,  "s", "#d95f02",
         r"2× MIG weak ($8000{\times}4000$): 385 GF/s (80.6%)", 390.0),
        (1352.0,  "o", "#f48c06",
         r"1× MIG SoA ($8000{\times}2000$): 192 GF/s (80.5% / 91.3% STREAM)", 195.0),
        (770.8,   "v", "#e63946",
         r"1× MIG AoS ($8000{\times}2000$): 109 GF/s (45.9%; 1.75× slower)", 95.0),
    ]

    if strong_only:
        pts = [p for p in pts if " weak " not in p[3]]

    for mlups, mk, col, lbl, ly in pts:
        gf = mlups_to_gflops(mlups)
        ax.scatter([I_ALG], [gf], marker=mk, color=col, edgecolor="black",
                   linewidth=0.75, s=50, zorder=6)
        ax.annotate(lbl, xy=(I_ALG * 1.05, gf), xytext=(1.42, ly),
                    fontsize=7.6, va="center", color="#1a1a1a", bbox=PILL, zorder=7,
                    arrowprops=dict(arrowstyle="-", color="#666666", lw=0.7))

    ax.set_xlim(0.30, 26.0)
    ax.set_ylim(55.0, 420000.0)
    ax.xaxis.set_major_locator(FixedLocator([0.5, 1, 2, 5, 10, 20]))
    ax.xaxis.set_major_formatter(FixedFormatter(["0.5", "1", "2", "5", "10", "20"]))
    ax.grid(True, which="major", ls="--", alpha=0.32)
    ax.set_xlabel(r"Algorithmic Arithmetic Intensity $I_{\mathrm{alg}}$ (FLOP/byte)")
    ax.set_ylabel("Attainable Performance (GFLOP/s)")
    ax.set_title("GPU FP64 Roofline (DelftBlue A100 / MIG 1g.10gb & Helma 1-8× H100 94GB)")
    ax.legend(loc="upper left", fontsize=7.0, frameon=True, framealpha=0.94)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.savefig(out_path)
    plt.close(fig)


if __name__ == "__main__":
    make_cpu_roofline("docs/roofline_cpu.pdf")
    make_gpu_roofline("docs/roofline_gpu.pdf")
    print("Regenerated docs/roofline_cpu.pdf and docs/roofline_gpu.pdf")
