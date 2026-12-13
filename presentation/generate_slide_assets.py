"""Generate all high-DPI PNG visual assets for the Marp presentation (presentation/assets/)."""

import pathlib
import shutil
import sys
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches

# Reuse our verified Roofline and AoS/SoA generators directly for PNG output
REPO = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "benchmarks"))
import generate_rooflines as gr  # noqa: E402
import generate_cpu_cache_plot as gccp  # noqa: E402

ASSETS = REPO / "presentation" / "assets"
ASSETS.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 9.5,
    "axes.titlesize": 11.2,
    "axes.labelsize": 10.0,
    "legend.fontsize": 8.4,
    "xtick.labelsize": 8.8,
    "ytick.labelsize": 8.8,
    "figure.dpi": 240,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.08,
})


def make_d2q9_decomposition():
    """Left: D2Q9 velocity stencil (highlighting crossing directions). Right: 1D slab halo exchange."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.6), gridspec_kw={"width_ratios": [1.0, 1.35], "wspace": 0.18})

    # --- Left: D2Q9 stencil ---
    ax1.set_xlim(-1.55, 1.55)
    ax1.set_ylim(-1.55, 1.55)
    ax1.set_aspect("equal")
    ax1.axis("off")
    ax1.set_title("D2Q9 Discrete Velocities", fontweight="bold", color="#0c2d48", pad=6)

    vecs = [
        (0, 0, 0, "#555555"),
        (1, 1, 0, "#457b9d"),
        (2, 0, 1, "#2a9d8f"),   # up-crossing
        (3, -1, 0, "#457b9d"),
        (4, 0, -1, "#e76f51"),  # down-crossing
        (5, 1, 1, "#2a9d8f"),   # up-crossing
        (6, -1, 1, "#2a9d8f"),  # up-crossing
        (7, -1, -1, "#e76f51"), # down-crossing
        (8, 1, -1, "#e76f51"),  # down-crossing
    ]
    # Grid box
    ax1.add_patch(patches.Rectangle((-1.05, -1.05), 2.1, 2.1, fill=False, ec="#cccccc", ls="--", lw=1.0))
    for i, dx, dy, col in vecs:
        if i == 0:
            ax1.scatter([0], [0], s=85, color="#0c2d48", zorder=6)
            ax1.text(-0.28, 0.18, r"$c_0$", fontsize=8.5, fontweight="bold", color="#0c2d48")
        else:
            ax1.annotate("", xy=(dx, dy), xytext=(0, 0),
                         arrowprops=dict(arrowstyle="-|>", color=col, lw=2.0, mutation_scale=13))
            ax1.text(dx * 1.24, dy * 1.24, rf"$f_{i}$", ha="center", va="center",
                     fontsize=9.2, fontweight="bold", color=col)

    ax1.text(0, -1.48, "Green: 3 upward halos   |   Coral: 3 downward halos",
             ha="center", va="center", fontsize=7.8, color="#333333")

    # --- Right: 1D horizontal slab decomposition ---
    ax2.set_xlim(0, 11.2)
    ax2.set_ylim(0, 6.2)
    ax2.axis("off")
    ax2.set_title("1D Horizontal Slab Decomposition & Selective 3-Pop Halos", fontweight="bold", color="#0c2d48", pad=6)

    slabs = [
        (0.4, 1.5, "#dceefb", "#1d3557", "Rank 0 (GPU 0):  rows 1 .. ny/P", 4.3),
        (2.3, 1.5, "#e0f2f1", "#006d77", "Rank 1 (GPU 1):  interior slab", 4.7),
        (4.2, 1.5, "#fef3c7", "#92400e", "Rank P-1 (GPU P-1):  top slab", 4.3),
    ]
    for y, h, fc, ec, lbl, tx in slabs:
        ax2.add_patch(patches.FancyBboxPatch((0.7, y), 7.2, h, boxstyle="round,pad=0.04,rounding_size=0.12",
                                             facecolor=fc, edgecolor=ec, lw=1.4))
        ax2.add_patch(patches.Rectangle((0.7, y + h - 0.24), 7.2, 0.24, fc=ec, alpha=0.14, ec="none"))
        ax2.add_patch(patches.Rectangle((0.7, y), 7.2, 0.24, fc=ec, alpha=0.14, ec="none"))
        ax2.text(tx, y + h / 2, lbl, ha="center", va="center", fontsize=8.4, fontweight="bold", color=ec)

    # Cylinder icon cleanly placed on left of Rank 1 without overlapping text
    ax2.add_patch(patches.Circle((1.35, 3.05), 0.36, fc="#333333", ec="black", lw=1.0, zorder=5))
    ax2.text(1.35, 3.05, "cyl.", ha="center", va="center", fontsize=6.8, color="white", fontweight="bold", zorder=6)

    # Halo exchange arrows with generous spacing
    ax2.annotate("", xy=(8.35, 2.55), xytext=(8.35, 1.72),
                 arrowprops=dict(arrowstyle="-|>", color="#2a9d8f", lw=2.2))
    ax2.text(8.52, 2.13, r"$f_{2,5,6}$" + "\n(3Nx b)", va="center", fontsize=7.8, fontweight="bold", color="#2a9d8f")

    ax2.annotate("", xy=(10.10, 1.72), xytext=(10.10, 2.55),
                 arrowprops=dict(arrowstyle="-|>", color="#e76f51", lw=2.2))
    ax2.text(10.28, 2.13, r"$f_{4,7,8}$", va="center", fontsize=7.8, fontweight="bold", color="#e76f51")

    ax2.annotate("", xy=(8.35, 4.45), xytext=(8.35, 3.62),
                 arrowprops=dict(arrowstyle="-|>", color="#2a9d8f", lw=2.2))
    ax2.annotate("", xy=(10.10, 3.62), xytext=(10.10, 4.45),
                 arrowprops=dict(arrowstyle="-|>", color="#e76f51", lw=2.2))

    # Walls
    ax2.text(4.3, 5.90, "Top no-slip wall (bounce-back ghost row)", ha="center", fontsize=7.8, color="#555555", style="italic")
    ax2.text(4.3, 0.12, "Bottom no-slip wall (bounce-back ghost row)", ha="center", fontsize=7.8, color="#555555", style="italic")
    ax2.text(0.28, 3.05, "Inlet\n(eq.)", ha="center", va="center", fontsize=7.6, color="#1d3557", rotation=90)

    fig.savefig(ASSETS / "d2q9_decomposition.png")
    plt.close(fig)


def make_cpu_scaling():
    """Two-panel CPU strong (1600x400) and weak (1600x100P) scaling plot."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.55), gridspec_kw={"wspace": 0.28})

    P_s = np.array([1, 2, 4, 6, 8, 10, 12, 14, 16, 32, 48])
    S_s = np.array([1.00, 1.99, 3.92, 5.75, 7.57, 9.33, 11.18, 12.67, 14.26, 23.84, 32.97])

    ax1.plot(P_s, P_s, "--", color="#888888", lw=1.4, label="Ideal linear (S = P)")
    ax1.plot(P_s, S_s, "-o", color="#1b4965", lw=2.2, ms=5.5, label="Measured S(P) [1600×400]")
    for p, s, eff, dx, dy in [(8, 7.57, "95%", 1.5, -4.5), (16, 14.26, "89%", 1.5, -5.0),
                              (32, 23.84, "75%", -6.5, 4.5), (48, 32.97, "69%", -12.5, 4.5)]:
        ax1.annotate(f"{s:.1f}× ({eff})", xy=(p, s), xytext=(p + dx, s + dy),
                     fontsize=8.0, color="#1b4965", fontweight="bold",
                     arrowprops=dict(arrowstyle="->", color="#555555", lw=0.8))
    ax1.set_title("CPU Strong Scaling (1600×400, 5k steps)", fontweight="bold", color="#0c2d48")
    ax1.set_xlabel("MPI Ranks P (1 compute-p1 node)")
    ax1.set_ylabel("Speedup S(P) = T(1)/T(P)")
    ax1.set_xticks([1, 8, 16, 24, 32, 48])
    ax1.grid(True, ls="--", alpha=0.35)
    ax1.legend(loc="upper left", frameon=True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Right: Weak scaling efficiency vs P
    P_w = np.array([1, 2, 4, 8, 12, 16, 32, 48])
    E_w = np.array([100.0, 98.9, 97.0, 95.2, 93.7, 87.6, 63.7, 59.6])
    E_s_match = np.array([100.0, 99.7, 97.9, 94.6, 93.2, 89.1, 74.5, 68.7])

    ax2.axhline(100.0, ls="--", color="#888888", lw=1.2)
    ax2.plot(P_w, E_s_match, "-o", color="#1b4965", lw=2.0, ms=5.2, label="Strong eff. E(P) [1600×400]")
    ax2.plot(P_w, E_w, "-s", color="#e76f51", lw=2.2, ms=5.5, label="Weak eff. E_weak [1600×100P]")
    ax2.axvline(24, ls=":", color="#666666", lw=1.1)
    ax2.text(24.8, 52.0, "Socket 1 -> 2\n(DRAM sat.)", fontsize=7.8, color="#555555")
    ax2.annotate("59.6% (847 MLUPS)", xy=(48, 59.6), xytext=(28, 46.5),
                 fontsize=8.0, color="#c0392b", fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color="#c0392b", lw=0.8))
    ax2.set_title("CPU Strong vs. Weak Efficiency", fontweight="bold", color="#0c2d48")
    ax2.set_xlabel("MPI Ranks P")
    ax2.set_ylabel("Parallel Efficiency (%)")
    ax2.set_ylim(42, 112)
    ax2.set_xticks([1, 8, 16, 24, 32, 48])
    ax2.grid(True, ls="--", alpha=0.35)
    ax2.legend(loc="upper right", fontsize=7.6, frameon=True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.savefig(ASSETS / "cpu_scaling.png")
    plt.close(fig)


def make_gpu_delftblue():
    """Two-panel DelftBlue GPU results: (L) Cross-platform apples-to-apples + 1 vs 2 GPUs; (R) SoA vs AoS & block sweep."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.55), gridspec_kw={"wspace": 0.30})

    # Left: Throughput comparison on 4000x1000 & 8000x2000 (log/linear bar chart)
    labels = ["CPU 48c\n(4k×1k)", "1× MIG\n(4k×1k)", "2× MIG\n(8k×2k)", "1× A100\n(4k×1k)", "1× A100\n(8k×2k)", "2× A100\n(8k×2k)"]
    vals = [682.5, 1335, 2673, 9304, 9858, 18081]
    cols = ["#457b9d", "#f48c06", "#d95f02", "#2a6f97", "#1d3557", "#0c2d48"]
    x = np.arange(len(labels))
    bars = ax1.bar(x, vals, color=cols, width=0.62, edgecolor="#222222", lw=0.7)
    for b, v in zip(bars, vals):
        ax1.text(b.get_x() + b.get_width() / 2, v + 380, f"{v:,.0f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax1.annotate("13.6× vs.\n48 CPU cores", xy=(3, 9304), xytext=(0.45, 13200),
                 fontsize=8.2, fontweight="bold", color="#1d3557",
                 arrowprops=dict(arrowstyle="->", color="#1d3557", lw=1.1))
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=7.6)
    ax1.set_ylabel("Throughput (MLUPS)")
    ax1.set_ylim(0, 21200)
    ax1.set_title("DelftBlue Throughput (CPU vs. MIG vs. A100)", fontweight="bold", color="#0c2d48")
    ax1.grid(True, axis="y", ls="--", alpha=0.35)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Right: MIG ablations (SoA vs AoS + ghost-row elimination + block=512 penalty)
    abl_labels = ["1-GPU\nno-ghost\n(b=512)", "1-GPU\nno-ghost\n(b=128)", "Modular\nAoS\n(1 MIG)", "Modular\nSoA\n(1 MIG)", "Modular\nAoS\n(2 MIG)", "Modular\nSoA\n(2 MIG)"]
    abl_vals = [752.9, 907.9, 770.8, 1351.0, 1527.1, 2669.9]
    abl_cols = ["#b56576", "#6d597a", "#e76f51", "#2a9d8f", "#e76f51", "#2a9d8f"]
    x2 = np.arange(len(abl_labels))
    bars2 = ax2.bar(x2, abl_vals, color=abl_cols, width=0.60, edgecolor="#222222", lw=0.7)
    for b, v in zip(bars2, abl_vals):
        ax2.text(b.get_x() + b.get_width() / 2, v + 55, f"{v:,.0f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax2.annotate("1.75× SoA\nvs. AoS", xy=(3, 1351), xytext=(1.55, 2050),
                 fontsize=8.0, fontweight="bold", color="#1b6b63",
                 arrowprops=dict(arrowstyle="->", color="#1b6b63", lw=1.0))
    ax2.annotate("+49% ghost-row\nbranch elim.", xy=(3, 1351), xytext=(0.1, 1550),
                 fontsize=7.6, fontweight="bold", color="#4a4e69",
                 arrowprops=dict(arrowstyle="->", color="#4a4e69", lw=0.9))
    ax2.set_xticks(x2)
    ax2.set_xticklabels(abl_labels, fontsize=7.4)
    ax2.set_ylabel("Throughput (MLUPS, 8000×2000)")
    ax2.set_ylim(0, 3150)
    ax2.set_title("GPU Kernel Ablations on MIG 1g.10gb", fontweight="bold", color="#0c2d48")
    ax2.grid(True, axis="y", ls="--", alpha=0.35)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.savefig(ASSETS / "gpu_delftblue.png")
    plt.close(fig)


def make_gpu_h100_scaling():
    """Two-panel Helma 1-8 H100 strong and weak scaling plot highlighting overlap & split=x/y."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.55), gridspec_kw={"wspace": 0.26})

    P = np.array([1, 2, 4, 8])
    ideal_s = P * 12.885
    y0_s = np.array([12.885, 23.975, 44.231, 75.392])
    x0_s = np.array([12.880, 23.741, 44.089, 77.556])
    y1_s = np.array([12.844, 24.403, 44.813, 78.613])

    ax1.plot(P, ideal_s, "--", color="#888888", lw=1.3, label="Ideal linear")
    ax1.plot(P, y0_s, "-s", color="#e76f51", lw=1.9, ms=5.5, label="split=y, ovl=0 (73.1% @ 8)")
    ax1.plot(P, x0_s, "-^", color="#457b9d", lw=1.9, ms=5.5, label="split=x, ovl=0 (75.2% @ 8)")
    ax1.plot(P, y1_s, "-o", color="#006d77", lw=2.3, ms=6.0, label="split=y, ovl=1 (76.3% @ 8)")
    ax1.axvline(4.5, ls=":", color="#666666", lw=1.1)
    ax1.text(4.7, 12, "2 nodes\n(inter-node)", fontsize=7.8, color="#555555")
    ax1.annotate("+4.3% overlap\n78.6 GLUPS", xy=(8, 78.61), xytext=(5.1, 34.0),
                 fontsize=8.0, fontweight="bold", color="#006d77",
                 arrowprops=dict(arrowstyle="->", color="#006d77", lw=1.0))
    ax1.set_title("Helma H100 Strong Scaling (8000×2000)", fontweight="bold", color="#0c2d48")
    ax1.set_xlabel("Number of H100 94GB GPUs (P)")
    ax1.set_ylabel("Throughput (GLUPS)")
    ax1.set_xticks([1, 2, 4, 8])
    ax1.set_ylim(0, 108)
    ax1.grid(True, ls="--", alpha=0.35)
    ax1.legend(loc="upper left", fontsize=7.6, frameon=True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Right: Weak scaling (4M cells/GPU, 40k steps)
    ideal_w = P * 12.071
    y0_w = np.array([12.071, 22.434, 43.807, 86.151])
    y1_w = np.array([11.783, 22.628, 44.579, 87.544])

    ax2.plot(P, ideal_w, "--", color="#888888", lw=1.3, label="Ideal weak scaling")
    ax2.plot(P, y0_w, "-s", color="#e76f51", lw=1.9, ms=5.5, label="split=y, ovl=0 (89.2% @ 8)")
    ax2.plot(P, y1_w, "-o", color="#006d77", lw=2.3, ms=6.0, label="split=y, ovl=1 (90.7% @ 8)")
    ax2.axvline(4.5, ls=":", color="#666666", lw=1.1)
    ax2.annotate("87.5 GLUPS (12.6 TB/s)\n90.7% weak eff.", xy=(8, 87.54), xytext=(4.5, 32.0),
                 fontsize=8.0, fontweight="bold", color="#006d77",
                 arrowprops=dict(arrowstyle="->", color="#006d77", lw=1.0))
    ax2.set_title("Helma H100 Weak Scaling (4M cells/GPU)", fontweight="bold", color="#0c2d48")
    ax2.set_xlabel("Number of H100 94GB GPUs (P)")
    ax2.set_ylabel("Throughput (GLUPS)")
    ax2.set_xticks([1, 2, 4, 8])
    ax2.set_ylim(0, 108)
    ax2.grid(True, ls="--", alpha=0.35)
    ax2.legend(loc="upper left", fontsize=7.6, frameon=True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.savefig(ASSETS / "gpu_h100_scaling.png")
    plt.close(fig)


def make_overlap_timeline():
    """Clean schematic timeline of non-overlapped vs. dual-stream overlapped step (Algorithm 4)."""
    fig, ax = plt.subplots(figsize=(9.0, 2.7))
    ax.set_xlim(0, 10.6)
    ax.set_ylim(0, 3.6)
    ax.axis("off")

    def bar(x, y, w, h, text, fc, tc="white"):
        ax.add_patch(patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                            facecolor=fc, edgecolor="#222222", lw=0.8))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8.0, color=tc, fontweight="bold")

    # Top row: Without overlap
    ax.text(0.0, 3.12, "Without overlap (overlap = 0):  serialized halo -> compute", fontsize=9.3, fontweight="bold", color="#9b2226")
    y_no = 2.35
    bar(0.0,  y_no, 0.75, 0.58, "Pack", "#e76f51")
    bar(0.80, y_no, 1.85, 0.58, "MPI_Sendrecv\n(halo)", "#c0392b")
    bar(2.70, y_no, 0.65, 0.58, "Unpk", "#e76f51")
    bar(3.40, y_no, 6.20, 0.58, "lbm_step (all rows 1..ny_loc) + outlet", "#1d3557")
    ax.annotate("", xy=(9.65, 2.20), xytext=(0.0, 2.20), arrowprops=dict(arrowstyle="<->", color="#555555", lw=0.9))
    ax.text(9.80, 2.64, r"$T_{\mathrm{no\,ovl}}$", fontsize=8.8, fontweight="bold", color="#9b2226", va="center")

    # Bottom rows: Dual-stream overlap
    ax.text(0.0, 1.65, "With dual-stream overlap (overlap = 1):  s_halo runs concurrently with interior s_comp", fontsize=9.3, fontweight="bold", color="#006d77")
    ax.text(0.0, 1.24, "s_halo:", fontsize=8.2, fontweight="bold", color="#c0392b", va="center")
    bar(0.95, 0.96, 0.75, 0.52, "Pack", "#e76f51")
    bar(1.75, 0.96, 1.85, 0.52, "MPI_Irecv/Isend\n+ Waitall", "#c0392b")
    bar(3.65, 0.96, 0.65, 0.52, "Unpk", "#e76f51")

    ax.text(0.0, 0.52, "s_comp:", fontsize=8.2, fontweight="bold", color="#006d77", va="center")
    bar(0.95, 0.24, 5.45, 0.52, "lbm_step (interior rows 2..ny_loc-1)", "#2a9d8f")
    bar(6.45, 0.24, 0.95, 0.52, "Edge\n+ out", "#1d3557")

    # Event sync arrow
    ax.annotate("", xy=(6.45, 0.78), xytext=(4.30, 0.98),
                arrowprops=dict(arrowstyle="->", color="#333333", lw=1.1, ls="--"))
    ax.text(5.45, 1.08, "e_halo ready", fontsize=7.6, color="#333333", style="italic")

    # Time saved bracket
    ax.annotate("", xy=(9.65, 0.50), xytext=(7.55, 0.50),
                arrowprops=dict(arrowstyle="<->", color="#006d77", lw=1.4))
    ax.text(8.75, 0.80, "Hidden halo\n(up to +4.3% @ 8 H100s)", ha="center", va="bottom",
            fontsize=7.9, fontweight="bold", color="#006d77")

    fig.savefig(ASSETS / "overlap_timeline.png")
    plt.close(fig)


def main():
    # 1. Copy velocity_cpu.png
    shutil.copy2(REPO / "docs" / "velocity_cpu.png", ASSETS / "velocity_cpu.png")

    # 2. Render Roofline & CPU cache-residency PNGs using the exact same verified functions
    gr.make_cpu_roofline(str(ASSETS / "roofline_cpu.png"), rfo_on_largest_grid=True)
    gr.make_gpu_roofline(str(ASSETS / "roofline_gpu.png"), strong_only=True)
    gccp.make_cpu_cache_plot(ASSETS / "cpu_cache_scaling.png")

    # 3. Render AoS vs SoA diagram as PNG
    code = (REPO / "benchmarks" / "generate_aos_soa_diagram.py").read_text(encoding="utf-8")
    code = code.replace('docs/aos_vs_soa.pdf', str(ASSETS / "aos_vs_soa.png").replace("\\", "/"))
    exec(compile(code, "generate_aos_soa_diagram.py", "exec"), {})

    # 4. Generate dedicated slide visuals
    make_d2q9_decomposition()
    make_cpu_scaling()
    make_gpu_delftblue()
    make_gpu_h100_scaling()
    make_overlap_timeline()

    print("Generated slide assets in", ASSETS)
    for p in sorted(ASSETS.glob("*.png")):
        print(f"  {p.name} ({p.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
