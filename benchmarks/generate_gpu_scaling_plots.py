"""Regenerate docs/gpu_scaling_a100.pdf and docs/gpu_scaling_mig.pdf with clean legend clearance."""

import csv
import pathlib
import statistics
import numpy as np
import matplotlib.pyplot as plt

REPO = pathlib.Path(__file__).resolve().parent.parent

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10.0,
    "axes.titlesize": 12.0,
    "axes.labelsize": 10.8,
    "legend.fontsize": 9.4,
    "xtick.labelsize": 10.0,
    "ytick.labelsize": 9.6,
    "figure.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.08,
})


def load_stats(csv_path: pathlib.Path):
    rows = {}
    with csv_path.open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            key = (int(r["nx"]), int(r["ny"]), int(r["steps"]), int(r["gpus"]))
            rows.setdefault(key, []).append((float(r["time_s"]), float(r["mlups"])))
    stats = {}
    for k, vals in rows.items():
        ts = [v[0] for v in vals]
        ms = [v[1] for v in vals]
        stats[k] = {
            "t_mean": statistics.mean(ts),
            "t_sd": statistics.stdev(ts),
            "m_mean": statistics.mean(ms),
            "m_sd": statistics.stdev(ms),
        }
    return stats


def make_bar_plot(
    csv_path: pathlib.Path,
    out_pdf: pathlib.Path,
    title: str,
    lbl_1: str,
    lbl_2: str,
    col_1: str,
    col_2: str,
    txt_col_2: str,
    ylim_top: float,
    y_pad: float,
) -> None:
    st = load_stats(csv_path)
    grids = [
        (4000, 1000, 20000, r"$4000{\times}1000$ (20k steps)"),
        (8000, 2000, 10000, r"$8000{\times}2000$ (10k steps)"),
    ]

    x = np.arange(len(grids))
    width = 0.34

    m1 = [st[(nx, ny, s, 1)]["m_mean"] for nx, ny, s, _ in grids]
    e1 = [st[(nx, ny, s, 1)]["m_sd"] for nx, ny, s, _ in grids]
    m2 = [st[(nx, ny, s, 2)]["m_mean"] for nx, ny, s, _ in grids]
    e2 = [st[(nx, ny, s, 2)]["m_sd"] for nx, ny, s, _ in grids]

    fig, ax = plt.subplots(figsize=(7.6, 3.65))

    b1 = ax.bar(
        x - width / 2, m1, width, yerr=e1, capsize=3,
        color=col_1, edgecolor="#1a1a1a", lw=0.8, label=lbl_1, zorder=3,
    )
    b2 = ax.bar(
        x + width / 2, m2, width, yerr=e2, capsize=3,
        color=col_2, edgecolor="#1a1a1a", lw=0.8, label=lbl_2, zorder=3,
    )

    for i, (nx, ny, s, _) in enumerate(grids):
        bw1 = m1[i] * 144.0 / 1000.0
        speedup = st[(nx, ny, s, 1)]["t_mean"] / st[(nx, ny, s, 2)]["t_mean"]
        eff = 100.0 * speedup / 2.0

        ax.text(
            b1[i].get_x() + b1[i].get_width() / 2,
            m1[i] + e1[i] + y_pad,
            f"{m1[i]:,.0f} MLUPS\n({bw1:,.0f} GB/s)",
            ha="center", va="bottom", fontsize=9.2, color="#111111",
        )
        ax.text(
            b2[i].get_x() + b2[i].get_width() / 2,
            m2[i] + e2[i] + y_pad,
            f"{m2[i]:,.0f} MLUPS\n({speedup:.2f}$\\times$, {eff:.0f}% eff.)",
            ha="center", va="bottom", fontsize=9.3, fontweight="bold", color=txt_col_2,
        )

    ax.set_title(title, pad=10)
    ax.set_ylabel("Aggregate Throughput (MLUPS)")
    ax.set_xticks(x)
    ax.set_xticklabels([g[3] for g in grids])
    ax.set_ylim(0, ylim_top)
    ax.grid(True, axis="y", ls="--", alpha=0.35, zorder=0)
    ax.grid(True, axis="x", ls="--", alpha=0.20, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Place legend cleanly in a single horizontal row at top with generous clearance above bar labels
    ax.legend(
        loc="upper center",
        ncol=2,
        frameon=True,
        framealpha=0.95,
        edgecolor="#cccccc",
        bbox_to_anchor=(0.5, 0.99),
    )

    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf)
    plt.close(fig)


if __name__ == "__main__":
    make_bar_plot(
        csv_path=REPO / "2B2_cuda_aware_MPI" / "bench_1565618.csv",
        out_pdf=REPO / "docs" / "gpu_scaling_a100.pdf",
        title="Multi-GPU Scaling on Full NVIDIA A100 80GB PCIe (block = 128)",
        lbl_1="1 GPU",
        lbl_2="2 GPUs (CUDA-aware MPI)",
        col_1="#4292c6",
        col_2="#084594",
        txt_col_2="#08306b",
        ylim_top=24500.0,
        y_pad=420.0,
    )
    make_bar_plot(
        csv_path=REPO / "2B2_cuda_aware_MPI" / "bench_1565640.csv",
        out_pdf=REPO / "docs" / "gpu_scaling_mig.pdf",
        title="Multi-GPU Scaling on A100 MIG 1g.10gb Slices (block = 128)",
        lbl_1="1 MIG slice",
        lbl_2="2 MIG slices (CUDA-aware MPI)",
        col_1="#fd8d3c",
        col_2="#c64b04",
        txt_col_2="#8c2d04",
        ylim_top=3750.0,
        y_pad=65.0,
    )
    print("Regenerated docs/gpu_scaling_a100.pdf and docs/gpu_scaling_mig.pdf")
