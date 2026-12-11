#!/usr/bin/env python3
"""
Plot the benchmark results of bench_scaling.sh and bench_blocksize.sh.

Usage:
    python3 plot_scaling.py scaling_<jobid>.csv [more.csv ...]      -> scaling.png
    python3 plot_scaling.py --blocksize blocksize_<jobid>.csv         -> blocksize.png
    (both can be given in one call)

scaling.png, 2 x 2 panels:
    strong scaling: total MLUPS vs GPUs (+ ideal)  | parallel efficiency
    weak scaling:   MLUPS per GPU vs GPUs (+ ideal) | weak efficiency
  colour = layout + split, solid line = overlap on, dashed = overlap off.
  Points = mean of the repeats, error bars = min..max of the repeats.
  Efficiency is relative to P = 1 of the same configuration.
Also prints the table of means, so the numbers are available as text.
"""
import argparse
import csv
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# categorical palette, fixed order (colour-blind validated); identity is also
# carried by marker shape and line style, so colour is never the only cue
COLORS  = {("soa", "y"): "#257de0", ("soa", "x"): "#f47230",
           ("aos", "y"): "#00b894", ("aos", "x"): "#f2a600"}
MARKERS = {("soa", "y"): "o", ("soa", "x"): "s",
           ("aos", "y"): "^", ("aos", "x"): "D"}
INK, GRID = "#333333", "#e5e5e5"


def read_csv(paths):
    rows = []
    for p in paths:
        with open(p) as f:
            rows += list(csv.DictReader(f))
    return rows


def style_axes(ax, title, ylabel, gpus):
    ax.set_title(title, fontsize=11, color=INK, loc="left")
    ax.set_xlabel("GPUs", color=INK)
    ax.set_ylabel(ylabel, color=INK)
    ax.set_xscale("log", base=2)
    ax.set_xticks(gpus)
    ax.set_xticklabels([str(g) for g in gpus])
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=INK)


def plot_scaling(rows, out="scaling.png"):
    # mlups[(scaling, layout, split, overlap)][P] -> list of values
    data = defaultdict(lambda: defaultdict(list))
    for r in rows:
        key = (r["scaling"], r["layout"], r["split"], int(r["overlap"]))
        data[key][int(r["P"])].append(float(r["mlups"]))

    gpus = sorted({int(r["P"]) for r in rows})
    fig, axes = plt.subplots(2, 2, figsize=(11, 8.5))
    panels = {
        ("strong", "abs"): (axes[0, 0], "Strong scaling (8000 x 2000)", "total MLUPS"),
        ("strong", "eff"): (axes[0, 1], "Strong scaling: parallel efficiency", "efficiency"),
        ("weak", "abs"):   (axes[1, 0], "Weak scaling (~4M cells per GPU)", "MLUPS per GPU"),
        ("weak", "eff"):   (axes[1, 1], "Weak scaling: efficiency", "efficiency"),
    }

    print(f"{'scaling':7} {'layout':6} {'split':5} {'ovl':3} " +
          " ".join(f"{'P='+str(g):>10}" for g in gpus) + "   (mean MLUPS)")

    for (sc, lay, spl, ovl), byP in sorted(data.items()):
        Ps = [p for p in gpus if p in byP]
        mean = np.array([np.mean(byP[p]) for p in Ps])
        lo   = np.array([np.min(byP[p]) for p in Ps])
        hi   = np.array([np.max(byP[p]) for p in Ps])
        Parr = np.array(Ps, dtype=float)
        print(f"{sc:7} {lay:6} {spl:5} {ovl:3} " +
              " ".join(f"{np.mean(byP[p]):10.1f}" if p in byP else f"{'-':>10}" for p in gpus))

        kw = dict(color=COLORS[(lay, spl)], marker=MARKERS[(lay, spl)],
                  linestyle="-" if ovl else "--", linewidth=2, markersize=7,
                  markeredgecolor="white", markeredgewidth=1.2,
                  label=f"{lay.upper()}, split {spl}, overlap {'on' if ovl else 'off'}")

        if sc == "strong":
            ax = panels[("strong", "abs")][0]
            ax.errorbar(Parr, mean, yerr=[mean - lo, hi - mean], capsize=3, **kw)
            if 1 in byP:
                eff = mean / (np.mean(byP[1]) * Parr)
                panels[("strong", "eff")][0].plot(Parr, eff, **kw)
        else:
            ax = panels[("weak", "abs")][0]
            ax.errorbar(Parr, mean / Parr, yerr=[(mean - lo) / Parr, (hi - mean) / Parr],
                        capsize=3, **kw)
            if 1 in byP:
                eff = (mean / Parr) / np.mean(byP[1])
                panels[("weak", "eff")][0].plot(Parr, eff, **kw)

    # ideal lines, based on the best configuration at P = 1
    for sc in ("strong", "weak"):
        base = [np.mean(v[1]) for k, v in data.items() if k[0] == sc and 1 in v]
        if base:
            b = max(base)
            g = np.array(gpus, dtype=float)
            ax = panels[(sc, "abs")][0]
            ax.plot(g, b * g if sc == "strong" else np.full_like(g, b),
                    color="#9c9c9c", linestyle=":", linewidth=1.5, label="ideal (best at P=1)")
        panels[(sc, "eff")][0].axhline(1.0, color="#9c9c9c", linestyle=":", linewidth=1.5)

    for (sc, kind), (ax, title, ylabel) in panels.items():
        style_axes(ax, title, ylabel, gpus)
        if kind == "eff":
            ax.set_ylim(0, 1.15)
        else:
            ax.set_ylim(bottom=0)

    # legend built by hand, so the line style (overlap) is shown correctly
    from matplotlib.lines import Line2D
    handles = []
    for lay in ("soa", "aos"):
        for spl in ("y", "x"):
            for ovl in (1, 0):
                if any(k[1:] == (lay, spl, ovl) for k in data):
                    handles.append(Line2D([], [], color=COLORS[(lay, spl)],
                        marker=MARKERS[(lay, spl)], linestyle="-" if ovl else "--",
                        linewidth=2, markersize=7, markeredgecolor="white",
                        label=f"{lay.upper()}, split {spl}, overlap {'on' if ovl else 'off'}"))
    handles.append(Line2D([], [], color="#9c9c9c", linestyle=":", linewidth=1.5,
                          label="ideal (best at P=1)"))
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=9,
               handlelength=4)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(out, dpi=200)
    print(f"saved {out}")


def plot_blocksize(rows, out="blocksize.png"):
    data = defaultdict(lambda: defaultdict(list))
    for r in rows:
        data[r["layout"]][int(r["block"])].append(float(r["mlups"]))

    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    print(f"{'layout':6} {'block':>6} {'MLUPS':>10}")
    for lay, slot in (("soa", ("soa", "y")), ("aos", ("aos", "y"))):
        if lay not in data:
            continue
        B = sorted(data[lay])
        mean = np.array([np.mean(data[lay][b]) for b in B])
        lo   = np.array([np.min(data[lay][b]) for b in B])
        hi   = np.array([np.max(data[lay][b]) for b in B])
        for b, m in zip(B, mean):
            print(f"{lay:6} {b:6d} {m:10.1f}")
        ax.errorbar(B, mean, yerr=[mean - lo, hi - mean], capsize=3,
                    color=COLORS[slot], marker=MARKERS[slot], linewidth=2, markersize=7,
                    markeredgecolor="white", markeredgewidth=1.2, label=lay.upper())
        best = B[int(np.argmax(mean))]
        ax.annotate(f"best: {best}", (best, mean.max()), textcoords="offset points",
                    xytext=(0, 8), ha="center", fontsize=9, color=INK)
    style_axes(ax, "Threads per block (1 GPU, 8000 x 2000)", "MLUPS",
               sorted({b for d in data.values() for b in d}))
    ax.set_xlabel("threads per block", color=INK)
    top = max(np.max(list(map(np.mean, d.values()))) for d in data.values())
    ax.set_ylim(0, 1.15 * top)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    print(f"saved {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Plot LBM benchmark results.")
    ap.add_argument("scaling_csv", nargs="*", help="CSV file(s) from bench_scaling.sh")
    ap.add_argument("--blocksize", help="CSV file from bench_blocksize.sh")
    ap.add_argument("--out", default="scaling.png")
    args = ap.parse_args()
    if args.scaling_csv:
        plot_scaling(read_csv(args.scaling_csv), args.out)
    if args.blocksize:
        plot_blocksize(read_csv([args.blocksize]))
    if not args.scaling_csv and not args.blocksize:
        ap.print_help()