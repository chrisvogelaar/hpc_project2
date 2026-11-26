#!/usr/bin/env python3
"""
Plot the |u| field written by lbm_mpi (velocity.dat: ny lines of nx values).

Usage:
    python3 plot_velocity.py                       # velocity.dat -> velocity.png
    python3 plot_velocity.py data.dat out.png      # custom input / output
    python3 plot_velocity.py velocity.dat out.png --title "Re=100, 4 ranks"
"""
import argparse

import matplotlib
matplotlib.use("Agg")          # no screen needed (works on DelftBlue)
import matplotlib.pyplot as plt
import numpy as np


def main():
    p = argparse.ArgumentParser(description="Plot LBM velocity magnitude.")
    p.add_argument("infile", nargs="?", default="velocity.dat")
    p.add_argument("outfile", nargs="?", default="velocity.png")
    p.add_argument("--title", default=None)
    p.add_argument("--dpi", type=int, default=150)
    args = p.parse_args()

    u = np.loadtxt(args.infile)              # shape (ny, nx)
    ny, nx = u.shape
    solid = u == 0.0                         # cylinder and walls are written as 0

    fig, ax = plt.subplots(figsize=(10, 10 * ny / nx + 0.8))
    im = ax.imshow(np.ma.masked_where(solid, u), origin="lower",
                   cmap="viridis", interpolation="nearest")
    ax.imshow(np.ma.masked_where(~solid, solid), origin="lower",
              cmap="Greys", vmin=0, vmax=1.5, interpolation="nearest")  # solid in gray

    fig.colorbar(im, ax=ax, label=r"$|\mathbf{u}|$ (lattice units)",
                 fraction=0.025, pad=0.02)
    ax.set_xlabel("x (cells)")
    ax.set_ylabel("y (cells)")
    ax.set_title(args.title or f"Velocity magnitude ({nx} x {ny})")
    fig.tight_layout()
    fig.savefig(args.outfile, dpi=args.dpi)
    print(f"saved {args.outfile}  (max |u| = {u.max():.4f})")


if __name__ == "__main__":
    main()