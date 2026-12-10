#!/usr/bin/env python3
"""
Pointwise verification of velocity magnitude |u| fields (velocity*.dat)
against the sequential CPU reference (P=1).

Computes over all fluid cells (excluding the circular cylinder mask):
  - Relative discrete L2 error:  ||u - u_ref||_2 / ||u_ref||_2
  - Maximum absolute error:      ||u - u_ref||_inf
  - Maximum velocity magnitude on solid cells (should be 0.0)

Usage:
  python3 verify_velocity.py path/to/velocity_cpu_p1.dat path/to/velocity_*.dat
"""

import argparse
import math
import pathlib
import sys
import numpy as np


def load_velocity(path: pathlib.Path) -> np.ndarray:
    arr = np.loadtxt(path, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"{path}: expected 2D array (ny x nx), got shape {arr.shape}")
    return arr


def build_solid_mask(ny: int, nx: int) -> np.ndarray:
    """Exact cylinder solid mask matching lbm_mpi.c / lbm_cuda_1gpu.cu / lbm_mpi_cuda.cu."""
    cx = nx / 5.0
    cy = ny / 2.0
    r = ny / 10.0
    y, x = np.ogrid[:ny, :nx]
    return ((x - cx) ** 2 + (y - cy) ** 2) <= (r * r)


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify LBM velocity.dat files against a reference.")
    parser.add_argument("reference", type=pathlib.Path, help="Reference velocity.dat (e.g. CPU P=1)")
    parser.add_argument("candidates", type=pathlib.Path, nargs="+", help="Candidate velocity.dat files")
    parser.add_argument("--latex", action="store_true", help="Also print a LaTeX table snippet")
    args = parser.parse_args()

    ref = load_velocity(args.reference)
    ny, nx = ref.shape
    solid = build_solid_mask(ny, nx)
    fluid = ~solid

    ref_fluid = ref[fluid]
    ref_l2 = float(np.linalg.norm(ref_fluid))
    ref_max = float(np.max(ref_fluid))

    print(f"Reference: {args.reference}  (grid={nx}x{ny}, fluid_cells={int(fluid.sum())}, "
          f"solid_cells={int(solid.sum())}, max|u|_ref={ref_max:.6e})")
    print("Note: velocity.dat is written with %.5e formatting (~1e-5 relative text precision floor).\n")

    header = f"{'Candidate':<36} {'eps_2,|u|':>12} {'eps_inf,|u|':>12} {'max|u|_solid':>13} {'exact_eq':>9}"
    print(header)
    print("-" * len(header))

    rows = []
    for cand_path in args.candidates:
        if cand_path.resolve() == args.reference.resolve():
            continue
        cand = load_velocity(cand_path)
        if cand.shape != ref.shape:
            print(f"{cand_path.name:<36} SHAPE MISMATCH: {cand.shape} vs {ref.shape}")
            continue

        diff = cand[fluid] - ref_fluid
        l2_rel = float(np.linalg.norm(diff) / ref_l2) if ref_l2 > 0 else math.nan
        linf_abs = float(np.max(np.abs(diff)))
        solid_max = float(np.max(np.abs(cand[solid]))) if np.any(solid) else 0.0
        exact = bool(np.array_equal(cand, ref))

        print(f"{cand_path.name:<36} {l2_rel:12.3e} {linf_abs:12.3e} {solid_max:13.3e} {str(exact):>9}")
        rows.append((cand_path.name, l2_rel, linf_abs, solid_max))

    if args.latex and rows:
        print("\n% LaTeX rows:")
        for name, l2_rel, linf_abs, solid_max in rows:
            esc = name.replace("_", r"\_")
            print(f"\\texttt{{{esc}}} & ${l2_rel:.2e}$ & ${linf_abs:.2e}$ & ${solid_max:.1e}$ \\\\")

    return 0


if __name__ == "__main__":
    sys.exit(main())
