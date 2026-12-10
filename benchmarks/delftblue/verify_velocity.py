#!/usr/bin/env python3
"""
Pointwise verification of velocity magnitude |u| fields (velocity*.dat)
against the sequential CPU reference (P=1). Pure Python stdlib (no numpy needed).

Computes over all fluid cells (excluding the circular cylinder mask):
  - Relative discrete L2 error:  ||u - u_ref||_2 / ||u_ref||_2
  - Maximum absolute error:      ||u - u_ref||_inf
  - Maximum velocity magnitude on solid cells (should be 0.0)

Usage:
  python3 verify_velocity.py path/to/velocity_cpu_p1.dat path/to/velocity_*.dat [--latex]
"""

import argparse
import math
import pathlib
import sys


def load_velocity(path: pathlib.Path):
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            if parts:
                rows.append([float(x) for x in parts])
    if not rows:
        raise ValueError(f"{path}: empty file")
    nx = len(rows[0])
    for y, row in enumerate(rows):
        if len(row) != nx:
            raise ValueError(f"{path}: row {y} has {len(row)} cols, expected {nx}")
    return rows, len(rows), nx


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify LBM velocity.dat files against a reference.")
    parser.add_argument("reference", type=pathlib.Path, help="Reference velocity.dat (e.g. CPU P=1)")
    parser.add_argument("candidates", type=pathlib.Path, nargs="+", help="Candidate velocity.dat files")
    parser.add_argument("--latex", action="store_true", help="Also print a LaTeX table snippet")
    args = parser.parse_args()

    ref, ny, nx = load_velocity(args.reference)
    cx = nx / 5.0
    cy = ny / 2.0
    r2 = (ny / 10.0) ** 2

    solid_mask = []
    ref_sq_sum = 0.0
    ref_max = 0.0
    n_fluid = 0
    n_solid = 0
    for y in range(ny):
        dy2 = (y - cy) ** 2
        row_mask = []
        ref_row = ref[y]
        for x in range(nx):
            is_solid = ((x - cx) ** 2 + dy2) <= r2
            row_mask.append(is_solid)
            if is_solid:
                n_solid += 1
            else:
                v = ref_row[x]
                ref_sq_sum += v * v
                if v > ref_max:
                    ref_max = v
                n_fluid += 1
        solid_mask.append(row_mask)

    ref_l2 = math.sqrt(ref_sq_sum)

    print(f"Reference: {args.reference}  (grid={nx}x{ny}, fluid_cells={n_fluid}, "
          f"solid_cells={n_solid}, max|u|_ref={ref_max:.6e})")
    print("Note: velocity.dat is written with %.5e formatting (~1e-5 relative text precision floor).\n")

    header = f"{'Candidate':<36} {'eps_2,|u|':>12} {'eps_inf,|u|':>12} {'max|u|_solid':>13} {'exact_eq':>9}"
    print(header)
    print("-" * len(header))

    results = []
    for cand_path in args.candidates:
        if cand_path.resolve() == args.reference.resolve():
            continue
        cand, cny, cnx = load_velocity(cand_path)
        if (cny, cnx) != (ny, nx):
            print(f"{cand_path.name:<36} SHAPE MISMATCH: ({cny},{cnx}) vs ({ny},{nx})")
            continue

        diff_sq = 0.0
        linf_abs = 0.0
        solid_max = 0.0
        exact = True
        for y in range(ny):
            r_row = ref[y]
            c_row = cand[y]
            m_row = solid_mask[y]
            for x in range(nx):
                cv = c_row[x]
                rv = r_row[x]
                if cv != rv:
                    exact = False
                if m_row[x]:
                    ac = abs(cv)
                    if ac > solid_max:
                        solid_max = ac
                else:
                    d = abs(cv - rv)
                    diff_sq += d * d
                    if d > linf_abs:
                        linf_abs = d

        l2_rel = math.sqrt(diff_sq) / ref_l2 if ref_l2 > 0 else math.nan
        print(f"{cand_path.name:<36} {l2_rel:12.3e} {linf_abs:12.3e} {solid_max:13.3e} {str(exact):>9}")
        results.append((cand_path.name, l2_rel, linf_abs, solid_max))

    if args.latex and results:
        print("\n% LaTeX rows:")
        for name, l2_rel, linf_abs, solid_max in results:
            esc = name.replace("_", r"\_")
            print(f"\\texttt{{{esc}}} & ${l2_rel:.2e}$ & ${linf_abs:.2e}$ & ${solid_max:.1e}$ \\\\")

    return 0


if __name__ == "__main__":
    sys.exit(main())
