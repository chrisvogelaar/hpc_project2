/*
 * lbm_mpi.c  --  D2Q9 Lattice-Boltzmann, flow past a cylinder in a channel.
 *                Simplest MPI version: 1D decomposition in horizontal slabs.
 *
 * Build:  mpicc -O3 -march=native -o lbm_mpi lbm_mpi.c -lm
 * Run:    mpirun -np <P> ./lbm_mpi [nx] [ny] [steps] [Re]
 *         e.g. mpirun -np 4 ./lbm_mpi 400 100 20000 100
 *
 * Input (command line, all optional, positional, in this order):
 *   nx     grid width  in cells                     (int,    default 400)
 *   ny     grid height in cells, must be >= P       (int,    default 100)
 *   steps  number of time steps                     (int,    default 20000)
 *   Re     Reynolds number, Re = u_in * D / nu      (double, default 100)
 *   P      number of MPI processes, set by mpirun -np / srun --ntasks
 *
 * Fixed in the code (edit to change):
 *   u_in = 0.05                    inlet velocity (lattice units, keep <~0.1)
 *   cylinder: centre (nx/5, ny/2), radius ny/10  (so D = ny/5)
 *   derived:  nu = u_in*D/Re,  tau = 3*nu + 0.5  (tau must stay > 0.5)
 *
 * Requires: an MPI library (e.g. OpenMPI) and a C compiler; no input files.
 *
 * Layout (AoS): f[(y*nx + x)*9 + i], local rows 0..ny_loc+1
 *   row 0          = bottom ghost row  (filled by rank below)
 *   rows 1..ny_loc = rows owned by this rank
 *   row ny_loc+1   = top ghost row     (filled by rank above)
 * One row (all x, all 9 populations) is contiguous -> sent as one message.
 *
 * Output: stdout   parameters, runtime, MLUPS, total mass (rank 0)
 *         velocity.dat  |u| per cell, ny lines of nx values (rank 0)
 */
#include <mpi.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#define Q 9
static const int    ex[Q]  = {0, 1, 0, -1, 0, 1, -1, -1, 1};
static const int    ey[Q]  = {0, 0, 1, 0, -1, 1, 1, -1, -1};
static const int    opp[Q] = {0, 3, 4, 1, 2, 7, 8, 5, 6};
static const double w[Q]   = {4.0/9,  1.0/9,  1.0/9,  1.0/9,  1.0/9,
                              1.0/36, 1.0/36, 1.0/36, 1.0/36};

static int nx;                                   /* needed by the macros */
#define CELL(x, y)   ((size_t)(y) * nx + (x))
#define F(a, x, y, i) (a)[CELL(x, y) * Q + (i)]

static double feq(int i, double rho, double ux, double uy)
{
    double eu  = ex[i] * ux + ey[i] * uy;
    double usq = ux * ux + uy * uy;
    return w[i] * rho * (1.0 + 3.0 * eu + 4.5 * eu * eu - 1.5 * usq);
}

/* Halo exchange: two MPI_Sendrecv calls (up, then down). */
static void halo_exchange(double *A, int ny_loc, int up, int down)
{
    int row = nx * Q;                            /* doubles per row */
    /* my top own row -> rank above;  bottom ghost <- rank below */
    MPI_Sendrecv(&F(A, 0, ny_loc, 0), row, MPI_DOUBLE, up,   0,
                 &F(A, 0, 0, 0),      row, MPI_DOUBLE, down, 0,
                 MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    /* my bottom own row -> rank below;  top ghost <- rank above */
    MPI_Sendrecv(&F(A, 0, 1, 0),          row, MPI_DOUBLE, down, 1,
                 &F(A, 0, ny_loc + 1, 0), row, MPI_DOUBLE, up,   1,
                 MPI_COMM_WORLD, MPI_STATUS_IGNORE);
}

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);
    int rank, P;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &P);

    /* ---------------- parameters (lattice units) ---------------- */
    nx              = argc > 1 ? atoi(argv[1]) : 400;
    int    ny       = argc > 2 ? atoi(argv[2]) : 100;
    int    steps    = argc > 3 ? atoi(argv[3]) : 20000;
    double Re       = argc > 4 ? atof(argv[4]) : 100.0;
    double u_in     = 0.05;                      /* keep Ma = u/cs small */
    double cx = nx / 5.0, cy = ny / 2.0, R = ny / 10.0;
    double nu  = u_in * (2.0 * R) / Re;          /* Re = u D / nu        */
    double tau = 3.0 * nu + 0.5;                 /* nu = (tau - 1/2)/3   */

    /* ---------------- 1. horizontal slab decomposition ---------------- */
    int base   = ny / P, rem = ny % P;
    int ny_loc = base + (rank < rem ? 1 : 0);
    int y0     = rank * base + (rank < rem ? rank : rem);   /* first global row */
    int down   = (rank == 0)     ? MPI_PROC_NULL : rank - 1;
    int up     = (rank == P - 1) ? MPI_PROC_NULL : rank + 1;

    if (rank == 0)
        printf("nx=%d ny=%d steps=%d P=%d  Re=%.1f tau=%.4f\n",
               nx, ny, steps, P, Re, tau);

    /* ---------------- 2. allocate A, B (+2 ghost rows) and solid mask ---------------- */
    size_t ncell = (size_t)nx * (ny_loc + 2);
    double *A = malloc(ncell * Q * sizeof(double));
    double *B = malloc(ncell * Q * sizeof(double));
    char   *solid = malloc(ncell);
    if (!A || !B || !solid) { fprintf(stderr, "malloc failed\n"); MPI_Abort(MPI_COMM_WORLD, 1); }

    for (int ly = 0; ly <= ny_loc + 1; ly++) {               /* ghost rows too */
        int gy = y0 + ly - 1;                                 /* global y       */
        for (int x = 0; x < nx; x++) {
            double dx = x - cx, dy = gy - cy;
            solid[CELL(x, ly)] = (gy < 0 || gy >= ny)          /* top/bottom wall */
                              || (dx * dx + dy * dy <= R * R); /* cylinder        */
        }
    }

    /* ---------------- 3. initial state: equilibrium, rho = 1, u = u_in ---------------- */
    for (size_t c = 0; c < ncell; c++)
        for (int i = 0; i < Q; i++) {
            double u = solid[c] ? 0.0 : u_in;
            A[c * Q + i] = B[c * Q + i] = feq(i, 1.0, u, 0.0);
        }

    /* ---------------- 4. time loop ---------------- */
    MPI_Barrier(MPI_COMM_WORLD);
    double t0 = MPI_Wtime();

    for (int t = 0; t < steps; t++) {
        halo_exchange(A, ny_loc, up, down);

        for (int ly = 1; ly <= ny_loc; ly++)
            for (int x = 0; x < nx; x++) {
                if (solid[CELL(x, ly)]) continue;

                /* pull (= streaming) with bounce-back at solid sources */
                double f[Q], rho = 0.0, ux = 0.0, uy = 0.0;
                for (int i = 0; i < Q; i++) {
                    int xs = (x - ex[i] + nx) % nx;          /* wrap; x=0 / x=nx-1 are */
                    int ys = ly - ey[i];                     /* overwritten by BCs     */
                    f[i] = solid[CELL(xs, ys)] ? F(A, x, ly, opp[i])
                                               : F(A, xs, ys, i);
                    rho += f[i];
                    ux  += f[i] * ex[i];
                    uy  += f[i] * ey[i];
                }
                ux /= rho;
                uy /= rho;

                /* BGK collision, write to B */
                for (int i = 0; i < Q; i++)
                    F(B, x, ly, i) = f[i] - (f[i] - feq(i, rho, ux, uy)) / tau;
            }

        /* inlet (x = 0): equilibrium;  outlet (x = nx-1): zero gradient */
        for (int ly = 1; ly <= ny_loc; ly++) {
            if (solid[CELL(0, ly)]) continue;
            for (int i = 0; i < Q; i++) {
                F(B, 0, ly, i)      = feq(i, 1.0, u_in, 0.0);
                F(B, nx - 1, ly, i) = F(B, nx - 2, ly, i);
            }
        }

        double *tmp = A; A = B; B = tmp;                     /* swap pointers */
    }

    double t_loc = MPI_Wtime() - t0;

    /* ---------------- 5. results ---------------- */
    /* timing: slowest rank determines the runtime */
    double t_max;
    MPI_Reduce(&t_loc, &t_max, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    /* macroscopic |u| of own rows, and total mass as a sanity check */
    double *umag = malloc((size_t)nx * ny_loc * sizeof(double));
    double mass_loc = 0.0;
    for (int ly = 1; ly <= ny_loc; ly++)
        for (int x = 0; x < nx; x++) {
            double rho = 0, ux = 0, uy = 0;
            if (!solid[CELL(x, ly)])
                for (int i = 0; i < Q; i++) {
                    double fi = F(A, x, ly, i);
                    rho += fi; ux += fi * ex[i]; uy += fi * ey[i];
                }
            mass_loc += rho;
            umag[(size_t)(ly - 1) * nx + x] = rho > 0 ? sqrt(ux * ux + uy * uy) / rho : 0.0;
        }
    double mass;
    MPI_Reduce(&mass_loc, &mass, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);

    /* gather the field on rank 0: slabs differ in size -> Gatherv */
    int *counts = NULL, *displs = NULL;
    double *ufull = NULL;
    if (rank == 0) {
        counts = malloc(P * sizeof(int));
        displs = malloc(P * sizeof(int));
        ufull  = malloc((size_t)nx * ny * sizeof(double));
        for (int r = 0, off = 0; r < P; r++) {
            counts[r] = (base + (r < rem ? 1 : 0)) * nx;
            displs[r] = off;
            off += counts[r];
        }
    }
    MPI_Gatherv(umag, nx * ny_loc, MPI_DOUBLE,
                ufull, counts, displs, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        double mlups = (double)nx * ny * steps / t_max / 1e6;
        printf("time %.3f s   %.1f MLUPS   total mass %.6f\n", t_max, mlups, mass);

        FILE *fp = fopen("velocity.dat", "w");
        for (int y = 0; y < ny; y++) {
            for (int x = 0; x < nx; x++)
                fprintf(fp, "%.5e ", ufull[(size_t)y * nx + x]);
            fputc('\n', fp);
        }
        fclose(fp);
        free(counts); free(displs); free(ufull);
    }

    free(A); free(B); free(solid); free(umag);
    MPI_Finalize();
    return 0;
}