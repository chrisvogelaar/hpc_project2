/*
 * lbm_mpi_cuda.cu  --  D2Q9 Lattice-Boltzmann, flow past a cylinder in a channel,
 *                      on multiple NVIDIA GPUs with MPI + CUDA.
 *                      Memory layout (SoA or AoS) selectable at run time.
 *
 * One MPI rank per GPU. The domain is split in horizontal slabs (1D decomposition
 * along y), exactly as in lbm_mpi.c; each slab lives in the memory of one GPU and
 * is updated with the same kernel as in lbm_cuda.cu. Neighbouring GPUs exchange
 * one ghost row per side every time step (halo exchange).
 *
 * Same physics, parameters and output as lbm_mpi.c and lbm_cuda.cu, so all
 * versions can be compared directly (velocity field and MLUPS). SoA and AoS
 * give the same result; only the order of the data in GPU memory differs.
 *
 * ---------------------------------------------------------------------------
 * Build (DelftBlue, after `module load 2026 gpu cuda/12.5 openmpi`):
 *     nvcc -O3 -arch=sm_80 -ccbin mpicxx -o lbm_mpi_cuda lbm_mpi_cuda.cu
 *   add -DCUDA_AWARE to pass GPU pointers directly to MPI (needs a CUDA-aware
 *   MPI library); without it the halo is staged through host memory.
 *   Use -arch=sm_70 for V100 GPUs.
 *
 * Run (one MPI rank per GPU), e.g. 2 GPUs:
 *     srun --ntasks=2 --gpus-per-task=1 ./lbm_mpi_cuda [nx] [ny] [steps] [Re] [block] [layout]
 *     e.g. srun ./lbm_mpi_cuda 4000 1000 20000 100 128 soa
 *          srun ./lbm_mpi_cuda 4000 1000 20000 100 128 aos
 *
 * ---------------------------------------------------------------------------
 * Input (command line, all optional, positional, in this order):
 *   nx      grid width  in cells                      (int,    default 400)
 *   ny      grid height in cells, must be >= P        (int,    default 100)
 *   steps   number of time steps                      (int,    default 20000)
 *   Re      Reynolds number, Re = u_in * D / nu       (double, default 100)
 *   block   threads per CUDA block along x, 1..1024;   (int,    default 128)
 *           use a multiple of 32 (warp size)
 *   layout  memory layout of f: "soa" or "aos"        (string, default soa)
 *   P       number of MPI ranks = number of GPUs, set by srun --ntasks / mpirun -np
 *
 * Fixed in the code (edit to change), identical to the other versions:
 *   u_in = 0.05                    inlet velocity (lattice units, keep <~0.1)
 *   cylinder: centre (nx/5, ny/2), radius ny/10   (so D = ny/5)
 *   derived:  nu = u_in*D/Re,  tau = 3*nu + 0.5   (tau must stay > 0.5)
 *
 * Compile-time option:
 *   -DCUDA_AWARE   halo exchange with GPU pointers in MPI_Sendrecv (GPUDirect)
 *   (default)      host-staged: GPU -> CPU, MPI_Sendrecv, CPU -> GPU
 *
 * Output (rank 0):
 *   stdout        halo mode, layout, GPUs, parameters, runtime, MLUPS, total mass
 *   velocity.dat  |u| per cell, ny lines of nx values (plot_velocity.py)
 *
 * Requires: CUDA toolkit (nvcc), an MPI library, one NVIDIA GPU per rank.
 *
 * ---------------------------------------------------------------------------
 * Data layout per rank, local rows ly = 0 .. ny_loc+1 (nrows = ny_loc + 2):
 *   SoA  f[i][ly][x]  ->  index  (i*nrows + ly)*nx + x
 *        all values of one direction i are contiguous: the 32 threads of a
 *        warp (neighbouring x) access consecutive addresses -> coalesced.
 *   AoS  f[ly][x][i]  ->  index  (ly*nx + x)*9 + i
 *        the 9 values of one cell are contiguous: neighbouring threads access
 *        addresses 9 doubles (72 bytes) apart -> strided, not coalesced.
 *
 *   ly = 0          bottom ghost row (filled by rank below)
 *   ly = 1..ny_loc  rows owned by this rank (global row y0 + ly - 1)
 *   ly = ny_loc+1   top ghost row    (filled by rank above)
 *   Ghost rows outside the global domain (bottom of rank 0, top of rank P-1)
 *   are marked solid, so the walls are handled by bounce-back.
 *
 * The layout is a template parameter of every kernel (AOS = true/false), so the
 * index calculation is resolved at compile time and has no run-time cost; the
 * host picks the matching kernels once, based on the "layout" argument.
 *
 * Halo exchange (per step, only the 3 populations that cross a boundary):
 *   up-moving   f2,f5,f6 of the top own row    -> bottom ghost row of rank above
 *   down-moving f4,f7,f8 of the bottom own row -> top ghost row of rank below
 *   pack kernel -> 2x MPI_Sendrecv -> unpack kernel   (same for both layouts)
 *
 * Per time step: halo exchange, lbm_step (pull + bounce-back + BGK + inlet,
 * A -> B), outlet (zero gradient), swap(A, B).
 * ---------------------------------------------------------------------------
 */
#include <cuda_runtime.h>
#include <mpi.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define Q 9

__constant__ int    c_ex[Q]  = {0, 1, 0, -1, 0, 1, -1, -1, 1};
__constant__ int    c_ey[Q]  = {0, 0, 1, 0, -1, 1, 1, -1, -1};
__constant__ int    c_opp[Q] = {0, 3, 4, 1, 2, 7, 8, 5, 6};
__constant__ double c_w[Q]   = {4.0/9,  1.0/9,  1.0/9,  1.0/9,  1.0/9,
                                1.0/36, 1.0/36, 1.0/36, 1.0/36};
__constant__ int    c_up[3]  = {2, 5, 6};   /* populations moving up   (ey = +1) */
__constant__ int    c_dn[3]  = {4, 7, 8};   /* populations moving down (ey = -1) */

#define CUDA_CHECK(call)                                                      \
    do {                                                                      \
        cudaError_t err_ = (call);                                            \
        if (err_ != cudaSuccess) {                                            \
            fprintf(stderr, "CUDA error \"%s\" at %s:%d\n",                   \
                    cudaGetErrorString(err_), __FILE__, __LINE__);            \
            MPI_Abort(MPI_COMM_WORLD, 1);                                     \
        }                                                                     \
    } while (0)

/* ------------------------------------------------------------------------- */
/* Index of population i of local cell (x, ly). nrows = ny_loc + 2.          */
/* AOS = false: SoA  f[i][ly][x];   AOS = true: AoS  f[ly][x][i]             */
/* ------------------------------------------------------------------------- */
template <bool AOS>
__host__ __device__ __forceinline__
size_t idx(int i, int ly, int x, int nrows, int nx)
{
    if (AOS) return ((size_t)ly * nx + x) * Q + i;
    else     return ((size_t)i * nrows + ly) * nx + x;
}

__device__ __forceinline__ double feq(int i, double rho, double ux, double uy)
{
    double eu  = c_ex[i] * ux + c_ey[i] * uy;
    double usq = ux * ux + uy * uy;
    return c_w[i] * rho * (1.0 + 3.0 * eu + 4.5 * eu * eu - 1.5 * usq);
}

/* ------------------------------------------------------------------------- */
/* InitKernel: all local rows incl. ghosts. Mark solid (cylinder or outside  */
/* the global domain = wall), set A and B to equilibrium.                    */
/* grid = (ceil(nx/block), ny_loc+2)                                         */
/* ------------------------------------------------------------------------- */
template <bool AOS>
__global__ void init_kernel(double *A, double *B, unsigned char *solid,
                            int nx, int ny, int ny_loc, int y0,
                            double cx, double cy, double R, double u_in)
{
    int x  = blockIdx.x * blockDim.x + threadIdx.x;
    int ly = blockIdx.y;                                  /* 0 .. ny_loc+1  */
    if (x >= nx) return;

    int nrows = ny_loc + 2;
    int gy    = y0 + ly - 1;                              /* global row     */
    double dx = x - cx, dy = gy - cy;
    int s = (gy < 0 || gy >= ny) || (dx * dx + dy * dy <= R * R);
    solid[(size_t)ly * nx + x] = (unsigned char)s;

    double u = s ? 0.0 : u_in;
    for (int i = 0; i < Q; i++) {
        size_t k = idx<AOS>(i, ly, x, nrows, nx);
        A[k] = B[k] = feq(i, 1.0, u, 0.0);
    }
}

/* ------------------------------------------------------------------------- */
/* LBMStep: one thread per own cell. Pull from A, collide, write B.          */
/* grid = (ceil(nx/block), ny_loc)                                           */
/* ------------------------------------------------------------------------- */
template <bool AOS>
__global__ void lbm_step(const double *__restrict__ A, double *__restrict__ B,
                         const unsigned char *__restrict__ solid,
                         int nx, int ny_loc, double tau, double u_in)
{
    int x  = blockIdx.x * blockDim.x + threadIdx.x;
    int ly = blockIdx.y + 1;                              /* skip ghost row 0 */
    if (x >= nx) return;
    if (solid[(size_t)ly * nx + x]) return;

    int nrows = ny_loc + 2;
    double f[Q], rho = 0.0, ux = 0.0, uy = 0.0;
#pragma unroll
    for (int i = 0; i < Q; i++) {
        int xs = (x - c_ex[i] + nx) % nx;   /* x = 0 / nx-1 are fixed by BCs  */
        int ys = ly - c_ey[i];              /* 0 .. ny_loc+1, ghosts included */
        if (solid[(size_t)ys * nx + xs])                  /* wall or cylinder */
            f[i] = A[idx<AOS>(c_opp[i], ly, x, nrows, nx)];   /* bounce-back  */
        else
            f[i] = A[idx<AOS>(i, ys, xs, nrows, nx)];
        rho += f[i];
        ux  += f[i] * c_ex[i];
        uy  += f[i] * c_ey[i];
    }
    ux /= rho;
    uy /= rho;

    if (x == 0) {                                         /* inlet           */
#pragma unroll
        for (int i = 0; i < Q; i++)
            B[idx<AOS>(i, ly, x, nrows, nx)] = feq(i, 1.0, u_in, 0.0);
    } else {                                              /* BGK collision   */
#pragma unroll
        for (int i = 0; i < Q; i++)
            B[idx<AOS>(i, ly, x, nrows, nx)] = f[i] - (f[i] - feq(i, rho, ux, uy)) / tau;
    }
}

/* Outlet: zero gradient on own rows, B(nx-1, ly) = B(nx-2, ly). */
template <bool AOS>
__global__ void outlet_kernel(double *B, const unsigned char *solid,
                              int nx, int ny_loc)
{
    int ly = blockIdx.x * blockDim.x + threadIdx.x + 1;
    if (ly > ny_loc) return;
    if (solid[(size_t)ly * nx + nx - 1]) return;
    int nrows = ny_loc + 2;
    for (int i = 0; i < Q; i++)
        B[idx<AOS>(i, ly, nx - 1, nrows, nx)] = B[idx<AOS>(i, ly, nx - 2, nrows, nx)];
}

/* Pack: f2,f5,f6 of top own row -> buf_up; f4,f7,f8 of bottom own row -> buf_dn.
 * Buffers hold 3*nx doubles: [k*nx + x], k = 0..2. One thread per x. */
template <bool AOS>
__global__ void pack_kernel(const double *A, double *buf_up, double *buf_dn,
                            int nx, int ny_loc)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x >= nx) return;
    int nrows = ny_loc + 2;
    for (int k = 0; k < 3; k++) {
        buf_up[k * nx + x] = A[idx<AOS>(c_up[k], ny_loc, x, nrows, nx)];
        buf_dn[k * nx + x] = A[idx<AOS>(c_dn[k], 1,      x, nrows, nx)];
    }
}

/* Unpack: data from rank below -> ghost row 0 (up-moving f2,f5,f6);
 *         data from rank above -> ghost row ny_loc+1 (down-moving f4,f7,f8). */
template <bool AOS>
__global__ void unpack_kernel(double *A, const double *recv_dn, const double *recv_up,
                              int nx, int ny_loc, int has_down, int has_up)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x >= nx) return;
    int nrows = ny_loc + 2;
    for (int k = 0; k < 3; k++) {
        if (has_down) A[idx<AOS>(c_up[k], 0,          x, nrows, nx)] = recv_dn[k * nx + x];
        if (has_up)   A[idx<AOS>(c_dn[k], ny_loc + 1, x, nrows, nx)] = recv_up[k * nx + x];
    }
}

/* MacroKernel: rho and |u| of own rows into arrays of ny_loc*nx (no ghosts). */
template <bool AOS>
__global__ void macro_kernel(const double *A, const unsigned char *solid,
                             double *rho_out, double *umag_out, int nx, int ny_loc)
{
    int x  = blockIdx.x * blockDim.x + threadIdx.x;
    int ly = blockIdx.y + 1;
    if (x >= nx) return;
    int nrows = ny_loc + 2;
    double rho = 0.0, ux = 0.0, uy = 0.0;
    if (!solid[(size_t)ly * nx + x])
        for (int i = 0; i < Q; i++) {
            double fi = A[idx<AOS>(i, ly, x, nrows, nx)];
            rho += fi; ux += fi * c_ex[i]; uy += fi * c_ey[i];
        }
    size_t c = (size_t)(ly - 1) * nx + x;
    rho_out[c]  = rho;
    umag_out[c] = rho > 0.0 ? sqrt(ux * ux + uy * uy) / rho : 0.0;
}

/* ------------------------------------------------------------------------- */
/* Halo exchange. Pack on GPU, 2x MPI_Sendrecv, unpack on GPU.               */
/* ------------------------------------------------------------------------- */
typedef struct {
    double *d_send_up, *d_send_dn, *d_recv_up, *d_recv_dn;   /* GPU buffers  */
    double *h_send_up, *h_send_dn, *h_recv_up, *h_recv_dn;   /* host staging */
    int count;                                               /* 3*nx doubles */
} Halo;

template <bool AOS>
static void halo_exchange(double *d_A, Halo *h, int nx, int ny_loc,
                          int up, int down)
{
    int t1 = 128, b1 = (nx + t1 - 1) / t1;
    pack_kernel<AOS><<<b1, t1>>>(d_A, h->d_send_up, h->d_send_dn, nx, ny_loc);
    CUDA_CHECK(cudaGetLastError());

#ifdef CUDA_AWARE
    CUDA_CHECK(cudaDeviceSynchronize());          /* pack done before MPI reads */
    double *su = h->d_send_up, *sd = h->d_send_dn;
    double *ru = h->d_recv_up, *rd = h->d_recv_dn;
#else
    size_t bytes = (size_t)h->count * sizeof(double);
    CUDA_CHECK(cudaMemcpy(h->h_send_up, h->d_send_up, bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h->h_send_dn, h->d_send_dn, bytes, cudaMemcpyDeviceToHost));
    double *su = h->h_send_up, *sd = h->h_send_dn;
    double *ru = h->h_recv_up, *rd = h->h_recv_dn;
#endif

    /* top own row -> rank above;  bottom ghost <- rank below */
    MPI_Sendrecv(su, h->count, MPI_DOUBLE, up,   0,
                 rd, h->count, MPI_DOUBLE, down, 0,
                 MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    /* bottom own row -> rank below;  top ghost <- rank above */
    MPI_Sendrecv(sd, h->count, MPI_DOUBLE, down, 1,
                 ru, h->count, MPI_DOUBLE, up,   1,
                 MPI_COMM_WORLD, MPI_STATUS_IGNORE);

#ifndef CUDA_AWARE
    if (down != MPI_PROC_NULL)
        CUDA_CHECK(cudaMemcpy(h->d_recv_dn, h->h_recv_dn, bytes, cudaMemcpyHostToDevice));
    if (up != MPI_PROC_NULL)
        CUDA_CHECK(cudaMemcpy(h->d_recv_up, h->h_recv_up, bytes, cudaMemcpyHostToDevice));
#endif

    unpack_kernel<AOS><<<b1, t1>>>(d_A, h->d_recv_dn, h->d_recv_up, nx, ny_loc,
                                   down != MPI_PROC_NULL, up != MPI_PROC_NULL);
    CUDA_CHECK(cudaGetLastError());
}

/* ------------------------------------------------------------------------- */
/* Everything that depends on the layout: init, time loop, macroscopic       */
/* quantities. Returns the local wall time of the time loop.                 */
/* ------------------------------------------------------------------------- */
typedef struct {
    int nx, ny, ny_loc, y0, steps, block, up, down;
    double cx, cy, R, u_in, tau;
} Params;

template <bool AOS>
static double simulate(const Params *p, double *d_A, double *d_B,
                       unsigned char *d_solid, Halo *halo,
                       double *d_rho, double *d_umag)
{
    int nx = p->nx, ny_loc = p->ny_loc, nrows = ny_loc + 2;
    dim3 blk(p->block, 1);
    dim3 grid_all((nx + p->block - 1) / p->block, nrows);   /* incl. ghosts */
    dim3 grid_own((nx + p->block - 1) / p->block, ny_loc);  /* own rows     */
    int  out_t = 128, out_b = (ny_loc + out_t - 1) / out_t;

    init_kernel<AOS><<<grid_all, blk>>>(d_A, d_B, d_solid, nx, p->ny, ny_loc, p->y0,
                                        p->cx, p->cy, p->R, p->u_in);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    /* ---------------- time loop ---------------- */
    MPI_Barrier(MPI_COMM_WORLD);
    double t0 = MPI_Wtime();

    for (int t = 0; t < p->steps; t++) {
        halo_exchange<AOS>(d_A, halo, nx, ny_loc, p->up, p->down);
        lbm_step<AOS><<<grid_own, blk>>>(d_A, d_B, d_solid, nx, ny_loc, p->tau, p->u_in);
        outlet_kernel<AOS><<<out_b, out_t>>>(d_B, d_solid, nx, ny_loc);
        double *tmp = d_A; d_A = d_B; d_B = tmp;          /* swap pointers */
    }
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());                  /* wait for GPU  */
    double t_loc = MPI_Wtime() - t0;

    /* d_A now holds the newest state (local copy of the pointer) */
    macro_kernel<AOS><<<grid_own, blk>>>(d_A, d_solid, d_rho, d_umag, nx, ny_loc);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    return t_loc;
}

/* ========================================================================= */
int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);
    int rank, P;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &P);

    /* ---------------- bind this rank to a GPU on its node ---------------- */
    MPI_Comm node;
    int local_rank, ndev;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank,
                        MPI_INFO_NULL, &node);
    MPI_Comm_rank(node, &local_rank);
    MPI_Comm_free(&node);
    CUDA_CHECK(cudaGetDeviceCount(&ndev));
    CUDA_CHECK(cudaSetDevice(local_rank % ndev));  /* ndev = 1 if Slurm binds 1 GPU */

    /* ---------------- parameters (lattice units) ---------------- */
    int    nx     = argc > 1 ? atoi(argv[1]) : 400;
    int    ny     = argc > 2 ? atoi(argv[2]) : 100;
    int    steps  = argc > 3 ? atoi(argv[3]) : 20000;
    double Re     = argc > 4 ? atof(argv[4]) : 100.0;
    int    block  = argc > 5 ? atoi(argv[5]) : 128;
    const char *layout = argc > 6 ? argv[6] : "soa";

    int aos;
    if      (strcmp(layout, "soa") == 0 || strcmp(layout, "SoA") == 0) aos = 0;
    else if (strcmp(layout, "aos") == 0 || strcmp(layout, "AoS") == 0) aos = 1;
    else {
        if (rank == 0)
            fprintf(stderr, "invalid layout \"%s\": use soa or aos\n", layout);
        MPI_Finalize();
        return EXIT_FAILURE;
    }

    double u_in = 0.05;
    double cx = nx / 5.0, cy = ny / 2.0, R = ny / 10.0;
    double nu  = u_in * (2.0 * R) / Re;
    double tau = 3.0 * nu + 0.5;

    if (nx < 3 || ny < P || steps < 1 || block < 1 || block > 1024) {
        if (rank == 0)
            fprintf(stderr, "invalid input: need nx>=3, ny>=P (=%d), steps>=1, "
                            "1<=block<=1024\n", P);
        MPI_Finalize();
        return EXIT_FAILURE;
    }

    /* ---------------- 1D slab decomposition along y ---------------- */
    int base   = ny / P, rem = ny % P;
    int ny_loc = base + (rank < rem ? 1 : 0);
    int y0     = rank * base + (rank < rem ? rank : rem);  /* first global row */
    int down   = (rank == 0)     ? MPI_PROC_NULL : rank - 1;
    int up     = (rank == P - 1) ? MPI_PROC_NULL : rank + 1;
    int nrows  = ny_loc + 2;

    if (rank == 0) {
#ifdef CUDA_AWARE
        printf("halo: CUDA-aware MPI (GPU pointers)\n");
#else
        printf("halo: host-staged (GPU -> CPU -> MPI -> CPU -> GPU)\n");
#endif
        printf("layout: %s\n", aos ? "AoS  f[y][x][i]" : "SoA  f[i][y][x]");
        if (block % 32 != 0)
            fprintf(stderr, "warning: block=%d is not a multiple of 32\n", block);
        if (tau < 0.51)
            fprintf(stderr, "warning: tau=%.4f close to 0.5, may be unstable\n", tau);
        printf("nx=%d ny=%d steps=%d P=%d block=%d  Re=%.1f tau=%.4f\n",
               nx, ny, steps, P, block, Re, tau);
    }
    {   /* each rank reports its GPU */
        cudaDeviceProp prop;
        int dev;
        CUDA_CHECK(cudaGetDevice(&dev));
        CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
        char name[256];
        snprintf(name, sizeof name, "rank %d: rows %d-%d on %s (device %d)",
                 rank, y0, y0 + ny_loc - 1, prop.name, dev);
        if (rank == 0) {
            puts(name);
            for (int r = 1; r < P; r++) {
                MPI_Recv(name, sizeof name, MPI_CHAR, r, 9, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                puts(name);
            }
        } else {
            MPI_Send(name, sizeof name, MPI_CHAR, 0, 9, MPI_COMM_WORLD);
        }
    }

    /* ---------------- GPU memory (same size for both layouts) ---------------- */
    size_t ncell  = (size_t)nrows * nx;
    size_t fbytes = Q * ncell * sizeof(double);
    size_t own    = (size_t)ny_loc * nx;
    double *d_A, *d_B, *d_rho, *d_umag;
    unsigned char *d_solid;
    CUDA_CHECK(cudaMalloc(&d_A, fbytes));
    CUDA_CHECK(cudaMalloc(&d_B, fbytes));
    CUDA_CHECK(cudaMalloc(&d_solid, ncell));
    CUDA_CHECK(cudaMalloc(&d_rho,  own * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_umag, own * sizeof(double)));

    Halo halo;
    halo.count = 3 * nx;
    size_t hbytes = (size_t)halo.count * sizeof(double);
    CUDA_CHECK(cudaMalloc(&halo.d_send_up, hbytes));
    CUDA_CHECK(cudaMalloc(&halo.d_send_dn, hbytes));
    CUDA_CHECK(cudaMalloc(&halo.d_recv_up, hbytes));
    CUDA_CHECK(cudaMalloc(&halo.d_recv_dn, hbytes));
    /* pinned host buffers: faster GPU <-> CPU copies for the staged mode */
    CUDA_CHECK(cudaMallocHost(&halo.h_send_up, hbytes));
    CUDA_CHECK(cudaMallocHost(&halo.h_send_dn, hbytes));
    CUDA_CHECK(cudaMallocHost(&halo.h_recv_up, hbytes));
    CUDA_CHECK(cudaMallocHost(&halo.h_recv_dn, hbytes));

    /* ---------------- run with the chosen layout ---------------- */
    Params prm = {nx, ny, ny_loc, y0, steps, block, up, down,
                  cx, cy, R, u_in, tau};
    double t_loc = aos
        ? simulate<true >(&prm, d_A, d_B, d_solid, &halo, d_rho, d_umag)
        : simulate<false>(&prm, d_A, d_B, d_solid, &halo, d_rho, d_umag);

    double t_max;
    MPI_Reduce(&t_loc, &t_max, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    /* ---------------- results ---------------- */
    double *h_rho  = (double *)malloc(own * sizeof(double));
    double *h_umag = (double *)malloc(own * sizeof(double));
    if (!h_rho || !h_umag) { fprintf(stderr, "malloc failed\n"); MPI_Abort(MPI_COMM_WORLD, 1); }
    CUDA_CHECK(cudaMemcpy(h_rho,  d_rho,  own * sizeof(double), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_umag, d_umag, own * sizeof(double), cudaMemcpyDeviceToHost));

    double mass_loc = 0.0, mass;
    for (size_t c = 0; c < own; c++) mass_loc += h_rho[c];
    MPI_Reduce(&mass_loc, &mass, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);

    int *counts = NULL, *displs = NULL;
    double *ufull = NULL;
    if (rank == 0) {
        counts = (int *)malloc(P * sizeof(int));
        displs = (int *)malloc(P * sizeof(int));
        ufull  = (double *)malloc((size_t)nx * ny * sizeof(double));
        for (int r = 0, off = 0; r < P; r++) {
            counts[r] = (base + (r < rem ? 1 : 0)) * nx;
            displs[r] = off;
            off += counts[r];
        }
    }
    MPI_Gatherv(h_umag, (int)own, MPI_DOUBLE,
                ufull, counts, displs, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        double mlups = (double)nx * ny * steps / t_max / 1e6;
        printf("time %.3f s   %.1f MLUPS (%.1f per GPU)   total mass %.6f\n",
               t_max, mlups, mlups / P, mass);

        FILE *fp = fopen("velocity.dat", "w");
        if (!fp) { fprintf(stderr, "cannot open velocity.dat\n"); MPI_Abort(MPI_COMM_WORLD, 1); }
        for (int y = 0; y < ny; y++) {
            for (int x = 0; x < nx; x++)
                fprintf(fp, "%.5e ", ufull[(size_t)y * nx + x]);
            fputc('\n', fp);
        }
        fclose(fp);
        free(counts); free(displs); free(ufull);
    }

    /* ---------------- clean up ---------------- */
    free(h_rho); free(h_umag);
    CUDA_CHECK(cudaFree(d_A));   CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_solid));
    CUDA_CHECK(cudaFree(d_rho)); CUDA_CHECK(cudaFree(d_umag));
    CUDA_CHECK(cudaFree(halo.d_send_up)); CUDA_CHECK(cudaFree(halo.d_send_dn));
    CUDA_CHECK(cudaFree(halo.d_recv_up)); CUDA_CHECK(cudaFree(halo.d_recv_dn));
    CUDA_CHECK(cudaFreeHost(halo.h_send_up)); CUDA_CHECK(cudaFreeHost(halo.h_send_dn));
    CUDA_CHECK(cudaFreeHost(halo.h_recv_up)); CUDA_CHECK(cudaFreeHost(halo.h_recv_dn));
    MPI_Finalize();
    return 0;
}