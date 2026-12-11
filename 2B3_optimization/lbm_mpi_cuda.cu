/*
 * lbm_mpi_cuda.cu  --  D2Q9 Lattice-Boltzmann, flow past a cylinder in a channel,
 *                      on multiple NVIDIA GPUs with MPI + CUDA.
 *                      Run-time choices: memory layout (SoA / AoS),
 *                      communication/computation overlap (on / off) and
 *                      split direction of the domain (y = horizontal slabs,
 *                      x = vertical slabs).
 *
 * One MPI rank per GPU. The domain is split in P slabs along one direction;
 * each slab lives in the memory of one GPU, with one layer of ghost cells all
 * around. Neighbouring GPUs exchange one ghost row (split y) or ghost column
 * (split x) per side every time step (halo exchange).
 *
 * ---------------------------------------------------------------------------
 * Build (DelftBlue, after `module load 2026 gpu cuda/12.5 openmpi`):
 *     nvcc -O3 -arch=sm_80 -ccbin mpicxx -DCUDA_AWARE -o lbm_aware lbm_mpi_cuda.cu
 *     nvcc -O3 -arch=sm_80 -ccbin mpicxx              -o lbm_host  lbm_mpi_cuda.cu
 *   -DCUDA_AWARE: GPU pointers go directly to MPI (needs a CUDA-aware MPI);
 *   without it the halo is staged through (pinned) host memory.
 *   Use -arch=sm_70 for V100 GPUs.
 *
 * Run (one MPI rank per GPU), e.g. 2 GPUs:
 *     srun --ntasks=2 --gpus-per-task=1 \
 *          ./lbm_aware [nx] [ny] [steps] [Re] [block] [layout] [overlap] [split]
 *     e.g. srun ./lbm_aware 4000 1000 20000 100 128 soa 1 x
 *
 * ---------------------------------------------------------------------------
 * Input (command line, all optional, positional, in this order):
 *   nx       grid width  in cells                      (int,    default 400)
 *   ny       grid height in cells                      (int,    default 100)
 *   steps    number of time steps                      (int,    default 20000)
 *   Re       Reynolds number, Re = u_in * D / nu       (double, default 100)
 *   block    threads per CUDA block along x, 1..1024;   (int,    default 128)
 *            use a multiple of 32 (warp size)
 *   layout   memory layout of f: "soa" or "aos"        (string, default soa)
 *   overlap  comm_overlap: 1/true/on or 0/false/off    (string, default 1)
 *   split    split direction: "y" = horizontal slabs   (string, default y)
 *                             "x" = vertical slabs
 *   P        number of MPI ranks = number of GPUs, set by srun --ntasks / mpirun -np
 *
 *   Constraints: split y needs ny >= P; split x needs nx >= 2P
 *   (the outlet copies from the second-to-last column of the last rank).
 *
 * Fixed in the code (edit to change), identical to the other versions:
 *   u_in = 0.05                    inlet velocity (lattice units, keep <~0.1)
 *   cylinder: centre (nx/5, ny/2), radius ny/10   (so D = ny/5)
 *   derived:  nu = u_in*D/Re,  tau = 3*nu + 0.5   (tau must stay > 0.5)
 *
 * Output (rank 0):
 *   stdout        halo mode, layout, overlap, split, per-rank block, parameters,
 *                 runtime, MLUPS, total mass
 *   velocity.dat  |u| per cell, ny lines of nx values (plot_velocity.py);
 *                 skipped when the environment variable LBM_NO_OUTPUT=1 is set
 *                 (benchmarks: large grids would write hundreds of MB per run)
 *
 * Requires: CUDA toolkit (nvcc), an MPI library, one NVIDIA GPU per rank.
 *
 * ---------------------------------------------------------------------------
 * Local grid per rank: own cells lx = 1..nx_loc, ly = 1..ny_loc, plus one
 * ghost layer all around (nxl = nx_loc+2 columns, nyl = ny_loc+2 rows).
 *   split y: nx_loc = nx,        ny_loc = slab height (ghost rows exchanged)
 *   split x: nx_loc = slab width, ny_loc = ny       (ghost columns exchanged)
 * Global cell of local (lx, ly):  gx = x0 + lx - 1,  gy = y0 + ly - 1.
 * Ghost cells outside the global domain are marked solid (walls). Columns
 * x = 0 and x = nx-1 are overwritten by the inlet / outlet every step.
 *
 * Memory layout (x always runs fastest):
 *   SoA  f[i][ly][lx]  ->  index  (i*nyl + ly)*nxl + lx     (coalesced)
 *   AoS  f[ly][lx][i]  ->  index  (ly*nxl + lx)*9 + i       (strided)
 * The layout is a template parameter (AOS = true/false) of every kernel.
 * With split x the halo is a column, which is not contiguous in memory: the
 * pack/unpack kernels read/write it with a stride; the main kernel is the
 * same for both splits.
 *
 * Halo exchange: only the 3 populations that cross the slab boundary,
 *   split y: up    f2,f5,f6 (row ny_loc)    / down  f4,f7,f8 (row 1)
 *   split x: right f1,f5,f8 (column nx_loc) / left  f3,f6,f7 (column 1)
 * gathered by a pack kernel into one message per neighbour.
 *
 * Time step, overlap = 0 (one stream, everything in sequence):
 *   pack -> [D2H] -> 2x MPI_Sendrecv -> [H2D] -> unpack
 *   -> update all own cells -> outlet -> swap
 * Time step, overlap = 1 (two CUDA streams + non-blocking MPI):
 *   s_halo: pack -> [D2H]                 ...  [H2D] -> unpack --+
 *   s_comp:        update interior (not touching the halo)       |
 *   host:          sync s_halo -> MPI_Irecv x2 + MPI_Isend x2    |
 *                  -> MPI_Waitall                                |
 *   s_comp: (waits for unpack) update the 2 edge rows/columns -> outlet -> swap
 * [D2H]/[H2D] only in the host-staged build (no -DCUDA_AWARE).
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
/* populations moving towards the "hi" / "lo" neighbour, per split direction
 * [0] = split y (hi = up, lo = down), [1] = split x (hi = right, lo = left) */
__constant__ int    c_to_hi[2][3] = {{2, 5, 6}, {1, 5, 8}};
__constant__ int    c_to_lo[2][3] = {{4, 7, 8}, {3, 6, 7}};

#define SPLIT_Y 0
#define SPLIT_X 1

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
/* Index of population i of local cell (lx, ly); nxl, nyl incl. ghosts.      */
/* AOS = false: SoA  f[i][ly][lx];   AOS = true: AoS  f[ly][lx][i]           */
/* ------------------------------------------------------------------------- */
template <bool AOS>
__host__ __device__ __forceinline__
size_t idx(int i, int ly, int lx, int nxl, int nyl)
{
    if (AOS) return ((size_t)ly * nxl + lx) * Q + i;
    else     return ((size_t)i * nyl + ly) * nxl + lx;
}

__device__ __forceinline__ double feq(int i, double rho, double ux, double uy)
{
    double eu  = c_ex[i] * ux + c_ey[i] * uy;
    double usq = ux * ux + uy * uy;
    return c_w[i] * rho * (1.0 + 3.0 * eu + 4.5 * eu * eu - 1.5 * usq);
}

/* Geometry of the local block, passed by value to the kernels. */
typedef struct {
    int nx_loc, ny_loc;     /* own cells                          */
    int nxl, nyl;           /* incl. ghost layer (= own + 2)       */
    int x0, y0;             /* global index of first own cell      */
    int nx, ny;             /* global grid                         */
} Geo;

/* ========================================================================= */
/* Kernels                                                                   */
/* ========================================================================= */

/* InitKernel: all local cells incl. ghosts. Mark solid (cylinder, or outside
 * the global domain), set A and B to equilibrium.
 * grid = (ceil(nxl/block), nyl) */
template <bool AOS>
__global__ void init_kernel(double *A, double *B, unsigned char *solid, Geo g,
                            double cx, double cy, double R, double u_in)
{
    int lx = blockIdx.x * blockDim.x + threadIdx.x;
    int ly = blockIdx.y;
    if (lx >= g.nxl) return;

    int gx = g.x0 + lx - 1, gy = g.y0 + ly - 1;
    double dx = gx - cx, dy = gy - cy;
    int s = (gx < 0 || gx >= g.nx || gy < 0 || gy >= g.ny) ||
            (dx * dx + dy * dy <= R * R);
    solid[(size_t)ly * g.nxl + lx] = (unsigned char)s;

    double u = s ? 0.0 : u_in;
    for (int i = 0; i < Q; i++) {
        size_t k = idx<AOS>(i, ly, lx, g.nxl, g.nyl);
        A[k] = B[k] = feq(i, 1.0, u, 0.0);
    }
}

/* Update of one own cell: pull from A (bounce-back at solid sources),
 * BGK collide (or inlet at global x = 0), write to B. */
template <bool AOS>
__device__ __forceinline__
void update_cell(const double *__restrict__ A, double *__restrict__ B,
                 const unsigned char *__restrict__ solid, const Geo &g,
                 int lx, int ly, double tau, double u_in)
{
    if (solid[(size_t)ly * g.nxl + lx]) return;

    double f[Q], rho = 0.0, ux = 0.0, uy = 0.0;
#pragma unroll
    for (int i = 0; i < Q; i++) {
        int xs = lx - c_ex[i];              /* ghosts included: no wrap needed */
        int ys = ly - c_ey[i];
        if (solid[(size_t)ys * g.nxl + xs])                  /* wall/cylinder */
            f[i] = A[idx<AOS>(c_opp[i], ly, lx, g.nxl, g.nyl)];  /* bounce-back */
        else
            f[i] = A[idx<AOS>(i, ys, xs, g.nxl, g.nyl)];
        rho += f[i];
        ux  += f[i] * c_ex[i];
        uy  += f[i] * c_ey[i];
    }
    ux /= rho;
    uy /= rho;

    if (g.x0 + lx - 1 == 0) {                             /* inlet           */
#pragma unroll
        for (int i = 0; i < Q; i++)
            B[idx<AOS>(i, ly, lx, g.nxl, g.nyl)] = feq(i, 1.0, u_in, 0.0);
    } else {                                              /* BGK collision   */
#pragma unroll
        for (int i = 0; i < Q; i++)
            B[idx<AOS>(i, ly, lx, g.nxl, g.nyl)] = f[i] - (f[i] - feq(i, rho, ux, uy)) / tau;
    }
}

/* Rectangle of own cells lx = xa..xa+w-1, ly = ya..ya+h-1.
 * Threads along x (coalesced). grid = (ceil(w/block), h) */
template <bool AOS>
__global__ void step_rect(const double *__restrict__ A, double *__restrict__ B,
                          const unsigned char *__restrict__ solid, Geo g,
                          int xa, int w, int ya, double tau, double u_in)
{
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= w) return;
    update_cell<AOS>(A, B, solid, g, xa + k, ya + blockIdx.y, tau, u_in);
}

/* One own column lx, rows 1..ny_loc. Threads along y (used for the edge
 * columns of split x). grid = ceil(ny_loc/threads) */
template <bool AOS>
__global__ void step_column(const double *__restrict__ A, double *__restrict__ B,
                            const unsigned char *__restrict__ solid, Geo g,
                            int lx, double tau, double u_in)
{
    int ly = blockIdx.x * blockDim.x + threadIdx.x + 1;
    if (ly > g.ny_loc) return;
    update_cell<AOS>(A, B, solid, g, lx, ly, tau, u_in);
}

/* Outlet: zero gradient, B(nx_loc, ly) = B(nx_loc-1, ly) on own rows.
 * Only launched on the rank(s) that own global column nx-1. */
template <bool AOS>
__global__ void outlet_kernel(double *B, const unsigned char *solid, Geo g)
{
    int ly = blockIdx.x * blockDim.x + threadIdx.x + 1;
    if (ly > g.ny_loc) return;
    int lx = g.nx_loc;
    if (solid[(size_t)ly * g.nxl + lx]) return;
    for (int i = 0; i < Q; i++)
        B[idx<AOS>(i, ly, lx, g.nxl, g.nyl)] = B[idx<AOS>(i, ly, lx - 1, g.nxl, g.nyl)];
}

/* Pack: the 3 populations moving towards each neighbour, from the own edge
 * row/column, into buf_hi / buf_lo ([k*L + j], k = 0..2, j along the edge).
 * One thread per edge cell. Column edges (split x) are read with a stride. */
template <bool AOS>
__global__ void pack_kernel(const double *A, double *buf_hi, double *buf_lo,
                            Geo g, int split)
{
    int L = (split == SPLIT_Y) ? g.nx_loc : g.ny_loc;
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= L) return;
    int hx, hy, lx, ly;                         /* edge cells on hi / lo side */
    if (split == SPLIT_Y) { hx = j + 1;    hy = g.ny_loc; lx = j + 1; ly = 1; }
    else                  { hx = g.nx_loc; hy = j + 1;    lx = 1;     ly = j + 1; }
    for (int k = 0; k < 3; k++) {
        buf_hi[k * L + j] = A[idx<AOS>(c_to_hi[split][k], hy, hx, g.nxl, g.nyl)];
        buf_lo[k * L + j] = A[idx<AOS>(c_to_lo[split][k], ly, lx, g.nxl, g.nyl)];
    }
}

/* Unpack: data from the lo neighbour (its hi-moving populations) -> ghost
 * layer on the lo side; data from the hi neighbour -> ghost layer on hi side. */
template <bool AOS>
__global__ void unpack_kernel(double *A, const double *recv_lo, const double *recv_hi,
                              Geo g, int split, int has_lo, int has_hi)
{
    int L = (split == SPLIT_Y) ? g.nx_loc : g.ny_loc;
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= L) return;
    int lox, loy, hix, hiy;                     /* ghost cells on lo / hi side */
    if (split == SPLIT_Y) { lox = j + 1; loy = 0;     hix = j + 1;        hiy = g.ny_loc + 1; }
    else                  { lox = 0;     loy = j + 1; hix = g.nx_loc + 1; hiy = j + 1; }
    for (int k = 0; k < 3; k++) {
        if (has_lo) A[idx<AOS>(c_to_hi[split][k], loy, lox, g.nxl, g.nyl)] = recv_lo[k * L + j];
        if (has_hi) A[idx<AOS>(c_to_lo[split][k], hiy, hix, g.nxl, g.nyl)] = recv_hi[k * L + j];
    }
}

/* MacroKernel: rho and |u| of own cells into arrays of ny_loc*nx_loc. */
template <bool AOS>
__global__ void macro_kernel(const double *A, const unsigned char *solid, Geo g,
                             double *rho_out, double *umag_out)
{
    int k  = blockIdx.x * blockDim.x + threadIdx.x;
    int ly = blockIdx.y + 1;
    if (k >= g.nx_loc) return;
    int lx = k + 1;
    double rho = 0.0, ux = 0.0, uy = 0.0;
    if (!solid[(size_t)ly * g.nxl + lx])
        for (int i = 0; i < Q; i++) {
            double fi = A[idx<AOS>(i, ly, lx, g.nxl, g.nyl)];
            rho += fi; ux += fi * c_ex[i]; uy += fi * c_ey[i];
        }
    size_t c = (size_t)(ly - 1) * g.nx_loc + k;
    rho_out[c]  = rho;
    umag_out[c] = rho > 0.0 ? sqrt(ux * ux + uy * uy) / rho : 0.0;
}

/* ========================================================================= */
/* Host side                                                                 */
/* ========================================================================= */
typedef struct {
    double *d_send_hi, *d_send_lo, *d_recv_hi, *d_recv_lo;   /* GPU buffers    */
    double *h_send_hi, *h_send_lo, *h_recv_hi, *h_recv_lo;   /* pinned host    */
    int L;                                                   /* edge length    */
    int count;                                               /* 3*L doubles    */
} Halo;

typedef struct {
    Geo g;
    int split, block, steps, lo, hi, has_outlet;
    double cx, cy, R, u_in, tau;
    double *A, *B, *rho, *umag;       /* A = current state, swapped every step */
    unsigned char *solid;
    Halo halo;
    cudaStream_t s_comp, s_halo;
    cudaEvent_t  ev_step;             /* on s_comp: previous step done          */
    cudaEvent_t  ev_halo;             /* on s_halo: ghost layer of A filled     */
} Ctx;

/* ---- kernel launch helpers ---- */
template <bool AOS>
static void launch_rect(Ctx *c, int xa, int w, int ya, int h, cudaStream_t s)
{
    if (w <= 0 || h <= 0) return;
    dim3 blk(c->block, 1), grid((w + c->block - 1) / c->block, h);
    step_rect<AOS><<<grid, blk, 0, s>>>(c->A, c->B, c->solid, c->g, xa, w, ya,
                                        c->tau, c->u_in);
}

template <bool AOS>
static void launch_column(Ctx *c, int lx, cudaStream_t s)
{
    int t = 128, b = (c->g.ny_loc + t - 1) / t;
    step_column<AOS><<<b, t, 0, s>>>(c->A, c->B, c->solid, c->g, lx, c->tau, c->u_in);
}

/* all own cells */
template <bool AOS>
static void launch_all(Ctx *c, cudaStream_t s)
{
    launch_rect<AOS>(c, 1, c->g.nx_loc, 1, c->g.ny_loc, s);
}

/* cells that do not read the ghost layer that is being exchanged */
template <bool AOS>
static void launch_interior(Ctx *c, cudaStream_t s)
{
    if (c->split == SPLIT_Y) launch_rect<AOS>(c, 1, c->g.nx_loc, 2, c->g.ny_loc - 2, s);
    else                     launch_rect<AOS>(c, 2, c->g.nx_loc - 2, 1, c->g.ny_loc, s);
}

/* the two own rows / columns next to the exchanged ghost layer */
template <bool AOS>
static void launch_edges(Ctx *c, cudaStream_t s)
{
    if (c->split == SPLIT_Y) {
        launch_rect<AOS>(c, 1, c->g.nx_loc, 1, 1, s);
        if (c->g.ny_loc > 1) launch_rect<AOS>(c, 1, c->g.nx_loc, c->g.ny_loc, 1, s);
    } else {
        launch_column<AOS>(c, 1, s);
        if (c->g.nx_loc > 1) launch_column<AOS>(c, c->g.nx_loc, s);
    }
}

template <bool AOS>
static void launch_outlet(Ctx *c, cudaStream_t s)
{
    if (!c->has_outlet) return;
    int t = 128, b = (c->g.ny_loc + t - 1) / t;
    outlet_kernel<AOS><<<b, t, 0, s>>>(c->B, c->solid, c->g);
}

/* Send / receive buffers as seen by MPI: GPU or host memory. */
#ifdef CUDA_AWARE
#define SEND_HI(h) ((h)->d_send_hi)
#define SEND_LO(h) ((h)->d_send_lo)
#define RECV_HI(h) ((h)->d_recv_hi)
#define RECV_LO(h) ((h)->d_recv_lo)
#else
#define SEND_HI(h) ((h)->h_send_hi)
#define SEND_LO(h) ((h)->h_send_lo)
#define RECV_HI(h) ((h)->h_recv_hi)
#define RECV_LO(h) ((h)->h_recv_lo)
#endif

/* pack on stream s (+ copy to host in the staged build) */
template <bool AOS>
static void pack_async(Ctx *c, cudaStream_t s)
{
    Halo *h = &c->halo;
    int t = 128, b = (h->L + t - 1) / t;
    pack_kernel<AOS><<<b, t, 0, s>>>(c->A, h->d_send_hi, h->d_send_lo, c->g, c->split);
#ifndef CUDA_AWARE
    size_t bytes = (size_t)h->count * sizeof(double);
    CUDA_CHECK(cudaMemcpyAsync(h->h_send_hi, h->d_send_hi, bytes, cudaMemcpyDeviceToHost, s));
    CUDA_CHECK(cudaMemcpyAsync(h->h_send_lo, h->d_send_lo, bytes, cudaMemcpyDeviceToHost, s));
#endif
}

/* (copy from host in the staged build +) unpack on stream s */
template <bool AOS>
static void unpack_async(Ctx *c, cudaStream_t s)
{
    Halo *h = &c->halo;
    int has_lo = c->lo != MPI_PROC_NULL, has_hi = c->hi != MPI_PROC_NULL;
#ifndef CUDA_AWARE
    size_t bytes = (size_t)h->count * sizeof(double);
    if (has_lo)
        CUDA_CHECK(cudaMemcpyAsync(h->d_recv_lo, h->h_recv_lo, bytes, cudaMemcpyHostToDevice, s));
    if (has_hi)
        CUDA_CHECK(cudaMemcpyAsync(h->d_recv_hi, h->h_recv_hi, bytes, cudaMemcpyHostToDevice, s));
#endif
    int t = 128, b = (h->L + t - 1) / t;
    unpack_kernel<AOS><<<b, t, 0, s>>>(c->A, h->d_recv_lo, h->d_recv_hi, c->g, c->split,
                                       has_lo, has_hi);
}

/* ---- overlap = 0: everything in sequence on one stream ---------------------- */
template <bool AOS>
static void step_blocking(Ctx *c)
{
    Halo *h = &c->halo;
    cudaStream_t s = c->s_comp;

    pack_async<AOS>(c, s);
    CUDA_CHECK(cudaStreamSynchronize(s));         /* buffers ready for MPI */

    /* to hi neighbour; receive from lo neighbour (tag 0), then the reverse */
    MPI_Sendrecv(SEND_HI(h), h->count, MPI_DOUBLE, c->hi, 0,
                 RECV_LO(h), h->count, MPI_DOUBLE, c->lo, 0,
                 MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    MPI_Sendrecv(SEND_LO(h), h->count, MPI_DOUBLE, c->lo, 1,
                 RECV_HI(h), h->count, MPI_DOUBLE, c->hi, 1,
                 MPI_COMM_WORLD, MPI_STATUS_IGNORE);

    unpack_async<AOS>(c, s);
    launch_all<AOS>(c, s);
    launch_outlet<AOS>(c, s);

    double *tmp = c->A; c->A = c->B; c->B = tmp;
}

/* ---- overlap = 1: interior computed while the halo is exchanged ------------- */
template <bool AOS>
static void step_overlap(Ctx *c)
{
    Halo *h = &c->halo;

    /* 1. pack the edge cells of A on s_halo, after the previous step finished */
    CUDA_CHECK(cudaStreamWaitEvent(c->s_halo, c->ev_step, 0));
    pack_async<AOS>(c, c->s_halo);

    /* 2. interior on s_comp: it never reads the exchanged ghost layer */
    launch_interior<AOS>(c, c->s_comp);

    /* 3. wait only for the (small) pack work; the interior keeps running.
     *    Also guarantees the previous unpack no longer reads the recv buffers. */
    CUDA_CHECK(cudaStreamSynchronize(c->s_halo));

    /* 4. non-blocking exchange, both directions at the same time */
    MPI_Request req[4];
    MPI_Irecv(RECV_LO(h), h->count, MPI_DOUBLE, c->lo, 0, MPI_COMM_WORLD, &req[0]);
    MPI_Irecv(RECV_HI(h), h->count, MPI_DOUBLE, c->hi, 1, MPI_COMM_WORLD, &req[1]);
    MPI_Isend(SEND_HI(h), h->count, MPI_DOUBLE, c->hi, 0, MPI_COMM_WORLD, &req[2]);
    MPI_Isend(SEND_LO(h), h->count, MPI_DOUBLE, c->lo, 1, MPI_COMM_WORLD, &req[3]);
    MPI_Waitall(4, req, MPI_STATUSES_IGNORE);

    /* 5. fill the ghost layer of A on s_halo, then signal s_comp */
    unpack_async<AOS>(c, c->s_halo);
    CUDA_CHECK(cudaEventRecord(c->ev_halo, c->s_halo));

    /* 6. edge rows/columns (need the ghosts), then the outlet */
    CUDA_CHECK(cudaStreamWaitEvent(c->s_comp, c->ev_halo, 0));
    launch_edges<AOS>(c, c->s_comp);
    launch_outlet<AOS>(c, c->s_comp);
    CUDA_CHECK(cudaEventRecord(c->ev_step, c->s_comp));

    double *tmp = c->A; c->A = c->B; c->B = tmp;
}

/* ---- init, time loop, macroscopic output; returns local loop time ----------- */
template <bool AOS>
static double simulate(Ctx *c, int overlap)
{
    Geo g = c->g;
    dim3 blk(c->block, 1);
    dim3 grid_all((g.nxl + c->block - 1) / c->block, g.nyl);      /* incl. ghosts */
    dim3 grid_own((g.nx_loc + c->block - 1) / c->block, g.ny_loc);

    init_kernel<AOS><<<grid_all, blk, 0, c->s_comp>>>(c->A, c->B, c->solid, g,
                                                      c->cx, c->cy, c->R, c->u_in);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(c->ev_step, c->s_comp));
    CUDA_CHECK(cudaDeviceSynchronize());

    MPI_Barrier(MPI_COMM_WORLD);
    double t0 = MPI_Wtime();

    for (int t = 0; t < c->steps; t++) {
        if (overlap) step_overlap<AOS>(c);
        else         step_blocking<AOS>(c);
    }
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());                  /* wait for GPU  */
    double t_loc = MPI_Wtime() - t0;

    macro_kernel<AOS><<<grid_own, blk>>>(c->A, c->solid, g, c->rho, c->umag);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    return t_loc;
}

/* split n cells over P ranks: rank r gets n_loc cells starting at start */
static void slab(int n, int P, int r, int *n_loc, int *start)
{
    int base = n / P, rem = n % P;
    *n_loc = base + (r < rem ? 1 : 0);
    *start = r * base + (r < rem ? r : rem);
}

/* parse "1/true/on" or "0/false/off" */
static int parse_bool(const char *s, int *ok)
{
    *ok = 1;
    if (!strcmp(s, "1") || !strcmp(s, "true")  || !strcmp(s, "TRUE")  ||
        !strcmp(s, "on") || !strcmp(s, "True"))  return 1;
    if (!strcmp(s, "0") || !strcmp(s, "false") || !strcmp(s, "FALSE") ||
        !strcmp(s, "off")|| !strcmp(s, "False")) return 0;
    *ok = 0;
    return 0;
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
    int    nx      = argc > 1 ? atoi(argv[1]) : 400;
    int    ny      = argc > 2 ? atoi(argv[2]) : 100;
    int    steps   = argc > 3 ? atoi(argv[3]) : 20000;
    double Re      = argc > 4 ? atof(argv[4]) : 100.0;
    int    block   = argc > 5 ? atoi(argv[5]) : 128;
    const char *layout  = argc > 6 ? argv[6] : "soa";
    const char *ovl_arg = argc > 7 ? argv[7] : "1";
    const char *spl_arg = argc > 8 ? argv[8] : "y";

    int aos, ok, overlap, split;
    if      (!strcmp(layout, "soa") || !strcmp(layout, "SoA")) aos = 0;
    else if (!strcmp(layout, "aos") || !strcmp(layout, "AoS")) aos = 1;
    else {
        if (rank == 0) fprintf(stderr, "invalid layout \"%s\": use soa or aos\n", layout);
        MPI_Finalize(); return EXIT_FAILURE;
    }
    overlap = parse_bool(ovl_arg, &ok);
    if (!ok) {
        if (rank == 0) fprintf(stderr, "invalid overlap \"%s\": use 1/true/on or 0/false/off\n", ovl_arg);
        MPI_Finalize(); return EXIT_FAILURE;
    }
    if      (!strcmp(spl_arg, "y") || !strcmp(spl_arg, "Y")) split = SPLIT_Y;
    else if (!strcmp(spl_arg, "x") || !strcmp(spl_arg, "X")) split = SPLIT_X;
    else {
        if (rank == 0) fprintf(stderr, "invalid split \"%s\": use x or y\n", spl_arg);
        MPI_Finalize(); return EXIT_FAILURE;
    }

    double u_in = 0.05;
    double cx = nx / 5.0, cy = ny / 2.0, R = ny / 10.0;
    double nu  = u_in * (2.0 * R) / Re;
    double tau = 3.0 * nu + 0.5;

    int bad = nx < 3 || ny < 1 || steps < 1 || block < 1 || block > 1024 ||
              (split == SPLIT_Y && ny < P) || (split == SPLIT_X && nx < 2 * P);
    if (bad) {
        if (rank == 0)
            fprintf(stderr, "invalid input: need nx>=3, steps>=1, 1<=block<=1024, "
                            "and ny>=P (split y) or nx>=2P (split x); P=%d\n", P);
        MPI_Finalize(); return EXIT_FAILURE;
    }

    /* ---------------- 1D slab decomposition along the split direction ---------- */
    Geo g;
    g.nx = nx; g.ny = ny;
    if (split == SPLIT_Y) { slab(ny, P, rank, &g.ny_loc, &g.y0); g.nx_loc = nx; g.x0 = 0; }
    else                  { slab(nx, P, rank, &g.nx_loc, &g.x0); g.ny_loc = ny; g.y0 = 0; }
    g.nxl = g.nx_loc + 2;
    g.nyl = g.ny_loc + 2;
    int lo = (rank == 0)     ? MPI_PROC_NULL : rank - 1;   /* down / left  */
    int hi = (rank == P - 1) ? MPI_PROC_NULL : rank + 1;   /* up   / right */

    if (rank == 0) {
#ifdef CUDA_AWARE
        printf("halo: CUDA-aware MPI (GPU pointers)\n");
#else
        printf("halo: host-staged (GPU -> CPU -> MPI -> CPU -> GPU)\n");
#endif
        printf("layout: %s\n", aos ? "AoS  f[y][x][i]" : "SoA  f[i][y][x]");
        printf("overlap: %s\n", overlap ? "on  (interior computed during halo exchange)"
                                        : "off (halo exchange, then compute)");
        printf("split: %s\n", split == SPLIT_Y ? "y (horizontal slabs, halo = rows)"
                                               : "x (vertical slabs, halo = columns)");
        if (block % 32 != 0)
            fprintf(stderr, "warning: block=%d is not a multiple of 32\n", block);
        if (tau < 0.51)
            fprintf(stderr, "warning: tau=%.4f close to 0.5, may be unstable\n", tau);
        printf("nx=%d ny=%d steps=%d P=%d block=%d  Re=%.1f tau=%.4f\n",
               nx, ny, steps, P, block, Re, tau);
    }
    {   /* each rank reports its block and GPU */
        cudaDeviceProp prop;
        int dev;
        CUDA_CHECK(cudaGetDevice(&dev));
        CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
        char name[256];
        snprintf(name, sizeof name, "rank %d: x %d-%d, y %d-%d on %s (device %d)",
                 rank, g.x0, g.x0 + g.nx_loc - 1, g.y0, g.y0 + g.ny_loc - 1,
                 prop.name, dev);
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

    /* ---------------- context + GPU memory ---------------- */
    Ctx c;
    memset(&c, 0, sizeof c);
    c.g = g; c.split = split; c.block = block; c.steps = steps;
    c.lo = lo; c.hi = hi;
    c.has_outlet = (g.x0 + g.nx_loc == nx);          /* owns global column nx-1 */
    c.cx = cx; c.cy = cy; c.R = R; c.u_in = u_in; c.tau = tau;

    size_t ncell  = (size_t)g.nxl * g.nyl;
    size_t fbytes = Q * ncell * sizeof(double);
    size_t own    = (size_t)g.nx_loc * g.ny_loc;
    CUDA_CHECK(cudaMalloc(&c.A, fbytes));
    CUDA_CHECK(cudaMalloc(&c.B, fbytes));
    CUDA_CHECK(cudaMalloc(&c.solid, ncell));
    CUDA_CHECK(cudaMalloc(&c.rho,  own * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&c.umag, own * sizeof(double)));

    Halo *h = &c.halo;
    h->L     = (split == SPLIT_Y) ? g.nx_loc : g.ny_loc;
    h->count = 3 * h->L;
    size_t hbytes = (size_t)h->count * sizeof(double);
    CUDA_CHECK(cudaMalloc(&h->d_send_hi, hbytes));
    CUDA_CHECK(cudaMalloc(&h->d_send_lo, hbytes));
    CUDA_CHECK(cudaMalloc(&h->d_recv_hi, hbytes));
    CUDA_CHECK(cudaMalloc(&h->d_recv_lo, hbytes));
    /* pinned host buffers: needed for truly asynchronous GPU <-> CPU copies */
    CUDA_CHECK(cudaMallocHost(&h->h_send_hi, hbytes));
    CUDA_CHECK(cudaMallocHost(&h->h_send_lo, hbytes));
    CUDA_CHECK(cudaMallocHost(&h->h_recv_hi, hbytes));
    CUDA_CHECK(cudaMallocHost(&h->h_recv_lo, hbytes));

    CUDA_CHECK(cudaStreamCreateWithFlags(&c.s_comp, cudaStreamNonBlocking));
    CUDA_CHECK(cudaStreamCreateWithFlags(&c.s_halo, cudaStreamNonBlocking));
    CUDA_CHECK(cudaEventCreateWithFlags(&c.ev_step, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&c.ev_halo, cudaEventDisableTiming));

    /* ---------------- run with the chosen layout ---------------- */
    double t_loc = aos ? simulate<true >(&c, overlap)
                       : simulate<false>(&c, overlap);

    double t_max;
    MPI_Reduce(&t_loc, &t_max, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    /* ---------------- results ---------------- */
    double *h_rho  = (double *)malloc(own * sizeof(double));
    double *h_umag = (double *)malloc(own * sizeof(double));
    if (!h_rho || !h_umag) { fprintf(stderr, "malloc failed\n"); MPI_Abort(MPI_COMM_WORLD, 1); }
    CUDA_CHECK(cudaMemcpy(h_rho,  c.rho,  own * sizeof(double), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_umag, c.umag, own * sizeof(double), cudaMemcpyDeviceToHost));

    double mass_loc = 0.0, mass;
    for (size_t k = 0; k < own; k++) mass_loc += h_rho[k];
    MPI_Reduce(&mass_loc, &mass, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        double mlups = (double)nx * ny * steps / t_max / 1e6;
        printf("time %.3f s   %.1f MLUPS (%.1f per GPU)   total mass %.6f\n",
               t_max, mlups, mlups / P, mass);
        fflush(stdout);
    }

    /* benchmarks: LBM_NO_OUTPUT=1 skips gathering and writing velocity.dat */
    const char *noout = getenv("LBM_NO_OUTPUT");
    int write_out = !(noout && noout[0] && strcmp(noout, "0") != 0);

    /* gather all blocks on rank 0, then place them in the global grid */
    int *counts = NULL, *displs = NULL;
    double *ublocks = NULL, *ufull = NULL;
    if (write_out && rank == 0) {
        counts  = (int *)malloc(P * sizeof(int));
        displs  = (int *)malloc(P * sizeof(int));
        ublocks = (double *)malloc((size_t)nx * ny * sizeof(double));
        ufull   = (double *)malloc((size_t)nx * ny * sizeof(double));
        for (int r = 0, off = 0; r < P; r++) {
            int nl, st;
            slab(split == SPLIT_Y ? ny : nx, P, r, &nl, &st);
            counts[r] = nl * (split == SPLIT_Y ? nx : ny);
            displs[r] = off;
            off += counts[r];
        }
    }
    if (write_out)
        MPI_Gatherv(h_umag, (int)own, MPI_DOUBLE,
                    ublocks, counts, displs, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    if (write_out && rank == 0) {
        for (int r = 0; r < P; r++) {
            int nl, st, bx0, by0, bnx, bny;
            slab(split == SPLIT_Y ? ny : nx, P, r, &nl, &st);
            if (split == SPLIT_Y) { bx0 = 0;  by0 = st; bnx = nx; bny = nl; }
            else                  { bx0 = st; by0 = 0;  bnx = nl; bny = ny; }
            for (int y = 0; y < bny; y++)
                for (int x = 0; x < bnx; x++)
                    ufull[(size_t)(by0 + y) * nx + bx0 + x] =
                        ublocks[displs[r] + (size_t)y * bnx + x];
        }

        FILE *fp = fopen("velocity.dat", "w");
        if (!fp) { fprintf(stderr, "cannot open velocity.dat\n"); MPI_Abort(MPI_COMM_WORLD, 1); }
        for (int y = 0; y < ny; y++) {
            for (int x = 0; x < nx; x++)
                fprintf(fp, "%.5e ", ufull[(size_t)y * nx + x]);
            fputc('\n', fp);
        }
        fclose(fp);
        free(counts); free(displs); free(ublocks); free(ufull);
    }

    /* ---------------- clean up ---------------- */
    free(h_rho); free(h_umag);
    CUDA_CHECK(cudaEventDestroy(c.ev_step));
    CUDA_CHECK(cudaEventDestroy(c.ev_halo));
    CUDA_CHECK(cudaStreamDestroy(c.s_comp));
    CUDA_CHECK(cudaStreamDestroy(c.s_halo));
    CUDA_CHECK(cudaFree(c.A));   CUDA_CHECK(cudaFree(c.B));
    CUDA_CHECK(cudaFree(c.solid));
    CUDA_CHECK(cudaFree(c.rho)); CUDA_CHECK(cudaFree(c.umag));
    CUDA_CHECK(cudaFree(h->d_send_hi)); CUDA_CHECK(cudaFree(h->d_send_lo));
    CUDA_CHECK(cudaFree(h->d_recv_hi)); CUDA_CHECK(cudaFree(h->d_recv_lo));
    CUDA_CHECK(cudaFreeHost(h->h_send_hi)); CUDA_CHECK(cudaFreeHost(h->h_send_lo));
    CUDA_CHECK(cudaFreeHost(h->h_recv_hi)); CUDA_CHECK(cudaFreeHost(h->h_recv_lo));
    MPI_Finalize();
    return 0;
}