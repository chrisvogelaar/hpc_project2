/*
 * lbm_mpi_cuda.cu  --  D2Q9 Lattice-Boltzmann, flow past a cylinder in a channel,
 *                      on multiple NVIDIA GPUs with MPI + CUDA.
 *                      Run-time choices: memory layout (SoA / AoS) and
 *                      communication/computation overlap (on / off).
 *
 * One MPI rank per GPU. The domain is split in horizontal slabs (1D decomposition
 * along y), exactly as in lbm_mpi.c; each slab lives in the memory of one GPU and
 * is updated with the same kernel as in lbm_cuda.cu. Neighbouring GPUs exchange
 * one ghost row per side every time step (halo exchange).
 *
 * Same physics, parameters and output as lbm_mpi.c and lbm_cuda.cu. All layout
 * and overlap combinations give exactly the same result; only speed differs.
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
 *          ./lbm_aware [nx] [ny] [steps] [Re] [block] [layout] [overlap]
 *     e.g. srun ./lbm_aware 4000 1000 20000 100 128 soa 1
 *
 * ---------------------------------------------------------------------------
 * Input (command line, all optional, positional, in this order):
 *   nx       grid width  in cells                      (int,    default 400)
 *   ny       grid height in cells, must be >= P        (int,    default 100)
 *   steps    number of time steps                      (int,    default 20000)
 *   Re       Reynolds number, Re = u_in * D / nu       (double, default 100)
 *   block    threads per CUDA block along x, 1..1024;   (int,    default 128)
 *            use a multiple of 32 (warp size)
 *   layout   memory layout of f: "soa" or "aos"        (string, default soa)
 *   overlap  comm_overlap: 1/true/on or 0/false/off    (string, default 1)
 *   P        number of MPI ranks = number of GPUs, set by srun --ntasks / mpirun -np
 *
 * Fixed in the code (edit to change), identical to the other versions:
 *   u_in = 0.05                    inlet velocity (lattice units, keep <~0.1)
 *   cylinder: centre (nx/5, ny/2), radius ny/10   (so D = ny/5)
 *   derived:  nu = u_in*D/Re,  tau = 3*nu + 0.5   (tau must stay > 0.5)
 *
 * Output (rank 0):
 *   stdout        halo mode, layout, overlap, GPUs, parameters, runtime, MLUPS,
 *                 total mass
 *   velocity.dat  |u| per cell, ny lines of nx values (plot_velocity.py)
 *
 * Requires: CUDA toolkit (nvcc), an MPI library, one NVIDIA GPU per rank.
 *
 * ---------------------------------------------------------------------------
 * Data layout per rank, local rows ly = 0 .. ny_loc+1 (nrows = ny_loc + 2):
 *   SoA  f[i][ly][x]  ->  index  (i*nrows + ly)*nx + x     (coalesced)
 *   AoS  f[ly][x][i]  ->  index  (ly*nx + x)*9 + i         (strided)
 *   ly = 0          bottom ghost row (filled by rank below)
 *   ly = 1..ny_loc  rows owned by this rank (global row y0 + ly - 1)
 *   ly = ny_loc+1   top ghost row    (filled by rank above)
 *   Ghost rows outside the global domain (bottom of rank 0, top of rank P-1)
 *   are marked solid, so the walls are handled by bounce-back.
 * The layout is a template parameter (AOS = true/false) of every kernel, so the
 * index formula is fixed at compile time; the host picks the variant once.
 *
 * Halo exchange: only the 3 populations that cross a slab boundary,
 *   up-moving   f2,f5,f6 of row ny_loc -> ghost row 0        of rank above
 *   down-moving f4,f7,f8 of row 1      -> ghost row ny_loc+1 of rank below
 * gathered by a pack kernel into one message per neighbour.
 *
 * Time step, overlap = 0 (one stream, everything in sequence):
 *   pack -> [D2H] -> 2x MPI_Sendrecv -> [H2D] -> unpack
 *   -> lbm_step(rows 1..ny_loc) -> outlet -> swap
 *
 * Time step, overlap = 1 (two CUDA streams + non-blocking MPI):
 *   s_halo: pack -> [D2H]                 ...  [H2D] -> unpack --+
 *   s_comp:        lbm_step(interior rows 2..ny_loc-1)           |
 *   host:          sync s_halo -> MPI_Irecv x2 + MPI_Isend x2    |
 *                  -> MPI_Waitall                                |
 *   s_comp: (waits for unpack) lbm_step(rows 1, ny_loc) -> outlet <+ -> swap
 * Only rows 1 and ny_loc read the ghost rows, so the interior is computed
 * while the messages travel: step time ~ max(T_comm, T_interior) + T_edges.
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

/* ========================================================================= */
/* Kernels                                                                   */
/* ========================================================================= */

/* InitKernel: all local rows incl. ghosts. Mark solid (cylinder or outside
 * the global domain = wall), set A and B to equilibrium.
 * grid = (ceil(nx/block), ny_loc+2) */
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

/* LBMStep: one thread per cell of a range of own rows, ly = ly0 + blockIdx.y.
 * Pull from A (bounce-back at solid sources), BGK collide, inlet, write B.
 * grid = (ceil(nx/block), number of rows in the range) */
template <bool AOS>
__global__ void lbm_step(const double *__restrict__ A, double *__restrict__ B,
                         const unsigned char *__restrict__ solid,
                         int nx, int ny_loc, double tau, double u_in, int ly0)
{
    int x  = blockIdx.x * blockDim.x + threadIdx.x;
    int ly = ly0 + blockIdx.y;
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

/* ========================================================================= */
/* Host side: context, halo buffers, one time step (blocking or overlapped)  */
/* ========================================================================= */
typedef struct {
    double *d_send_up, *d_send_dn, *d_recv_up, *d_recv_dn;   /* GPU buffers    */
    double *h_send_up, *h_send_dn, *h_recv_up, *h_recv_dn;   /* pinned host    */
    int count;                                               /* 3*nx doubles   */
} Halo;

typedef struct {
    /* problem */
    int nx, ny, ny_loc, y0, steps, block, up, down;
    double cx, cy, R, u_in, tau;
    /* GPU data (A = current state, swapped every step) */
    double *A, *B, *rho, *umag;
    unsigned char *solid;
    Halo halo;
    /* streams and events */
    cudaStream_t s_comp, s_halo;
    cudaEvent_t  ev_step;     /* on s_comp: previous step completely done   */
    cudaEvent_t  ev_halo;     /* on s_halo: ghost rows of A are filled      */
} Ctx;

/* Launch lbm_step for local rows ly0 .. ly0+nrows-1 on a stream. */
template <bool AOS>
static void launch_rows(Ctx *c, int ly0, int nrows, cudaStream_t s)
{
    if (nrows <= 0) return;
    dim3 blk(c->block, 1);
    dim3 grid((c->nx + c->block - 1) / c->block, nrows);
    lbm_step<AOS><<<grid, blk, 0, s>>>(c->A, c->B, c->solid, c->nx, c->ny_loc,
                                       c->tau, c->u_in, ly0);
}

template <bool AOS>
static void launch_outlet(Ctx *c, cudaStream_t s)
{
    int t = 128, b = (c->ny_loc + t - 1) / t;
    outlet_kernel<AOS><<<b, t, 0, s>>>(c->B, c->solid, c->nx, c->ny_loc);
}

/* Send / receive buffers as seen by MPI: GPU or host memory. */
#ifdef CUDA_AWARE
#define SEND_UP(h) ((h)->d_send_up)
#define SEND_DN(h) ((h)->d_send_dn)
#define RECV_UP(h) ((h)->d_recv_up)
#define RECV_DN(h) ((h)->d_recv_dn)
#else
#define SEND_UP(h) ((h)->h_send_up)
#define SEND_DN(h) ((h)->h_send_dn)
#define RECV_UP(h) ((h)->h_recv_up)
#define RECV_DN(h) ((h)->h_recv_dn)
#endif

/* pack on stream s (+ copy to host in the staged build) */
template <bool AOS>
static void pack_async(Ctx *c, cudaStream_t s)
{
    Halo *h = &c->halo;
    int t = 128, b = (c->nx + t - 1) / t;
    pack_kernel<AOS><<<b, t, 0, s>>>(c->A, h->d_send_up, h->d_send_dn, c->nx, c->ny_loc);
#ifndef CUDA_AWARE
    size_t bytes = (size_t)h->count * sizeof(double);
    CUDA_CHECK(cudaMemcpyAsync(h->h_send_up, h->d_send_up, bytes, cudaMemcpyDeviceToHost, s));
    CUDA_CHECK(cudaMemcpyAsync(h->h_send_dn, h->d_send_dn, bytes, cudaMemcpyDeviceToHost, s));
#endif
}

/* (copy from host in the staged build +) unpack on stream s */
template <bool AOS>
static void unpack_async(Ctx *c, cudaStream_t s)
{
    Halo *h = &c->halo;
    int has_down = c->down != MPI_PROC_NULL, has_up = c->up != MPI_PROC_NULL;
#ifndef CUDA_AWARE
    size_t bytes = (size_t)h->count * sizeof(double);
    if (has_down)
        CUDA_CHECK(cudaMemcpyAsync(h->d_recv_dn, h->h_recv_dn, bytes, cudaMemcpyHostToDevice, s));
    if (has_up)
        CUDA_CHECK(cudaMemcpyAsync(h->d_recv_up, h->h_recv_up, bytes, cudaMemcpyHostToDevice, s));
#endif
    int t = 128, b = (c->nx + t - 1) / t;
    unpack_kernel<AOS><<<b, t, 0, s>>>(c->A, h->d_recv_dn, h->d_recv_up,
                                       c->nx, c->ny_loc, has_down, has_up);
}

/* ---- overlap = 0: everything in sequence on one stream ---------------------- */
template <bool AOS>
static void step_blocking(Ctx *c)
{
    Halo *h = &c->halo;
    cudaStream_t s = c->s_comp;

    pack_async<AOS>(c, s);
    CUDA_CHECK(cudaStreamSynchronize(s));         /* buffers ready for MPI */

    MPI_Sendrecv(SEND_UP(h), h->count, MPI_DOUBLE, c->up,   0,
                 RECV_DN(h), h->count, MPI_DOUBLE, c->down, 0,
                 MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    MPI_Sendrecv(SEND_DN(h), h->count, MPI_DOUBLE, c->down, 1,
                 RECV_UP(h), h->count, MPI_DOUBLE, c->up,   1,
                 MPI_COMM_WORLD, MPI_STATUS_IGNORE);

    unpack_async<AOS>(c, s);
    launch_rows<AOS>(c, 1, c->ny_loc, s);         /* all own rows */
    launch_outlet<AOS>(c, s);

    double *tmp = c->A; c->A = c->B; c->B = tmp;
}

/* ---- overlap = 1: interior computed while the halo is exchanged ------------- */
template <bool AOS>
static void step_overlap(Ctx *c)
{
    Halo *h = &c->halo;
    int ny_loc = c->ny_loc;

    /* 1. pack the edge rows of A on s_halo, after the previous step finished */
    CUDA_CHECK(cudaStreamWaitEvent(c->s_halo, c->ev_step, 0));
    pack_async<AOS>(c, c->s_halo);

    /* 2. interior rows 2..ny_loc-1 on s_comp: they never read ghost rows */
    launch_rows<AOS>(c, 2, ny_loc - 2, c->s_comp);

    /* 3. wait only for the (small) pack work; the interior keeps running.
     *    This also guarantees the previous unpack no longer reads recv buffers. */
    CUDA_CHECK(cudaStreamSynchronize(c->s_halo));

    /* 4. non-blocking exchange, both directions at the same time */
    MPI_Request req[4];
    MPI_Irecv(RECV_DN(h), h->count, MPI_DOUBLE, c->down, 0, MPI_COMM_WORLD, &req[0]);
    MPI_Irecv(RECV_UP(h), h->count, MPI_DOUBLE, c->up,   1, MPI_COMM_WORLD, &req[1]);
    MPI_Isend(SEND_UP(h), h->count, MPI_DOUBLE, c->up,   0, MPI_COMM_WORLD, &req[2]);
    MPI_Isend(SEND_DN(h), h->count, MPI_DOUBLE, c->down, 1, MPI_COMM_WORLD, &req[3]);
    MPI_Waitall(4, req, MPI_STATUSES_IGNORE);

    /* 5. fill the ghost rows of A on s_halo, then signal s_comp */
    unpack_async<AOS>(c, c->s_halo);
    CUDA_CHECK(cudaEventRecord(c->ev_halo, c->s_halo));

    /* 6. edge rows 1 and ny_loc (need the ghosts), then the outlet */
    CUDA_CHECK(cudaStreamWaitEvent(c->s_comp, c->ev_halo, 0));
    launch_rows<AOS>(c, 1, 1, c->s_comp);
    if (ny_loc > 1) launch_rows<AOS>(c, ny_loc, 1, c->s_comp);
    launch_outlet<AOS>(c, c->s_comp);
    CUDA_CHECK(cudaEventRecord(c->ev_step, c->s_comp));

    double *tmp = c->A; c->A = c->B; c->B = tmp;
}

/* ---- init, time loop, macroscopic output; returns local loop time ----------- */
template <bool AOS>
static double simulate(Ctx *c, int overlap)
{
    int nx = c->nx, ny_loc = c->ny_loc;
    dim3 blk(c->block, 1);
    dim3 grid_all((nx + c->block - 1) / c->block, ny_loc + 2);   /* incl. ghosts */
    dim3 grid_own((nx + c->block - 1) / c->block, ny_loc);       /* own rows     */

    init_kernel<AOS><<<grid_all, blk, 0, c->s_comp>>>(c->A, c->B, c->solid, nx, c->ny,
                                                      ny_loc, c->y0, c->cx, c->cy,
                                                      c->R, c->u_in);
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

    macro_kernel<AOS><<<grid_own, blk>>>(c->A, c->solid, c->rho, c->umag, nx, ny_loc);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    return t_loc;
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

    int aos;
    if      (!strcmp(layout, "soa") || !strcmp(layout, "SoA")) aos = 0;
    else if (!strcmp(layout, "aos") || !strcmp(layout, "AoS")) aos = 1;
    else {
        if (rank == 0) fprintf(stderr, "invalid layout \"%s\": use soa or aos\n", layout);
        MPI_Finalize();
        return EXIT_FAILURE;
    }
    int ok, overlap = parse_bool(ovl_arg, &ok);
    if (!ok) {
        if (rank == 0) fprintf(stderr, "invalid overlap \"%s\": use 1/true/on or 0/false/off\n", ovl_arg);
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
        printf("overlap: %s\n", overlap ? "on  (interior computed during halo exchange)"
                                        : "off (halo exchange, then compute)");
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

    /* ---------------- context + GPU memory ---------------- */
    Ctx c;
    memset(&c, 0, sizeof c);
    c.nx = nx; c.ny = ny; c.ny_loc = ny_loc; c.y0 = y0; c.steps = steps;
    c.block = block; c.up = up; c.down = down;
    c.cx = cx; c.cy = cy; c.R = R; c.u_in = u_in; c.tau = tau;

    size_t ncell  = (size_t)nrows * nx;
    size_t fbytes = Q * ncell * sizeof(double);
    size_t own    = (size_t)ny_loc * nx;
    CUDA_CHECK(cudaMalloc(&c.A, fbytes));
    CUDA_CHECK(cudaMalloc(&c.B, fbytes));
    CUDA_CHECK(cudaMalloc(&c.solid, ncell));
    CUDA_CHECK(cudaMalloc(&c.rho,  own * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&c.umag, own * sizeof(double)));

    Halo *h = &c.halo;
    h->count = 3 * nx;
    size_t hbytes = (size_t)h->count * sizeof(double);
    CUDA_CHECK(cudaMalloc(&h->d_send_up, hbytes));
    CUDA_CHECK(cudaMalloc(&h->d_send_dn, hbytes));
    CUDA_CHECK(cudaMalloc(&h->d_recv_up, hbytes));
    CUDA_CHECK(cudaMalloc(&h->d_recv_dn, hbytes));
    /* pinned host buffers: needed for truly asynchronous GPU <-> CPU copies */
    CUDA_CHECK(cudaMallocHost(&h->h_send_up, hbytes));
    CUDA_CHECK(cudaMallocHost(&h->h_send_dn, hbytes));
    CUDA_CHECK(cudaMallocHost(&h->h_recv_up, hbytes));
    CUDA_CHECK(cudaMallocHost(&h->h_recv_dn, hbytes));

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
    CUDA_CHECK(cudaEventDestroy(c.ev_step));
    CUDA_CHECK(cudaEventDestroy(c.ev_halo));
    CUDA_CHECK(cudaStreamDestroy(c.s_comp));
    CUDA_CHECK(cudaStreamDestroy(c.s_halo));
    CUDA_CHECK(cudaFree(c.A));   CUDA_CHECK(cudaFree(c.B));
    CUDA_CHECK(cudaFree(c.solid));
    CUDA_CHECK(cudaFree(c.rho)); CUDA_CHECK(cudaFree(c.umag));
    CUDA_CHECK(cudaFree(h->d_send_up)); CUDA_CHECK(cudaFree(h->d_send_dn));
    CUDA_CHECK(cudaFree(h->d_recv_up)); CUDA_CHECK(cudaFree(h->d_recv_dn));
    CUDA_CHECK(cudaFreeHost(h->h_send_up)); CUDA_CHECK(cudaFreeHost(h->h_send_dn));
    CUDA_CHECK(cudaFreeHost(h->h_recv_up)); CUDA_CHECK(cudaFreeHost(h->h_recv_dn));
    MPI_Finalize();
    return 0;
}