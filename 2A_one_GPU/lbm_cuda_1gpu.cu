/*
 * lbm_cuda.cu  --  D2Q9 Lattice-Boltzmann, flow past a cylinder in a channel,
 *                  on a single NVIDIA GPU with CUDA.
 *
 * Same physics, parameters and output as lbm_mpi.c, so the two versions can be
 * compared directly (velocity field and MLUPS).
 *
 * ---------------------------------------------------------------------------
 * Build (on a DelftBlue GPU node, after `module load 2026 cuda`):
 *     nvcc -O3 -arch=sm_80 -o lbm_cuda lbm_cuda.cu     # A100
 *     nvcc -O3 -arch=sm_70 -o lbm_cuda lbm_cuda.cu     # V100
 *
 * Run:
 *     ./lbm_cuda [nx] [ny] [steps] [Re] [block]
 *     e.g. ./lbm_cuda 400 100 20000 100 128
 *
 * ---------------------------------------------------------------------------
 * Input (command line, all optional, positional, in this order):
 *   nx     grid width  in cells                      (int,    default 400)
 *   ny     grid height in cells, <= 65535            (int,    default 100)
 *   steps  number of time steps                      (int,    default 20000)
 *   Re     Reynolds number, Re = u_in * D / nu       (double, default 100)
 *   block  threads per CUDA block along x, 1..1024;   (int,    default 128)
 *          use a multiple of 32 (warp size), e.g. 64/128/256/512
 *
 * Fixed in the code (edit to change), identical to lbm_mpi.c:
 *   u_in = 0.05                    inlet velocity (lattice units, keep <~0.1)
 *   cylinder: centre (nx/5, ny/2), radius ny/10   (so D = ny/5)
 *   derived:  nu = u_in*D/Re,  tau = 3*nu + 0.5   (tau must stay > 0.5)
 *
 * Output:
 *   stdout        GPU name, parameters, runtime, MLUPS, effective bandwidth,
 *                 total mass
 *   velocity.dat  |u| per cell, ny lines of nx values (plot_velocity.py)
 *
 * Requires: CUDA toolkit (nvcc) and an NVIDIA GPU. No input files.
 *
 * ---------------------------------------------------------------------------
 * Data layout (SoA, Structure of Arrays), in GPU memory:
 *   f[i][y][x]  ->  index  (i*ny + y)*nx + x
 *   All f_i of one direction are contiguous, so the 32 threads of a warp
 *   (neighbouring x) read/write consecutive addresses -> coalesced access.
 *
 * Thread mapping: one thread per cell.
 *   block = (block, 1),  grid = (ceil(nx/block), ny)
 *   x = blockIdx.x*blockDim.x + threadIdx.x,   y = blockIdx.y
 *
 * Per time step (host launches, GPU executes):
 *   lbm_step  : pull (streaming) + bounce-back + BGK collide + inlet, A -> B
 *   outlet    : zero-gradient outflow, copy column nx-2 -> nx-1 in B
 *   swap(A,B) : pointer swap on the host, no data copied
 *
 * Boundaries:
 *   cylinder, top and bottom wall : full-way bounce-back (no-slip)
 *   inlet  (x = 0)                : f = f_eq(rho = 1, u = (u_in, 0))
 *   outlet (x = nx-1)             : zero gradient, df/dx = 0 (free exit)
 * ---------------------------------------------------------------------------
 */
#include <cuda_runtime.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#define Q 9

/* D2Q9 lattice constants, in fast read-only constant memory */
__constant__ int    c_ex[Q]  = {0, 1, 0, -1, 0, 1, -1, -1, 1};
__constant__ int    c_ey[Q]  = {0, 0, 1, 0, -1, 1, 1, -1, -1};
__constant__ int    c_opp[Q] = {0, 3, 4, 1, 2, 7, 8, 5, 6};
__constant__ double c_w[Q]   = {4.0/9,  1.0/9,  1.0/9,  1.0/9,  1.0/9,
                                1.0/36, 1.0/36, 1.0/36, 1.0/36};

/* Abort with a readable message if a CUDA call fails */
#define CUDA_CHECK(call)                                                      \
    do {                                                                      \
        cudaError_t err_ = (call);                                            \
        if (err_ != cudaSuccess) {                                            \
            fprintf(stderr, "CUDA error \"%s\" at %s:%d\n",                   \
                    cudaGetErrorString(err_), __FILE__, __LINE__);            \
            exit(EXIT_FAILURE);                                               \
        }                                                                     \
    } while (0)

/* Equilibrium distribution for direction i */
__device__ __forceinline__ double feq(int i, double rho, double ux, double uy)
{
    double eu  = c_ex[i] * ux + c_ey[i] * uy;
    double usq = ux * ux + uy * uy;
    return c_w[i] * rho * (1.0 + 3.0 * eu + 4.5 * eu * eu - 1.5 * usq);
}

/* ------------------------------------------------------------------------- */
/* InitKernel: mark solid cells, set A and B to equilibrium.                 */
/* ------------------------------------------------------------------------- */
__global__ void init_kernel(double *A, double *B, unsigned char *solid,
                            int nx, int ny, double cx, double cy, double R,
                            double u_in)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y;
    if (x >= nx) return;                                  /* surplus thread */

    size_t N = (size_t)nx * ny;                           /* cells          */
    size_t c = (size_t)y * nx + x;                        /* this cell      */

    double dx = x - cx, dy = y - cy;
    int s = (dx * dx + dy * dy <= R * R);                 /* inside cylinder */
    solid[c] = (unsigned char)s;

    double u = s ? 0.0 : u_in;
    for (int i = 0; i < Q; i++)
        A[i * N + c] = B[i * N + c] = feq(i, 1.0, u, 0.0);
}

/* ------------------------------------------------------------------------- */
/* LBMStep: one thread = one cell. Pull from A, collide, write own cell in B. */
/* ------------------------------------------------------------------------- */
__global__ void lbm_step(const double *__restrict__ A, double *__restrict__ B,
                         const unsigned char *__restrict__ solid,
                         int nx, int ny, double tau, double u_in)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y;
    if (x >= nx) return;

    size_t N = (size_t)nx * ny;
    size_t c = (size_t)y * nx + x;
    if (solid[c]) return;                                 /* obstacle cell  */

    /* pull (= streaming) with bounce-back; values stay in registers */
    double f[Q], rho = 0.0, ux = 0.0, uy = 0.0;
#pragma unroll
    for (int i = 0; i < Q; i++) {
        int xs = (x - c_ex[i] + nx) % nx;   /* x = 0 / nx-1 are fixed by BCs  */
        int ys = y - c_ey[i];
        size_t cs = (size_t)ys * nx + xs;
        if (ys < 0 || ys >= ny || solid[cs])              /* wall or cylinder */
            f[i] = A[c_opp[i] * N + c];                   /* bounce-back      */
        else
            f[i] = A[i * N + cs];
        rho += f[i];
        ux  += f[i] * c_ex[i];
        uy  += f[i] * c_ey[i];
    }
    ux /= rho;
    uy /= rho;

    if (x == 0) {                                         /* inlet           */
#pragma unroll
        for (int i = 0; i < Q; i++)
            B[i * N + c] = feq(i, 1.0, u_in, 0.0);
    } else {                                              /* BGK collision   */
#pragma unroll
        for (int i = 0; i < Q; i++)
            B[i * N + c] = f[i] - (f[i] - feq(i, rho, ux, uy)) / tau;
    }
}

/* ------------------------------------------------------------------------- */
/* Outlet: zero-gradient outflow, one thread per row: B(nx-1,y) = B(nx-2,y). */
/* Separate kernel, so lbm_step has finished writing column nx-2.            */
/* ------------------------------------------------------------------------- */
__global__ void outlet_kernel(double *B, const unsigned char *solid,
                              int nx, int ny)
{
    int y = blockIdx.x * blockDim.x + threadIdx.x;
    if (y >= ny) return;

    size_t N = (size_t)nx * ny;
    size_t c = (size_t)y * nx + (nx - 1);
    if (solid[c]) return;
    for (int i = 0; i < Q; i++)
        B[i * N + c] = B[i * N + c - 1];
}

/* ------------------------------------------------------------------------- */
/* MacroKernel: density and |u| per cell from the final distribution.       */
/* ------------------------------------------------------------------------- */
__global__ void macro_kernel(const double *A, const unsigned char *solid,
                             double *rho_out, double *umag_out, int nx, int ny)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y;
    if (x >= nx) return;

    size_t N = (size_t)nx * ny;
    size_t c = (size_t)y * nx + x;
    double rho = 0.0, ux = 0.0, uy = 0.0;
    if (!solid[c])
        for (int i = 0; i < Q; i++) {
            double fi = A[i * N + c];
            rho += fi; ux += fi * c_ex[i]; uy += fi * c_ey[i];
        }
    rho_out[c]  = rho;
    umag_out[c] = rho > 0.0 ? sqrt(ux * ux + uy * uy) / rho : 0.0;
}

/* ========================================================================= */
int main(int argc, char **argv)
{
    /* ---------------- 1. parameters (lattice units) ---------------- */
    int    nx    = argc > 1 ? atoi(argv[1]) : 400;
    int    ny    = argc > 2 ? atoi(argv[2]) : 100;
    int    steps = argc > 3 ? atoi(argv[3]) : 20000;
    double Re    = argc > 4 ? atof(argv[4]) : 100.0;
    int    block = argc > 5 ? atoi(argv[5]) : 128;

    double u_in = 0.05;
    double cx = nx / 5.0, cy = ny / 2.0, R = ny / 10.0;
    double nu  = u_in * (2.0 * R) / Re;
    double tau = 3.0 * nu + 0.5;

    if (nx < 3 || ny < 1 || ny > 65535 || steps < 1 || block < 1 || block > 1024) {
        fprintf(stderr, "invalid input: need nx>=3, 1<=ny<=65535, steps>=1, "
                        "1<=block<=1024\n");
        return EXIT_FAILURE;
    }
    if (block % 32 != 0)
        fprintf(stderr, "warning: block=%d is not a multiple of 32 (warp size)\n", block);
    if (tau < 0.51)
        fprintf(stderr, "warning: tau=%.4f is close to 0.5, may be unstable; "
                        "increase ny or lower Re\n", tau);

    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("GPU: %s\n", prop.name);
    printf("nx=%d ny=%d steps=%d block=%d  Re=%.1f tau=%.4f\n",
           nx, ny, steps, block, Re, tau);

    /* ---------------- 2. GPU memory (SoA) ---------------- */
    size_t N      = (size_t)nx * ny;
    size_t fbytes = Q * N * sizeof(double);
    double *d_A, *d_B, *d_rho, *d_umag;
    unsigned char *d_solid;
    CUDA_CHECK(cudaMalloc(&d_A, fbytes));
    CUDA_CHECK(cudaMalloc(&d_B, fbytes));
    CUDA_CHECK(cudaMalloc(&d_solid, N));
    CUDA_CHECK(cudaMalloc(&d_rho,  N * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_umag, N * sizeof(double)));

    /* ---------------- 3. thread mapping: 1 thread per cell ---------------- */
    dim3 blk(block, 1);
    dim3 grid((nx + block - 1) / block, ny);
    int  out_threads = 128;
    int  out_blocks  = (ny + out_threads - 1) / out_threads;

    /* ---------------- 4. initialize on the GPU ---------------- */
    init_kernel<<<grid, blk>>>(d_A, d_B, d_solid, nx, ny, cx, cy, R, u_in);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    /* ---------------- 5. time loop ---------------- */
    cudaEvent_t t0, t1;
    CUDA_CHECK(cudaEventCreate(&t0));
    CUDA_CHECK(cudaEventCreate(&t1));
    CUDA_CHECK(cudaEventRecord(t0));

    for (int t = 0; t < steps; t++) {
        lbm_step<<<grid, blk>>>(d_A, d_B, d_solid, nx, ny, tau, u_in);
        outlet_kernel<<<out_blocks, out_threads>>>(d_B, d_solid, nx, ny);
        double *tmp = d_A; d_A = d_B; d_B = tmp;          /* swap pointers */
    }
    CUDA_CHECK(cudaGetLastError());                       /* launch errors */

    CUDA_CHECK(cudaEventRecord(t1));
    CUDA_CHECK(cudaEventSynchronize(t1));                 /* wait for GPU  */
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, t0, t1));
    double sec = ms / 1e3;

    /* ---------------- 6. results ---------------- */
    macro_kernel<<<grid, blk>>>(d_A, d_solid, d_rho, d_umag, nx, ny);
    CUDA_CHECK(cudaGetLastError());

    double *h_rho  = (double *)malloc(N * sizeof(double));
    double *h_umag = (double *)malloc(N * sizeof(double));
    if (!h_rho || !h_umag) { fprintf(stderr, "malloc failed\n"); return EXIT_FAILURE; }
    CUDA_CHECK(cudaMemcpy(h_rho,  d_rho,  N * sizeof(double), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_umag, d_umag, N * sizeof(double), cudaMemcpyDeviceToHost));

    double mass = 0.0;
    for (size_t c = 0; c < N; c++) mass += h_rho[c];

    double mlups = (double)N * steps / sec / 1e6;
    double gbs   = mlups * 1e6 * 2.0 * Q * sizeof(double) / 1e9; /* 9 reads + 9 writes */
    printf("time %.3f s   %.1f MLUPS   ~%.0f GB/s effective   total mass %.6f\n",
           sec, mlups, gbs, mass);

    FILE *fp = fopen("velocity.dat", "w");
    if (!fp) { fprintf(stderr, "cannot open velocity.dat\n"); return EXIT_FAILURE; }
    for (int y = 0; y < ny; y++) {
        for (int x = 0; x < nx; x++)
            fprintf(fp, "%.5e ", h_umag[(size_t)y * nx + x]);
        fputc('\n', fp);
    }
    fclose(fp);

    /* ---------------- 7. clean up ---------------- */
    free(h_rho); free(h_umag);
    CUDA_CHECK(cudaEventDestroy(t0));
    CUDA_CHECK(cudaEventDestroy(t1));
    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_solid));
    CUDA_CHECK(cudaFree(d_rho));
    CUDA_CHECK(cudaFree(d_umag));
    return 0;
}