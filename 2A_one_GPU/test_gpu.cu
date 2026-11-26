/*
 * test_gpu.cu  --  check that the CUDA setup on DelftBlue works.
 *
 * Build (on a GPU node, after `source setup-DelftBlue.sh`):
 *     nvcc -O3 -arch=sm_70 -o test_gpu test_gpu.cu
 *   (sm_70 code also runs on the A100; use -arch=sm_80 for A100-only builds)
 * Run:
 *     ./test_gpu
 *
 * What it checks:
 *   1. a GPU is visible           -> prints its name, memory, compute capability
 *   2. a kernel runs correctly    -> c = a + b on 64M doubles, result verified
 *   3. rough memory bandwidth     -> GB/s of the kernel (compare with roofline)
 */
#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>

#define CHECK(call)                                                        \
    do {                                                                   \
        cudaError_t err_ = (call);                                         \
        if (err_ != cudaSuccess) {                                         \
            fprintf(stderr, "CUDA error %s at %s:%d\n",                    \
                    cudaGetErrorString(err_), __FILE__, __LINE__);         \
            exit(1);                                                       \
        }                                                                  \
    } while (0)

__global__ void vec_add(const double *a, const double *b, double *c, size_t n)
{
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) c[i] = a[i] + b[i];
}

int main(void)
{
    /* ---- 1. is there a GPU? ---- */
    int ndev = 0;
    CHECK(cudaGetDeviceCount(&ndev));
    if (ndev == 0) { printf("No GPU found. Are you on a GPU node?\n"); return 1; }

    cudaDeviceProp p;
    CHECK(cudaGetDeviceProperties(&p, 0));
    printf("GPU 0: %s  (compute capability %d.%d, %.1f GB, %d SMs)\n",
           p.name, p.major, p.minor, p.totalGlobalMem / 1e9, p.multiProcessorCount);

    /* ---- 2. run a simple kernel ---- */
    size_t n = (size_t)1 << 26;                  /* 64M doubles = 512 MB per array */
    size_t bytes = n * sizeof(double);

    double *h_a = (double *)malloc(bytes), *h_b = (double *)malloc(bytes),
           *h_c = (double *)malloc(bytes);
    for (size_t i = 0; i < n; i++) { h_a[i] = 1.0 * i; h_b[i] = 2.0; }

    double *d_a, *d_b, *d_c;
    CHECK(cudaMalloc(&d_a, bytes));
    CHECK(cudaMalloc(&d_b, bytes));
    CHECK(cudaMalloc(&d_c, bytes));
    CHECK(cudaMemcpy(d_a, h_a, bytes, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_b, h_b, bytes, cudaMemcpyHostToDevice));

    int threads = 256;
    int blocks  = (int)((n + threads - 1) / threads);

    vec_add<<<blocks, threads>>>(d_a, d_b, d_c, n);   /* warm-up */
    CHECK(cudaGetLastError());
    CHECK(cudaDeviceSynchronize());

    /* ---- 3. time it ---- */
    cudaEvent_t t0, t1;
    CHECK(cudaEventCreate(&t0));
    CHECK(cudaEventCreate(&t1));
    int reps = 20;
    CHECK(cudaEventRecord(t0));
    for (int r = 0; r < reps; r++)
        vec_add<<<blocks, threads>>>(d_a, d_b, d_c, n);
    CHECK(cudaEventRecord(t1));
    CHECK(cudaEventSynchronize(t1));
    float ms = 0;
    CHECK(cudaEventElapsedTime(&ms, t0, t1));

    /* verify */
    CHECK(cudaMemcpy(h_c, d_c, bytes, cudaMemcpyDeviceToHost));
    size_t bad = 0;
    for (size_t i = 0; i < n; i++)
        if (h_c[i] != 1.0 * i + 2.0) bad++;

    double sec = ms / 1e3 / reps;
    double gbs = 3.0 * bytes / sec / 1e9;        /* 2 reads + 1 write per element */
    printf("vec_add: %s (%zu errors)\n", bad ? "FAILED" : "correct", bad);
    printf("time per kernel %.3f ms, bandwidth %.0f GB/s\n", sec * 1e3, gbs);

    cudaFree(d_a); cudaFree(d_b); cudaFree(d_c);
    free(h_a); free(h_b); free(h_c);
    return bad ? 1 : 0;
}