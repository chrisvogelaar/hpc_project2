# Build all LBM solvers into bin/.
# On DelftBlue, load modules first:
#   CPU:  module load 2026 cpu openmpi
#   GPU:  module load 2026 gpu cuda/12.5 openmpi
#
#   make cpu        CPU MPI solver                    (needs mpicc)
#   make gpu        all GPU solvers + test_gpu        (needs nvcc + mpicxx)
#   make all        both
#   make ARCH=sm_90 gpu   build for H100 instead of A100 (sm_80)

MPICC   ?= mpicc
NVCC    ?= nvcc
ARCH    ?= sm_80
CFLAGS  ?= -O3 -march=native
NVFLAGS ?= -O3 -arch=$(ARCH)
MPINV    = $(NVFLAGS) -ccbin mpicxx
BIN      = bin

CPU_BINS = $(BIN)/lbm_mpi
GPU_BINS = $(BIN)/test_gpu $(BIN)/lbm_cuda_1gpu \
           $(BIN)/lbm_2b2_host $(BIN)/lbm_2b2_aware \
           $(BIN)/lbm_soa_aos_host $(BIN)/lbm_soa_aos_aware \
           $(BIN)/lbm_overlap_host $(BIN)/lbm_overlap_aware \
           $(BIN)/lbm_host $(BIN)/lbm_aware

.PHONY: all cpu gpu clean
all: cpu gpu
cpu: $(CPU_BINS)
gpu: $(GPU_BINS)

$(BIN):
	mkdir -p $(BIN)

# Part 1A/1B: sequential (P=1) and multi-core CPU MPI solver
$(BIN)/lbm_mpi: 1AB_one_cpu/lbm_mpi.c | $(BIN)
	$(MPICC) $(CFLAGS) -o $@ $< -lm

# Part 2A: single GPU
$(BIN)/test_gpu: 2A_one_GPU/test_gpu.cu | $(BIN)
	$(NVCC) $(NVFLAGS) -o $@ $<
$(BIN)/lbm_cuda_1gpu: 2A_one_GPU/lbm_cuda_1gpu.cu | $(BIN)
	$(NVCC) $(NVFLAGS) -o $@ $<

# Part 2B/2B2: multi-GPU, host-staged vs CUDA-aware MPI
$(BIN)/lbm_2b2_host: 2B2_cuda_aware_MPI/lbm_mpi_cuda.cu | $(BIN)
	$(NVCC) $(MPINV) -o $@ $<
$(BIN)/lbm_2b2_aware: 2B2_cuda_aware_MPI/lbm_mpi_cuda.cu | $(BIN)
	$(NVCC) $(MPINV) -DCUDA_AWARE -o $@ $<

# Part 2B3: SoA/AoS ablation solver, overlap solver, unified solver
$(BIN)/lbm_soa_aos_host: 2B3_optimization/lbm_mpi_cuda_soa_aos.cu | $(BIN)
	$(NVCC) $(MPINV) -o $@ $<
$(BIN)/lbm_soa_aos_aware: 2B3_optimization/lbm_mpi_cuda_soa_aos.cu | $(BIN)
	$(NVCC) $(MPINV) -DCUDA_AWARE -o $@ $<
$(BIN)/lbm_overlap_host: 2B3_optimization/lbm_mpi_cuda_overlap.cu | $(BIN)
	$(NVCC) $(MPINV) -o $@ $<
$(BIN)/lbm_overlap_aware: 2B3_optimization/lbm_mpi_cuda_overlap.cu | $(BIN)
	$(NVCC) $(MPINV) -DCUDA_AWARE -o $@ $<
$(BIN)/lbm_host: 2B3_optimization/lbm_mpi_cuda.cu | $(BIN)
	$(NVCC) $(MPINV) -o $@ $<
$(BIN)/lbm_aware: 2B3_optimization/lbm_mpi_cuda.cu | $(BIN)
	$(NVCC) $(MPINV) -DCUDA_AWARE -o $@ $<

clean:
	rm -rf $(BIN)
