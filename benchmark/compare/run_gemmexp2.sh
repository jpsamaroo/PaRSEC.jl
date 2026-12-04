#!/bin/bash
# GEMM on eight GPUs: does reusing A and B from the previous repetition slow the later ones down?
set -u
B=$(cd $(dirname $0) && pwd)
W=${W:-$HOME/parsec-jl-build}
OUT=${OUT:-$W/results}
export PATH=$HOME/software/julia-1.12/julia-1.12.7/bin:$PATH
export JULIA_DEPOT_PATH=$W/depot-$(hostname -s)-fix:$W/depot-$(hostname -s):$HOME/.julia
MKLROOT=/apps/spacks/2025-04-15/opt/spack/linux-rocky9-x86_64/gcc-12.4.0/intel-oneapi-mkl-2024.2.2-gmswvhnqpsibivkjbt5nuay46ydpn6n4/mkl/2024.2
export BENCH_MKL_RT=$MKLROOT/lib/libmkl_rt.so MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export BENCH_SCHED=lfq BENCH_KERNELS=lean BENCH_GPU_MEM=80 BENCH_WRITEBACK=1 BENCH_PREPIN=1 BENCH_PLACE=1
export PARSEC_MCA_device_cuda_memory_use=80
TMO=1200
pjl() { PARSEC_JLL_VARIANT=gpufix-cuda timeout $TMO julia -t 16 --project=$W/testenv-fix $B/parsecjl.jl "$@" 2>&1 | grep "^BENCH\|rror" || echo "FAILED system=PaRSEC.jl args=$*"; }
log=$OUT/gemmexp2.log
echo "# $(date -Is) $(hostname) section=gemmexp2" >> $log
BENCH_GEMM_PRIO=1 pjl gpu gemm 32768 2048 32 8 5 0 >> $log
BENCH_GEMM_PRIO=1 BENCH_GEMM_FRESH=1 pjl gpu gemm 32768 2048 32 8 5 1 >> $log
BENCH_GEMM_FRESH=1 pjl gpu gemm 32768 2048 32 8 5 0 >> $log
echo "# $(date -Is) done section=gemmexp2" >> $log
