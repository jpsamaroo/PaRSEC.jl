#!/bin/bash
# End to end (no PaRSEC.pin) on several GPUs: page-locking each tile on first use vs. leaving
# host memory pageable. Registering memory for all GPUs costs more with every GPU (3.8 ms per
# 32 MB tile on one A100, 15.6 ms on eight), while pageable copies are made by each GPU's own
# thread. Same settings as run_fix.sh.
set -u
B=$(cd $(dirname $0) && pwd)
W=${W:-$HOME/parsec-jl-build}
OUT=${OUT:-$W/results}
export PATH=$HOME/software/julia-1.12/julia-1.12.7/bin:$PATH
export JULIA_DEPOT_PATH=$W/depot-$(hostname -s)-fix:$W/depot-$(hostname -s):$HOME/.julia
MKLROOT=/apps/spacks/2025-04-15/opt/spack/linux-rocky9-x86_64/gcc-12.4.0/intel-oneapi-mkl-2024.2.2-gmswvhnqpsibivkjbt5nuay46ydpn6n4/mkl/2024.2
export BENCH_MKL_RT=$MKLROOT/lib/libmkl_rt.so MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export BENCH_SCHED=lfq BENCH_KERNELS=lean BENCH_GPU_MEM=80 PARSEC_MCA_device_cuda_memory_use=80 BENCH_PLACE=1
REPS=3; TMO=1200
pjl() {
    PARSEC_JLL_VARIANT=gpufix-cuda timeout $TMO julia -t 16 --project=$W/testenv-fix $B/parsecjl.jl "$@" 2>&1 | grep "^BENCH\|rror" \
        || echo "FAILED system=PaRSEC.jl args=$*"
}
log=$OUT/fixe2e.log
echo "# $(date -Is) $(hostname) section=fixe2e" >> $log
for g in 2 4 8; do
    pjl gpu potrf 61440 2048 32 $g $REPS 0 >> $log
    BENCH_NO_PIN=1 pjl gpu potrf 61440 2048 32 $g $REPS 0 >> $log
done
BENCH_NO_PIN=1 pjl gpu potrf 61440 2048 32 1 $REPS 0 >> $log
BENCH_NO_PIN=1 BENCH_PLACE=0 pjl gpu potrf 40960 2048 32 1 $REPS 0 >> $log
pjl gpu gemm 32768 2048 32 8 $REPS 0 >> $log
BENCH_NO_PIN=1 pjl gpu gemm 32768 2048 32 8 $REPS 0 >> $log
echo "# $(date -Is) done section=fixe2e" >> $log
