#!/bin/bash
# Trace of PaRSEC.jl's GEMM on eight GPUs (run_gemmprof.sh missed it), both insertion orders.
set -u
B=$(cd $(dirname $0) && pwd)
W=${W:-$HOME/parsec-jl-build}
OUT=${OUT:-$W/results}; mkdir -p $OUT/nsys
export PATH=$HOME/software/julia-1.12/julia-1.12.7/bin:$PATH
export JULIA_DEPOT_PATH=$W/depot-$(hostname -s)-fix:$W/depot-$(hostname -s):$HOME/.julia
MKLROOT=/apps/spacks/2025-04-15/opt/spack/linux-rocky9-x86_64/gcc-12.4.0/intel-oneapi-mkl-2024.2.2-gmswvhnqpsibivkjbt5nuay46ydpn6n4/mkl/2024.2
export BENCH_MKL_RT=$MKLROOT/lib/libmkl_rt.so MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export BENCH_SCHED=lfq BENCH_KERNELS=lean BENCH_GPU_MEM=80 BENCH_WRITEBACK=1 BENCH_PREPIN=1 BENCH_PLACE=1 BENCH_NSYS=1
export PARSEC_MCA_device_cuda_memory_use=80
NSYS=$(command -v nsys); TMO=1200
log=$OUT/gemmprof.log
for order in k tile; do
    BENCH_GEMM_ORDER=$order PARSEC_JLL_VARIANT=gpufix-cuda timeout $TMO $NSYS profile -t cuda --capture-range=cudaProfilerApi --capture-range-end=stop \
        -o $OUT/nsys/final2_gemm8_$order -f true julia -t 16 --project=$W/testenv-fix $B/parsecjl.jl gpu gemm 32768 2048 32 8 2 0 2>&1 | grep "^BENCH" \
        | sed 's/variant=\([^ ]*\)/variant=\1+nsys/' >> $log
    $NSYS export -t sqlite -o $OUT/nsys/final2_gemm8_$order.sqlite -f true $OUT/nsys/final2_gemm8_$order.nsys-rep > /dev/null 2>&1
done
