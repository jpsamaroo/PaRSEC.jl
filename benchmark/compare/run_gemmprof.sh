#!/bin/bash
# GEMM on eight GPUs: traces of PaRSEC.jl and DPLASMA, and a second insertion order.
set -u
B=$(cd $(dirname $0) && pwd)
W=${W:-$HOME/parsec-jl-build}
OUT=${OUT:-$W/results}; mkdir -p $OUT/nsys
export PATH=$HOME/software/julia-1.12/julia-1.12.7/bin:$PATH
export JULIA_DEPOT_PATH=$W/depot-$(hostname -s)-fix:$W/depot-$(hostname -s):$HOME/.julia
MKLROOT=/apps/spacks/2025-04-15/opt/spack/linux-rocky9-x86_64/gcc-12.4.0/intel-oneapi-mkl-2024.2.2-gmswvhnqpsibivkjbt5nuay46ydpn6n4/mkl/2024.2
export BENCH_MKL_RT=$MKLROOT/lib/libmkl_rt.so MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export BENCH_SCHED=lfq BENCH_KERNELS=lean BENCH_GPU_MEM=80 BENCH_WRITEBACK=1 BENCH_PREPIN=1 BENCH_PLACE=1
export PARSEC_MCA_device_cuda_memory_use=80
NSYS=$(command -v nsys); DPL=$W/dplasma/build/tests; TMO=1200
pjl() { PARSEC_JLL_VARIANT=gpufix-cuda timeout $TMO julia -t 16 --project=$W/testenv-fix $B/parsecjl.jl "$@" 2>&1 | grep "^BENCH\|rror" || echo "FAILED system=PaRSEC.jl args=$*"; }
log=$OUT/gemmprof.log
echo "# $(date -Is) $(hostname) section=gemmprof" >> $log
for g in 4 8; do BENCH_GEMM_ORDER=tile pjl gpu gemm 32768 2048 32 $g 3 1 >> $log; done
BENCH_NSYS=1 PARSEC_JLL_VARIANT=gpufix-cuda timeout $TMO $NSYS profile -t cuda --capture-range=cudaProfilerApi --capture-range-end=stop \
    -o $OUT/nsys/final2_gemm8 -f true julia -t 16 --project=$W/testenv-fix $B/parsecjl.jl gpu gemm 32768 2048 32 8 2 0 2>&1 | grep "^BENCH" \
    | sed 's/variant=\([^ ]*\)/variant=\1+nsys/' >> $log
env LD_LIBRARY_PATH=$MKLROOT/lib timeout $TMO $NSYS profile -t cuda -o $OUT/nsys/dpl_gemm8 -f true \
    $DPL/testing_dgemm -N 32768 -M 32768 -K 32768 -t 2048 -c 32 -g 8 -o LFQ --nruns 1 2>&1 | sed 's/\x1b\[[0-9;]*m//g' | grep "TIME(s)" \
    | sed "s/^/DPLASMA bin=testing_dgemm args=[profile] /" >> $log
for f in final2_gemm8 dpl_gemm8; do $NSYS export -t sqlite -o $OUT/nsys/$f.sqlite -f true $OUT/nsys/$f.nsys-rep > /dev/null 2>&1; done
echo "# $(date -Is) done section=gemmprof" >> $log
