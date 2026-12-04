#!/bin/bash
# Third round of GPU fixes (same settings as run_fix.sh):
#   * DPLASMA's Cholesky task priorities (BENCH_PRIO=1)
#   * end to end with host memory left pageable (BENCH_NO_PIN=1): every GPU's own thread
#     makes its copies, while registering memory holds up all GPUs and costs more per GPU
# Every run states its pinning explicitly (BENCH_PREPIN=1 or BENCH_NO_PIN=1), so the results
# do not depend on the package's default.
set -u
B=$(cd $(dirname $0) && pwd)
W=${W:-$HOME/parsec-jl-build}
OUT=${OUT:-$W/results}; mkdir -p $OUT/nsys
export PATH=$HOME/software/julia-1.12/julia-1.12.7/bin:$PATH
export JULIA_DEPOT_PATH=$W/depot-$(hostname -s)-fix:$W/depot-$(hostname -s):$HOME/.julia
MKLROOT=/apps/spacks/2025-04-15/opt/spack/linux-rocky9-x86_64/gcc-12.4.0/intel-oneapi-mkl-2024.2.2-gmswvhnqpsibivkjbt5nuay46ydpn6n4/mkl/2024.2
export BENCH_MKL_RT=$MKLROOT/lib/libmkl_rt.so MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export BENCH_SCHED=lfq BENCH_KERNELS=lean BENCH_GPU_MEM=80 PARSEC_MCA_device_cuda_memory_use=80
REPS=3; TMO=1200
NSYS=$(command -v nsys)
pjl() {
    PARSEC_JLL_VARIANT=gpufix-cuda timeout $TMO julia -t 16 --project=$W/testenv-fix $B/parsecjl.jl "$@" 2>&1 | grep "^BENCH\|^PROFILE\|rror" \
        || echo "FAILED system=PaRSEC.jl args=$*"
}
trace() {
    local name=$1; shift
    BENCH_NSYS=1 PARSEC_JLL_VARIANT=gpufix-cuda timeout $TMO $NSYS profile -t cuda --capture-range=cudaProfilerApi --capture-range-end=stop \
        -o $OUT/nsys/$name -f true julia -t 16 --project=$W/testenv-fix $B/parsecjl.jl "$@" 2>&1 | grep "^BENCH"
    $NSYS export -t sqlite -o $OUT/nsys/$name.sqlite -f true $OUT/nsys/$name.nsys-rep > /dev/null 2>&1
}
PARSEC_JLL_VARIANT=gpufix-cuda julia -t 4 --project=$W/testenv-fix $B/parsecjl.jl gpu potrf 4096 1024 8 1 1 > /dev/null 2>&1

log=$OUT/fixprio.log
echo "# $(date -Is) $(hostname) section=fixprio" >> $log
export BENCH_PRIO=1
for g in 1 2 4 8; do
    BENCH_PREPIN=1 BENCH_PLACE=1 pjl gpu potrf 61440 2048 32 $g $REPS 1 >> $log
    BENCH_NO_PIN=1 BENCH_PLACE=1 pjl gpu potrf 61440 2048 32 $g $REPS 0 >> $log
done
BENCH_PREPIN=1 BENCH_PLACE=1 pjl gpu potrf 92160 2048 32 8 $REPS 1 >> $log
BENCH_NO_PIN=1 BENCH_PLACE=1 pjl gpu potrf 92160 2048 32 8 $REPS 0 >> $log
for n in 20480 40960; do
    BENCH_PREPIN=1 pjl gpu potrf $n 2048 32 1 $REPS 0 >> $log
    BENCH_NO_PIN=1 pjl gpu potrf $n 2048 32 1 $REPS 0 >> $log
done
unset BENCH_PRIO
for g in 1 2 4; do BENCH_NO_PIN=1 BENCH_PLACE=1 pjl gpu gemm 32768 2048 32 $g $REPS 0 >> $log; done
echo "# $(date -Is) done section=fixprio" >> $log

log=$OUT/fixprof2.log
echo "# $(date -Is) $(hostname) section=fixprof2" >> $log
BENCH_PRIO=1 BENCH_PREPIN=1 BENCH_PLACE=1 trace pjlfix_gpu8_prio gpu potrf 61440 2048 32 8 2 0 | sed 's/variant=\([^ ]*\)/variant=\1+nsys/' >> $log
BENCH_PRIO=1 BENCH_NO_PIN=1 trace pjlfix_gpu1_nopin gpu potrf 40960 2048 32 1 2 0 | sed 's/variant=\([^ ]*\)/variant=\1+nsys/' >> $log
BENCH_PRIO=1 BENCH_NO_PIN=1 BENCH_PLACE=1 trace pjlfix_gpu8_nopin gpu potrf 61440 2048 32 8 2 0 | sed 's/variant=\([^ ]*\)/variant=\1+nsys/' >> $log
echo "# $(date -Is) done section=fixprof2" >> $log
