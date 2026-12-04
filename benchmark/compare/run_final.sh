#!/bin/bash
# The final version of branch gpu-gap-fixes on guyot: test suite, then the GPU benchmarks
# (lean kernels, DPLASMA's placement and priorities; host memory pageable or pinned with
# PaRSEC.pin before the timer) and traces. Same settings as run_campaign.sh.
set -u
B=$(cd $(dirname $0) && pwd)
W=${W:-$HOME/parsec-jl-build}
OUT=${OUT:-$W/results}; mkdir -p $OUT/nsys
export PATH=$HOME/software/julia-1.12/julia-1.12.7/bin:$PATH
export JULIA_DEPOT_PATH=$W/depot-$(hostname -s)-fix:$W/depot-$(hostname -s):$HOME/.julia
MKLROOT=/apps/spacks/2025-04-15/opt/spack/linux-rocky9-x86_64/gcc-12.4.0/intel-oneapi-mkl-2024.2.2-gmswvhnqpsibivkjbt5nuay46ydpn6n4/mkl/2024.2
export BENCH_MKL_RT=$MKLROOT/lib/libmkl_rt.so MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export BENCH_SCHED=lfq BENCH_KERNELS=lean BENCH_GPU_MEM=80
REPS=3; TMO=1200
NSYS=$(command -v nsys)
pjl() {
    PARSEC_MCA_device_cuda_memory_use=80 PARSEC_JLL_VARIANT=gpufix-cuda timeout $TMO julia -t 16 --project=$W/testenv-fix $B/parsecjl.jl "$@" 2>&1 \
        | grep "^BENCH\|^PROFILE\|rror" || echo "FAILED system=PaRSEC.jl args=$*"
}
trace() {
    local name=$1; shift
    PARSEC_MCA_device_cuda_memory_use=80 BENCH_NSYS=1 PARSEC_JLL_VARIANT=gpufix-cuda timeout $TMO $NSYS profile -t cuda \
        --capture-range=cudaProfilerApi --capture-range-end=stop -o $OUT/nsys/$name -f true \
        julia -t 16 --project=$W/testenv-fix $B/parsecjl.jl "$@" 2>&1 | grep "^BENCH"
    $NSYS export -t sqlite -o $OUT/nsys/$name.sqlite -f true $OUT/nsys/$name.nsys-rep > /dev/null 2>&1
}

log=$OUT/finaltest.log
echo "# $(date -Is) $(hostname) section=finaltest" >> $log
( cd $B/../.. && PARSEC_JLL_VARIANT=gpufix-cuda PARSEC_TEST_CUDA=true PARSEC_TEST_GPUS=all PARSEC_TEST_THREADS=8 \
    timeout 2400 julia -t 4 --project=$W/testenv-fix test/runtests.jl ) 2>&1 | grep -v "^\s*$" | tail -40 >> $log
echo "# $(date -Is) done section=finaltest" >> $log

log=$OUT/finalchol.log
echo "# $(date -Is) $(hostname) section=finalchol" >> $log
export BENCH_PRIO=1
for g in 1 2 4 8; do
    BENCH_PREPIN=1 BENCH_PLACE=1 pjl gpu potrf 61440 2048 32 $g $REPS 1 >> $log
    BENCH_NO_PIN=1 BENCH_PLACE=1 pjl gpu potrf 61440 2048 32 $g $REPS 1 >> $log
done
BENCH_PREPIN=1 BENCH_PLACE=1 pjl gpu potrf 92160 2048 32 8 $REPS 1 >> $log
BENCH_NO_PIN=1 BENCH_PLACE=1 pjl gpu potrf 92160 2048 32 8 $REPS 0 >> $log
for n in 20480 40960; do
    BENCH_PREPIN=1 pjl gpu potrf $n 2048 32 1 $REPS 1 >> $log
    BENCH_NO_PIN=1 pjl gpu potrf $n 2048 32 1 $REPS 0 >> $log
done
unset BENCH_PRIO
echo "# $(date -Is) done section=finalchol" >> $log

log=$OUT/finalgemm.log
echo "# $(date -Is) $(hostname) section=finalgemm" >> $log
for g in 1 2 4 8; do
    BENCH_PREPIN=1 BENCH_PLACE=1 pjl gpu gemm 32768 2048 32 $g $REPS 1 >> $log
    BENCH_NO_PIN=1 BENCH_PLACE=1 pjl gpu gemm 32768 2048 32 $g $REPS 0 >> $log
done
echo "# $(date -Is) done section=finalgemm" >> $log

log=$OUT/finalprof.log
echo "# $(date -Is) $(hostname) section=finalprof" >> $log
export BENCH_PRIO=1
BENCH_PREPIN=1 trace final_gpu1_prepin gpu potrf 40960 2048 32 1 2 0 | sed 's/variant=\([^ ]*\)/variant=\1+nsys/' >> $log
BENCH_NO_PIN=1 trace final_gpu1_nopin gpu potrf 40960 2048 32 1 2 0 | sed 's/variant=\([^ ]*\)/variant=\1+nsys/' >> $log
BENCH_PREPIN=1 BENCH_PLACE=1 trace final_gpu8_prepin gpu potrf 61440 2048 32 8 2 0 | sed 's/variant=\([^ ]*\)/variant=\1+nsys/' >> $log
BENCH_NO_PIN=1 BENCH_PLACE=1 trace final_gpu8_nopin gpu potrf 61440 2048 32 8 2 0 | sed 's/variant=\([^ ]*\)/variant=\1+nsys/' >> $log
BENCH_PREPIN=1 BENCH_PLACE=1 BENCH_PROFILE=1 pjl gpu potrf 61440 2048 32 8 2 0 | sed '/^BENCH/s/variant=\([^ ]*\)/variant=\1+profiled/' >> $log
echo "# $(date -Is) done section=finalprof" >> $log
