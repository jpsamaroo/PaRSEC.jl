#!/bin/bash
# Validation of the GPU fixes (branch gpu-gap-fixes), same node and settings as run_campaign.sh:
#   * GPU kernels call cuBLAS/cuSOLVER without extra copies or synchronizations (BENCH_KERNELS=lean)
#   * the matrix is page-locked with PaRSEC.pin before the timer (BENCH_PREPIN=1), as DPLASMA
#     pins it when its taskpool is created, outside its factorization time
#   * DPLASMA's tile-to-GPU map through PaRSEC.prefer_gpu! (BENCH_PLACE=1)
#   run_fix.sh <section>...   sections: fixgpu fixmgpu fixgemm fixdpl fixprof
set -u
B=$(cd $(dirname $0) && pwd)
W=${W:-$HOME/parsec-jl-build}
OUT=${OUT:-$W/results}; mkdir -p $OUT/nsys
export PATH=$HOME/software/julia-1.12/julia-1.12.7/bin:$PATH
JULIA=julia
# compile cache of this branch first, then the campaign's (CUDA stack already compiled there)
export JULIA_DEPOT_PATH=$W/depot-$(hostname -s)-fix:$W/depot-$(hostname -s):$HOME/.julia
MKLROOT=/apps/spacks/2025-04-15/opt/spack/linux-rocky9-x86_64/gcc-12.4.0/intel-oneapi-mkl-2024.2.2-gmswvhnqpsibivkjbt5nuay46ydpn6n4/mkl/2024.2
export BENCH_MKL_RT=$MKLROOT/lib/libmkl_rt.so
export MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export BENCH_SCHED=lfq
export BENCH_KERNELS=${BENCH_KERNELS:-lean}
export BENCH_GPU_MEM=${BENCH_GPU_MEM:-80}
export PARSEC_MCA_device_cuda_memory_use=$BENCH_GPU_MEM
DPL=$W/dplasma/build/tests
REPS=${REPS:-3}
TMO=${TMO:-1200}
NSYS=$(command -v nsys)

pjl() {   # PaRSEC.jl (this branch): mode kernel n nb threads gpus reps [check]
    PARSEC_JLL_VARIANT=gpufix-cuda timeout $TMO $JULIA -t 16 --project=$W/testenv-fix $B/parsecjl.jl "$@" 2>&1 | grep "^BENCH\|^PROFILE\|rror" \
        || echo "FAILED system=PaRSEC.jl args=$*"
}
dag() {   # Dagger.jl with the same kernels: mode kernel n nb threads gpus reps [check]
    JULIA_EXCLUSIVE=1 timeout $TMO $JULIA -t 32 --project=$W/daggerenv $B/dagger.jl "$@" 2>&1 | grep "^BENCH\|rror" \
        || echo "FAILED system=Dagger.jl args=$*"
}
dpl() {   # DPLASMA: binary args...
    local bin=$1; shift
    env LD_LIBRARY_PATH=$MKLROOT/lib timeout $TMO $DPL/$bin "$@" 2>&1 | sed 's/\x1b\[[0-9;]*m//g' | grep "TIME(s)\|CORRECT\|INCORRECT\|rror" | sed "s/^/DPLASMA bin=$bin args=[$*] /" \
        || echo "FAILED system=DPLASMA bin=$bin args=$*"
}
trace() {   # nsys trace of the last repetition: name, then pjl arguments
    local name=$1; shift
    BENCH_NSYS=1 PARSEC_JLL_VARIANT=gpufix-cuda timeout $TMO $NSYS profile -t cuda --capture-range=cudaProfilerApi --capture-range-end=stop \
        -o $OUT/nsys/$name -f true $JULIA -t 16 --project=$W/testenv-fix $B/parsecjl.jl "$@" 2>&1 | grep "^BENCH"
    $NSYS export -t sqlite -o $OUT/nsys/$name.sqlite -f true $OUT/nsys/$name.nsys-rep > /dev/null 2>&1
}

# compile this branch once (the depot is shared by all runs below)
PARSEC_JLL_VARIANT=gpufix-cuda $JULIA -t 4 --project=$W/testenv-fix $B/parsecjl.jl gpu potrf 4096 1024 8 1 1 > /dev/null 2>&1
JULIA_EXCLUSIVE=1 $JULIA -t 4 --project=$W/daggerenv $B/dagger.jl gpu potrf 4096 1024 8 1 1 > /dev/null 2>&1

for section in "$@"; do
  log=$OUT/$section.log
  echo "# $(date -Is) $(hostname) section=$section" >> $log
  case $section in
  fixgpu)     # one GPU: end to end (each tile page-locked on first use) and pre-pinned
    for n in 20480 40960 61440; do
      pjl gpu potrf $n 2048 32 1 $REPS 1 >> $log
      BENCH_PREPIN=1 pjl gpu potrf $n 2048 32 1 $REPS 1 >> $log
    done
    dag gpu potrf 40960 2048 32 1 $REPS 1 >> $log ;;
  fixmgpu)    # several GPUs, n = 61440 (and 92160 on 8): pre-pinned, without and with DPLASMA's map
    for g in 1 2 4 8; do
      BENCH_PREPIN=1 pjl gpu potrf 61440 2048 32 $g $REPS 1 >> $log
      BENCH_PREPIN=1 BENCH_PLACE=1 pjl gpu potrf 61440 2048 32 $g $REPS 1 >> $log
    done
    BENCH_PREPIN=1 pjl gpu potrf 92160 2048 32 8 $REPS 0 >> $log
    BENCH_PREPIN=1 BENCH_PLACE=1 pjl gpu potrf 92160 2048 32 8 $REPS 1 >> $log
    pjl gpu potrf 61440 2048 32 8 $REPS 0 >> $log ;;                       # end to end on 8
  fixgemm)    # C += A*B, n = 32768
    for g in 1 2 4 8; do
      BENCH_PREPIN=1 pjl gpu gemm 32768 2048 32 $g $REPS 1 >> $log
      BENCH_PREPIN=1 BENCH_PLACE=1 pjl gpu gemm 32768 2048 32 $g $REPS 1 >> $log
    done ;;
  fixdpl)     # DPLASMA again, to see whether the node changed since the campaign
    dpl testing_dpotrf -N 40960 -t 2048 -c 32 -g 1 -o LFQ --nruns $REPS >> $log
    dpl testing_dpotrf -N 61440 -t 2048 -c 32 -g 8 -o LFQ --nruns $REPS >> $log ;;
  fixprof)    # traces and task-body times of the fixed version
    trace pjlfix_gpu1 gpu potrf 40960 2048 32 1 2 0 | sed 's/variant=\([^ ]*\)/variant=\1+nsys/' >> $log
    BENCH_PREPIN=1 trace pjlfix_gpu1_prepin gpu potrf 40960 2048 32 1 2 0 | sed 's/variant=\([^ ]*\)/variant=\1+nsys/' >> $log
    BENCH_PREPIN=1 BENCH_PLACE=1 trace pjlfix_gpu2 gpu potrf 61440 2048 32 2 2 0 | sed 's/variant=\([^ ]*\)/variant=\1+nsys/' >> $log
    BENCH_PREPIN=1 BENCH_PLACE=1 trace pjlfix_gpu8 gpu potrf 61440 2048 32 8 2 0 | sed 's/variant=\([^ ]*\)/variant=\1+nsys/' >> $log
    BENCH_PREPIN=1 BENCH_PLACE=1 BENCH_PROFILE=1 pjl gpu potrf 61440 2048 32 8 2 0 | sed '/^BENCH/s/variant=\([^ ]*\)/variant=\1+profiled/' >> $log ;;
  esac
  echo "# $(date -Is) done section=$section" >> $log
done
