#!/bin/bash
# Follow-up to run_campaign.sh (same settings): PaRSEC.jl, Dagger.jl and DPLASMA (PTG and DTD) on one node.
#   run_campaign.sh <section>...   sections: cpu finegrain gpu multigpu gemm profile
# Every measurement is one "BENCH ..." line (Julia) or "[****] TIME(s) ..." line (DPLASMA)
# in results/<section>.log; parse_results.py turns them into a CSV.
set -u
B=$(cd $(dirname $0) && pwd)
W=${W:-$HOME/parsec-jl-build}
OUT=${OUT:-$W/results}; mkdir -p $OUT
export PATH=$HOME/software/julia-1.12/julia-1.12.7/bin:$PATH
JULIA=julia
export JULIA_DEPOT_PATH=$W/depot-$(hostname -s):$HOME/.julia     # per-machine compile cache
MKLROOT=/apps/spacks/2025-04-15/opt/spack/linux-rocky9-x86_64/gcc-12.4.0/intel-oneapi-mkl-2024.2.2-gmswvhnqpsibivkjbt5nuay46ydpn6n4/mkl/2024.2
export BENCH_MKL_RT=$MKLROOT/lib/libmkl_rt.so
export MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export BENCH_SCHED=lfq
# The campaign's GPU kernels kept alpha and beta in device memory shared by every stream of a GPU;
# CUDA.jl then synchronizes, from the host, the stream that last used them (results/nsys traces).
# The follow-up uses CUDA.jl's default host scalars instead.
export BENCH_DEVICE_SCALARS=${BENCH_DEVICE_SCALARS:-0}
export BENCH_GPU_MEM=${BENCH_GPU_MEM:-80}
export PARSEC_MCA_device_cuda_memory_use=$BENCH_GPU_MEM
DPL=$W/dplasma/build/tests
REPS=${REPS:-3}
TMO=${TMO:-1200}

pjl() {   # PaRSEC.jl: variant mode kernel n nb threads gpus reps [check]
    local v=$1; shift
    PARSEC_JLL_VARIANT=$v timeout $TMO $JULIA -t 16 --project=$W/testenv $B/parsecjl.jl "$@" 2>&1 | grep "^BENCH\|^PROFILE\|rror" \
        || echo "FAILED system=PaRSEC.jl args=$*"
}
dag() {   # Dagger.jl: mode kernel n nb threads gpus reps [check]
    local th=$5
    [ "$1" = gpu ] && th=32
    JULIA_EXCLUSIVE=1 timeout $TMO $JULIA -t $th --project=$W/daggerenv $B/dagger.jl "$@" 2>&1 | grep "^BENCH\|rror" \
        || echo "FAILED system=Dagger.jl args=$*"
}
dpl() {   # DPLASMA: binary args...  (no -g: CPU only; DPLASMA otherwise uses every GPU it finds)
    local bin=$1; shift
    local cudaoff=""
    case " $* " in *" -g "*) ;; *) set -- "$@" -g 0; cudaoff="PARSEC_MCA_device_cuda_enabled=0" ;; esac
    env LD_LIBRARY_PATH=$MKLROOT/lib $cudaoff timeout $TMO $DPL/$bin "$@" 2>&1 | sed 's/\x1b\[[0-9;]*m//g' | grep "TIME(s)\|CORRECT\|INCORRECT\|rror" | sed "s/^/DPLASMA bin=$bin args=[$*] /" \
        || echo "FAILED system=DPLASMA bin=$bin args=$*"
}

for section in "$@"; do
  log=$OUT/$section.log
  echo "# $(date -Is) $(hostname) section=$section" >> $log
  case $section in
  cpufix)     # PaRSEC.jl CPU runs lost to a driver bug during the campaign (logged as section cpu)
    pjl master-cuda cpu potrf 16384 512 8 0 $REPS 1 >> $OUT/cpu.log
    dag cpu potrf 16384 512 32 0 $REPS 1 >> $OUT/cpu.log ;;     # Dagger failed here in the campaign
  numa)       # why PaRSEC.jl trails DPLASMA at 64 and 128 threads: memory placement, extra Julia threads
    for t in 64 128; do
      for jt in 16 1; do
        for numa in 0 1; do
          BENCH_NUMA=$numa PARSEC_JLL_VARIANT=master-cuda timeout $TMO $JULIA -t $jt --project=$W/testenv $B/parsecjl_numa.jl cpu potrf 16384 512 $t 0 $REPS 1 2>&1 \
            | grep "^BENCH\|rror" >> $log
        done
      done
    done ;;
  mgprof)     # why PaRSEC.jl does not scale over GPUs: traces and host-side task times, 2 and 8 GPUs
    NSYS=$(command -v nsys); mkdir -p $OUT/nsys
    for g in 2 8; do
      BENCH_PROFILE=1 pjl gpufix-cuda gpu potrf 61440 2048 32 $g 2 0 >> $log
      BENCH_NSYS=1 PARSEC_JLL_VARIANT=gpufix-cuda timeout $TMO $NSYS profile -t cuda --capture-range=cudaProfilerApi --capture-range-end=stop -o $OUT/nsys/pjl_gpu$g -f true \
          $JULIA -t 16 --project=$W/testenv $B/parsecjl.jl gpu potrf 61440 2048 32 $g 2 0 2>&1 | grep "^BENCH" >> $log
    done
    env LD_LIBRARY_PATH=$MKLROOT/lib timeout $TMO $NSYS profile -t cuda -o $OUT/nsys/dpl_gpu8 -f true \
        $DPL/testing_dpotrf -N 61440 -t 2048 -c 32 -g 8 -o LFQ --nruns 1 2>&1 | grep "TIME(s)" | sed "s/^/DPLASMA bin=testing_dpotrf args=[profile] /" >> $log
    for f in $OUT/nsys/pjl_gpu2 $OUT/nsys/pjl_gpu8 $OUT/nsys/dpl_gpu8; do $NSYS export -t sqlite -o $f.sqlite -f true $f.nsys-rep > /dev/null 2>&1; done ;;
  prepin)     # PaRSEC.jl GPU runs with the matrix page-locked before timing, like DPLASMA's
    export BENCH_PREPIN=1
    for n in 20480 40960 61440; do pjl master-cuda gpu potrf $n 2048 32 1 $REPS 0 >> $log; done
    for g in 1 2 4 8; do pjl gpufix-cuda gpu potrf 61440 2048 32 $g $REPS 0 >> $log; done
    pjl gpufix-cuda gpu potrf 92160 2048 32 8 $REPS 0 >> $log
    for g in 1 2 4 8; do pjl gpufix-cuda gpu gemm 32768 2048 32 $g $REPS 0 >> $log; done
    unset BENCH_PREPIN ;;
  esac
  echo "# $(date -Is) done section=$section" >> $log
done
