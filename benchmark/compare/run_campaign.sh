#!/bin/bash
# Comparison campaign: PaRSEC.jl, Dagger.jl and DPLASMA (PTG and DTD) on one node.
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
  cpu)        # strong scaling on CPU cores, n = 16384, nb = 512
    for t in 1 8 32 64 128; do
      r=$REPS; [ $t = 1 ] && r=2
      chk=1
      pjl master-cuda cpu potrf 16384 512 $t 0 $r $chk >> $log
      dag cpu potrf 16384 512 $t 0 $r $chk >> $log
      dpl testing_dpotrf -N 16384 -t 512 -c $t -o LFQ --nruns $r >> $log
      dpl testing_dpotrf_dtd -N 16384 -t 512 -c $t --nruns $r >> $log
    done ;;
  finegrain)  # same matrix, smaller tiles, 64 threads: runtime overhead
    for nb in 1024 256 128; do
      pjl master-cuda cpu potrf 16384 $nb 64 0 $REPS 1 >> $log
      dag cpu potrf 16384 $nb 64 0 $REPS 1 >> $log
      dpl testing_dpotrf -N 16384 -t $nb -c 64 -o LFQ --nruns $REPS >> $log
      dpl testing_dpotrf_dtd -N 16384 -t $nb -c 64 --nruns $REPS >> $log
    done ;;
  gpu)        # one GPU, growing n, nb = 2048
    for n in 20480 40960 61440; do
      pjl master-cuda gpu potrf $n 2048 32 1 $REPS 1 >> $log
      dag gpu potrf $n 2048 32 1 $REPS 1 >> $log
      dpl testing_dpotrf -N $n -t 2048 -c 32 -g 1 -o LFQ --nruns $REPS >> $log
    done ;;
  multigpu)   # strong scaling over GPUs, n = 61440, and a larger n on 8 GPUs
    for g in 1 2 4 8; do
      pjl gpufix-cuda gpu potrf 61440 2048 32 $g $REPS 1 >> $log
      dag gpu potrf 61440 2048 32 $g $REPS 1 >> $log
      dpl testing_dpotrf -N 61440 -t 2048 -c 32 -g $g -o LFQ --nruns $REPS >> $log
    done
    pjl master-cuda gpu potrf 61440 2048 32 2 1 1 >> $log           # unpatched PaRSEC, for the record
    pjl gpufix-cuda gpu potrf 92160 2048 32 8 $REPS 1 >> $log
    dag gpu potrf 92160 2048 32 8 $REPS 1 >> $log
    dpl testing_dpotrf -N 92160 -t 2048 -c 32 -g 8 -o LFQ --nruns $REPS >> $log ;;
  gemm)       # C += A*B, n = 32768, nb = 2048, 1..8 GPUs
    for g in 1 2 4 8; do
      pjl gpufix-cuda gpu gemm 32768 2048 32 $g $REPS 1 >> $log
      dag gpu gemm 32768 2048 32 $g $REPS 1 >> $log
      dpl testing_dgemm -N 32768 -M 32768 -K 32768 -t 2048 -c 32 -g $g -o LFQ --nruns $REPS >> $log
    done ;;
  profile)    # task profile (CPU) and GPU traces (nsys), 1 GPU, n = 40960
    BENCH_PROFILE=1 pjl master-cuda cpu potrf 16384 512 64 0 1 0 >> $log
    BENCH_PROFILE=1 pjl master-cuda gpu potrf 40960 2048 32 1 2 0 >> $log
    NSYS=$(command -v nsys)
    mkdir -p $OUT/nsys
    BENCH_NSYS=1 PARSEC_JLL_VARIANT=master-cuda timeout $TMO $NSYS profile -t cuda --capture-range=cudaProfilerApi --capture-range-end=stop -o $OUT/nsys/pjl_gpu1 -f true \
        $JULIA -t 16 --project=$W/testenv $B/parsecjl.jl gpu potrf 40960 2048 32 1 2 0 2>&1 | grep "^BENCH" >> $log
    BENCH_NSYS=1 BENCH_DEVICE_SCALARS=0 PARSEC_JLL_VARIANT=master-cuda timeout $TMO $NSYS profile -t cuda --capture-range=cudaProfilerApi --capture-range-end=stop -o $OUT/nsys/pjl_gpu1_hostscalars -f true \
        $JULIA -t 16 --project=$W/testenv $B/parsecjl.jl gpu potrf 40960 2048 32 1 2 0 2>&1 | grep "^BENCH" | sed 's/$/ variant=host_scalars/' >> $log
    BENCH_NSYS=1 JULIA_EXCLUSIVE=1 timeout $TMO $NSYS profile -t cuda --capture-range=cudaProfilerApi --capture-range-end=stop -o $OUT/nsys/dag_gpu1 -f true \
        $JULIA -t 32 --project=$W/daggerenv $B/dagger.jl gpu potrf 40960 2048 32 1 2 0 2>&1 | grep "^BENCH" >> $log
    env LD_LIBRARY_PATH=$MKLROOT/lib timeout $TMO $NSYS profile -t cuda -o $OUT/nsys/dpl_gpu1 -f true \
        $DPL/testing_dpotrf -N 40960 -t 2048 -c 32 -g 1 -o LFQ --nruns 1 2>&1 | sed 's/\x1b\[[0-9;]*m//g' | grep "TIME(s)" | sed "s/^/DPLASMA bin=testing_dpotrf args=[profile] /" >> $log
    PARSEC_MCA_device_show_statistics=1 dpl testing_dpotrf -N 40960 -t 2048 -c 32 -g 1 -o LFQ --nruns 1 >> $log
    for f in $OUT/nsys/*.nsys-rep; do $NSYS export -t sqlite -o ${f%.nsys-rep}.sqlite -f true $f > /dev/null 2>&1; done
    # ablation: what pinning and device-resident scalars each contribute (1 GPU, n = 40960)
    BENCH_NO_PIN=1 pjl master-cuda gpu potrf 40960 2048 32 1 $REPS 0 >> $log
    BENCH_DEVICE_SCALARS=0 pjl master-cuda gpu potrf 40960 2048 32 1 $REPS 0 >> $log
    BENCH_NO_PIN=1 BENCH_DEVICE_SCALARS=0 pjl master-cuda gpu potrf 40960 2048 32 1 $REPS 0 >> $log ;;
  check)      # DPLASMA's own correctness check on the configurations above (not timed)
    dpl testing_dpotrf -N 16384 -t 512 -c 64 -o LFQ -x >> $log
    dpl testing_dpotrf_dtd -N 16384 -t 512 -c 64 -x >> $log
    dpl testing_dpotrf -N 40960 -t 2048 -c 32 -g 1 -o LFQ -x >> $log
    dpl testing_dpotrf -N 61440 -t 2048 -c 32 -g 8 -o LFQ -x >> $log
    dpl testing_dgemm -N 8192 -M 8192 -K 8192 -t 2048 -c 32 -g 8 -o LFQ -x >> $log ;;
  precompile)
    PARSEC_JLL_VARIANT=master-cuda $JULIA -t 4 --project=$W/testenv $B/parsecjl.jl gpu potrf 2048 512 4 1 1 >> $log 2>&1
    PARSEC_JLL_VARIANT=master-cuda $JULIA -t 4 --project=$W/testenv $B/parsecjl.jl cpu potrf 2048 512 4 0 1 >> $log 2>&1
    $JULIA -t 4 --project=$W/daggerenv $B/dagger.jl gpu potrf 2048 512 4 1 1 >> $log 2>&1
    $JULIA -t 4 --project=$W/daggerenv $B/dagger.jl cpu potrf 2048 512 4 0 1 >> $log 2>&1 ;;
  esac
  echo "# $(date -Is) done section=$section" >> $log
done
