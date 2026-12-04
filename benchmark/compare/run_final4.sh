#!/bin/bash
# Final results of PR #1 (commit 240d655): tests, per-task cost, CPU, small tiles, NUMA,
# GPU benchmarks and traces, all with one version of the code. Same node and settings as
# run_campaign.sh.
# settings as run_campaign.sh.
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
        | grep "^BENCH\|^PROFILE\|^PIN\|rror" || echo "FAILED system=PaRSEC.jl args=$*"
}
trace() {
    local name=$1; shift
    PARSEC_MCA_device_cuda_memory_use=80 BENCH_NSYS=1 PARSEC_JLL_VARIANT=gpufix-cuda timeout $TMO $NSYS profile -t cuda \
        --capture-range=cudaProfilerApi --capture-range-end=stop -o $OUT/nsys/$name -f true \
        julia -t 16 --project=$W/testenv-fix $B/parsecjl.jl "$@" 2>&1 | grep "^BENCH"
    $NSYS export -t sqlite -o $OUT/nsys/$name.sqlite -f true $OUT/nsys/$name.nsys-rep > /dev/null 2>&1
}
section() { log=$OUT/$1.log; echo "# $(date -Is) $(hostname) section=$1 $(git -C $B rev-parse --short HEAD)+$(git -C $B status --short ../../src | wc -l)" >> $log; }
done_section() { echo "# $(date -Is) done" >> $log; }

section final4test
( cd $B/../.. && PARSEC_JLL_VARIANT=gpufix-cuda PARSEC_TEST_CUDA=true PARSEC_TEST_GPUS=all PARSEC_TEST_THREADS=8 \
    timeout 2400 julia -t 4 --project=$W/testenv-fix test/runtests.jl ) > $OUT/final4test.full.log 2>&1
echo "exit $? ; $(grep -c 'Test Summary' $OUT/final4test.full.log) test summaries" >> $log
done_section

INSERT_LOG=final4insert $B/run_insert.sh

section final4cpu                        # CPU strong scaling, tiles of 512 (as the campaign)
for t in 1 8 32 64 128; do pjl cpu potrf 16384 512 $t 0 $REPS 1 >> $log; done
done_section
section final4finegrain                  # smaller tiles, 64 threads
for nb in 1024 256 128; do pjl cpu potrf 16384 $nb 64 0 $REPS 1 >> $log; done
done_section
section final4numa                       # who first writes the tiles (Julia or PaRSEC's workers), 16 or 1 Julia threads
for t in 64 128; do
  for jt in 16 1; do
    for numa in 0 1; do
      BENCH_NUMA=$numa PARSEC_JLL_VARIANT=gpufix-cuda timeout $TMO julia -t $jt --project=$W/testenv-fix $B/parsecjl_numa.jl cpu potrf 16384 512 $t 0 $REPS 1 2>&1 \
        | grep "^BENCH\|rror" >> $log
    done
  done
done
done_section
section final4cpuprof                    # time in task bodies per kind of task (PaRSEC.profile), 64 threads
BENCH_PROFILE=1 pjl cpu potrf 16384 512 64 0 1 0 >> $log
done_section

section final4fgnuma                     # small tiles: tiles written by PaRSEC's workers or by one Julia thread
for nb in 1024 256 128; do
  for numa in 1 0; do
    BENCH_NUMA=$numa PARSEC_JLL_VARIANT=gpufix-cuda timeout $TMO julia -t 1 --project=$W/testenv-fix $B/parsecjl_numa.jl cpu potrf 16384 $nb 64 0 $REPS 1 2>&1 \
      | grep "^BENCH\|rror" >> $log
  done
done
done_section
section final4jlprof                     # insertion only (empty task bodies), timings and Julia profile
PARSEC_JLL_VARIANT=gpufix-cuda timeout $TMO julia -t 1 --project=$W/testenv-fix $B/insert_jlprof.jl 128 64 >> $log 2>&1
done_section

section final4chol                       # Cholesky on GPUs: placement, priorities, writeback
export BENCH_PRIO=1 BENCH_WRITEBACK=1
for g in 1 2 4 8; do
    BENCH_PREPIN=1 BENCH_PLACE=1 pjl gpu potrf 61440 2048 32 $g $REPS 1 >> $log
    BENCH_NO_PIN=1 BENCH_PLACE=1 pjl gpu potrf 61440 2048 32 $g $REPS 0 >> $log
done
BENCH_PREPIN=1 BENCH_PLACE=1 pjl gpu potrf 92160 2048 32 8 $REPS 1 >> $log
BENCH_NO_PIN=1 BENCH_PLACE=1 pjl gpu potrf 92160 2048 32 8 $REPS 0 >> $log
for n in 20480 40960; do
    BENCH_PREPIN=1 pjl gpu potrf $n 2048 32 1 $REPS 1 >> $log
    BENCH_NO_PIN=1 pjl gpu potrf $n 2048 32 1 $REPS 0 >> $log
done
unset BENCH_PRIO
done_section

section final4gemm                       # GEMM on GPUs, staggered order
export BENCH_GEMM_ORDER=stagger
for g in 1 2 4 8; do
    BENCH_PREPIN=1 BENCH_PLACE=1 pjl gpu gemm 32768 2048 32 $g $REPS 1 >> $log
    BENCH_NO_PIN=1 BENCH_PLACE=1 pjl gpu gemm 32768 2048 32 $g $REPS 0 >> $log
done
unset BENCH_GEMM_ORDER
done_section

section final4prof
export BENCH_PRIO=1
BENCH_PREPIN=1 trace final4_gpu1_prepin gpu potrf 40960 2048 32 1 2 0 | sed 's/variant=\([^ ]*\)/variant=\1+nsys/' >> $log
BENCH_NO_PIN=1 trace final4_gpu1_nopin gpu potrf 40960 2048 32 1 2 0 | sed 's/variant=\([^ ]*\)/variant=\1+nsys/' >> $log
BENCH_PREPIN=1 BENCH_PLACE=1 trace final4_gpu8_prepin gpu potrf 61440 2048 32 8 2 0 | sed 's/variant=\([^ ]*\)/variant=\1+nsys/' >> $log
BENCH_NO_PIN=1 BENCH_PLACE=1 trace final4_gpu8_nopin gpu potrf 61440 2048 32 8 2 0 | sed 's/variant=\([^ ]*\)/variant=\1+nsys/' >> $log
unset BENCH_PRIO
BENCH_PREPIN=1 BENCH_PLACE=1 BENCH_GEMM_ORDER=stagger trace final4_gemm8_prepin gpu gemm 32768 2048 32 8 2 0 | sed 's/variant=\([^ ]*\)/variant=\1+nsys/' >> $log
done_section
