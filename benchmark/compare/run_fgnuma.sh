#!/bin/bash
# Small tiles on 64 cores: tiles first written by PaRSEC's workers (BENCH_NUMA=1, one Julia
# thread) against tiles written by Julia threads.
set -u
B=$(cd $(dirname $0) && pwd)
W=${W:-$HOME/parsec-jl-build}
OUT=${OUT:-$W/results}
export PATH=$HOME/software/julia-1.12/julia-1.12.7/bin:$PATH
export JULIA_DEPOT_PATH=$W/depot-$(hostname -s)-fix:$W/depot-$(hostname -s):$HOME/.julia
MKLROOT=/apps/spacks/2025-04-15/opt/spack/linux-rocky9-x86_64/gcc-12.4.0/intel-oneapi-mkl-2024.2.2-gmswvhnqpsibivkjbt5nuay46ydpn6n4/mkl/2024.2
export BENCH_MKL_RT=$MKLROOT/lib/libmkl_rt.so MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 BENCH_SCHED=lfq
log=$OUT/final3fgnuma.log
echo "# $(date -Is) $(hostname) section=final3fgnuma $(git -C $B rev-parse --short HEAD)+$(git -C $B status --short ../../src | wc -l)" >> $log
for nb in 1024 256 128; do
  for numa in 1 0; do
    BENCH_NUMA=$numa PARSEC_JLL_VARIANT=gpufix-cuda timeout 1200 julia -t 1 --project=$W/testenv-fix $B/parsecjl_numa.jl cpu potrf 16384 $nb 64 0 3 1 2>&1 \
      | grep "^BENCH\|rror" >> $log
  done
done
echo "# $(date -Is) done" >> $log
