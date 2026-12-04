#!/bin/bash
# Small tasks: how far ahead PaRSEC.jl lets DTD see (dtd_threshold_size, which the Julia-side
# throttle keys off, and dtd_window_size above it).
set -u
B=$(cd $(dirname $0) && pwd)
W=${W:-$HOME/parsec-jl-build}
OUT=${OUT:-$W/results}
export PATH=$HOME/software/julia-1.12/julia-1.12.7/bin:$PATH
export JULIA_DEPOT_PATH=$W/depot-$(hostname -s)-fix:$W/depot-$(hostname -s):$HOME/.julia
MKLROOT=/apps/spacks/2025-04-15/opt/spack/linux-rocky9-x86_64/gcc-12.4.0/intel-oneapi-mkl-2024.2.2-gmswvhnqpsibivkjbt5nuay46ydpn6n4/mkl/2024.2
export BENCH_MKL_RT=$MKLROOT/lib/libmkl_rt.so MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
log=$OUT/window.log
echo "# $(date -Is) $(hostname) $(git -C $B rev-parse --short HEAD)+$(git -C $B status --short ../../src | wc -l)" >> $log
for th in 4000 8000 16000 32000 64000; do
  for nb in 128 256; do
    PROFILE=0 PARSEC_MCA_dtd_threshold_size=$th PARSEC_MCA_dtd_window_size=$((2 * th)) PARSEC_JLL_VARIANT=gpufix-cuda timeout 1200 \
      julia -t 1 --project=$W/testenv-fix $B/insert_profile.jl 16384 $nb 64 2>&1 | grep "^INSERT" | sed "s/^/threshold=$th /" >> $log
  done
done
echo "# $(date -Is) done" >> $log
