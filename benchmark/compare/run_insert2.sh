#!/bin/bash
# Profile of the inserting thread during the run with MKL kernels, C frames included.
set -u
B=$(cd $(dirname $0) && pwd)
W=${W:-$HOME/parsec-jl-build}
OUT=${OUT:-$W/results}
export PATH=$HOME/software/julia-1.12/julia-1.12.7/bin:$PATH
export JULIA_DEPOT_PATH=$W/depot-$(hostname -s)-fix:$W/depot-$(hostname -s):$HOME/.julia
MKLROOT=/apps/spacks/2025-04-15/opt/spack/linux-rocky9-x86_64/gcc-12.4.0/intel-oneapi-mkl-2024.2.2-gmswvhnqpsibivkjbt5nuay46ydpn6n4/mkl/2024.2
export BENCH_MKL_RT=$MKLROOT/lib/libmkl_rt.so MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
log=$OUT/insert2.log
echo "# $(date -Is) $(hostname)" >> $log
for kind in mkl empty; do
  PROFILE_KIND=$kind PROFILE_C=1 PARSEC_JLL_VARIANT=gpufix-cuda timeout 1200 julia -t 1 --project=$W/testenv-fix $B/insert_profile.jl 16384 128 64 2>&1 \
    | grep -v "^INSERT" | grep -v "^\s*$" | head -120 >> $log
done
echo "# $(date -Is) done" >> $log
