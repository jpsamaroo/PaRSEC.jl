#!/bin/bash
# Per-task cost with small tiles (insert_profile.jl), CPU only, on the benchmark node.
set -u
B=$(cd $(dirname $0) && pwd)
W=${W:-$HOME/parsec-jl-build}
OUT=${OUT:-$W/results}
export PATH=$HOME/software/julia-1.12/julia-1.12.7/bin:$PATH
export JULIA_DEPOT_PATH=$W/depot-$(hostname -s)-fix:$W/depot-$(hostname -s):$HOME/.julia
MKLROOT=/apps/spacks/2025-04-15/opt/spack/linux-rocky9-x86_64/gcc-12.4.0/intel-oneapi-mkl-2024.2.2-gmswvhnqpsibivkjbt5nuay46ydpn6n4/mkl/2024.2
export BENCH_MKL_RT=$MKLROOT/lib/libmkl_rt.so MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
log=$OUT/${INSERT_LOG:-insert}.log
echo "# $(date -Is) $(hostname) section=${INSERT_LOG:-insert} $(git -C $B rev-parse --short HEAD) $(git -C $B status --short ../../src | wc -l) modified" >> $log
PARSEC_JLL_VARIANT=gpufix-cuda timeout 1800 julia -t 1 --project=$W/testenv-fix $B/insert_profile.jl 16384 128 64 >> $log 2>&1
PARSEC_JLL_VARIANT=gpufix-cuda timeout 1800 julia -t 1 --project=$W/testenv-fix $B/insert_profile.jl 16384 256 64 2>&1 | grep "^INSERT" >> $log
echo "# $(date -Is) done" >> $log
