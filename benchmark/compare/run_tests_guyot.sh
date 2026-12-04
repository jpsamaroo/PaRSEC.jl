#!/bin/bash
W=$HOME/parsec-jl-build
export PATH=$HOME/software/julia-1.12/julia-1.12.7/bin:$PATH
export JULIA_DEPOT_PATH=$W/depot-$(hostname -s)-fix:$W/depot-$(hostname -s):$HOME/.julia
cd $W/PaRSEC.jl-fix
echo "== GPU tests, all GPUs"
PARSEC_JLL_VARIANT=gpufix-cuda PARSEC_TEST_CUDA=true PARSEC_TEST_GPUS=all PARSEC_TEST_THREADS=8 timeout 1200 julia -t 4 --project=$W/testenv-fix test/cuda.jl 2>&1 | grep -v "different versions"
echo "exit $?"
echo "== full suite"
PARSEC_JLL_VARIANT=gpufix-cuda PARSEC_TEST_CUDA=true PARSEC_TEST_GPUS=all PARSEC_TEST_THREADS=8 timeout 2400 julia -t 4 --project=$W/testenv-fix test/runtests.jl 2>&1 | grep -v "different versions"
echo "exit $?"
