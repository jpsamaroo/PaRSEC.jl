#!/bin/bash
# Insertion speedups, before (testenv-base: the package at the previous commit) and after
# (testenv-fix), interleaved: empty-body insertion cost (insert_profile.jl), the Julia-side
# cost per task (insert_jlprof.jl), and Cholesky with small tiles first written by PaRSEC's
# workers (parsecjl_numa.jl, BENCH_NUMA=1, one Julia thread). Logs: speed_<what>_<base|new>.log
set -u
B=$(cd $(dirname $0) && pwd)
W=${W:-$HOME/parsec-jl-build}
OUT=${OUT:-$W/results}
export PATH=$HOME/software/julia-1.12/julia-1.12.7/bin:$PATH
export JULIA_DEPOT_PATH=$W/depot-${DEPOT:-$(hostname -s)}-fix:$W/depot-${DEPOT:-$(hostname -s)}:$HOME/.julia
T=${THREADS:-64}
MKLROOT=/apps/spacks/2025-04-15/opt/spack/linux-rocky9-x86_64/gcc-12.4.0/intel-oneapi-mkl-2024.2.2-gmswvhnqpsibivkjbt5nuay46ydpn6n4/mkl/2024.2
export BENCH_MKL_RT=$MKLROOT/lib/libmkl_rt.so MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 BENCH_SCHED=lfq
export PARSEC_JLL_VARIANT=${VARIANT:-gpufix-cuda}
for v in base new; do   # compile both first
    env=$W/testenv-$([ $v = base ] && echo base || echo fix)
    julia -t 1 --project=$env -e 'using PaRSEC, LinearAlgebra' > /dev/null 2>&1
    echo "# $(date -Is) $(hostname) variant=$v $(git -C $B rev-parse --short HEAD)+$(git -C $B status --short ../../src | wc -l)" | tee -a $OUT/speed_insert_$v.log $OUT/speed_fg_$v.log >> $OUT/speed_jlprof_$v.log
done
for r in $(seq ${FIRST:-1} $((${FIRST:-1} + ${ROUNDS:-2} - 1))); do
  order="base new"; [ $((r % 2)) = 0 ] && order="new base"     # alternate which version goes first
  for v in $order; do
    env=$W/testenv-$([ $v = base ] && echo base || echo fix)
    for nb in 128 256; do
      PROFILE=0 timeout 1800 julia -t 1 --project=$env $B/insert_profile.jl 16384 $nb $T 2>&1 | grep "^INSERT" >> $OUT/speed_insert_$v.log
    done
    JLPROF_PROFILE=0 timeout 1200 julia -t 1 --project=$env $B/insert_jlprof.jl 128 $T 2>&1 | grep "^JLPROF" >> $OUT/speed_jlprof_$v.log
    for nb in 128 256; do
      BENCH_NUMA=1 timeout 1200 julia -t 1 --project=$env $B/parsecjl_numa.jl cpu potrf 16384 $nb $T 0 3 1 2>&1 \
        | grep "^BENCH\|rror" | sed "s/$/ round=$r/" >> $OUT/speed_fg_$v.log
    done
  done
done
if [ "${PROFILE:-0}" = 1 ]; then    # where the inserting thread's time goes, Julia frames
  for v in base new; do
    env=$W/testenv-$([ $v = base ] && echo base || echo fix)
    timeout 1200 julia -t 1 --project=$env $B/insert_jlprof.jl 128 $T > $OUT/speed_prof_$v.log 2>&1
  done
fi
for v in base new; do echo "# $(date -Is) done" | tee -a $OUT/speed_insert_$v.log $OUT/speed_fg_$v.log >> $OUT/speed_jlprof_$v.log; done
