#!/bin/bash
# Distributed Cholesky on CPU nodes, one MPI rank per node: PaRSEC.jl (TileCollection),
# DPLASMA PTG and DTD with the same MPI (MPICH_jll). Run inside an allocation of the nodes,
# not under srun: mpiexec starts the ranks itself (through Slurm).
#   run_dist.sh <section>...   sections: pingpong check scaling
# Logs go to $OUT/<PREFIX>_<section>.log (PREFIX=dist by default).
set -u
B=$(cd $(dirname $0) && pwd)
W=${W:-$HOME/parsec-jl-build}
OUT=${OUT:-$W/results}
export PATH=$HOME/software/julia-1.12/julia-1.12.7/bin:$PATH
export JULIA_DEPOT_PATH=$W/depot-${DEPOT:-histamine}-fix:$HOME/.julia
MKLROOT=/apps/spacks/2025-04-15/opt/spack/linux-rocky9-x86_64/gcc-12.4.0/intel-oneapi-mkl-2024.2.2-gmswvhnqpsibivkjbt5nuay46ydpn6n4/mkl/2024.2
export BENCH_MKL_RT=$MKLROOT/lib/libmkl_rt.so MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 BENCH_SCHED=lfq
export PARSEC_JLL_VARIANT=master-cpu
MPIEXEC=$HOME/.julia/artifacts/5d01062e0bb24ddc69e3bc74d421671c3328df53/bin/mpiexec
# Hydra starts its proxies with srun. Without --mpi=none Slurm sets up PMIx for them as well,
# and MPICH aborts when it finds both PMIx and Hydra's PMI variables.
export SLURM_MPI_TYPE=none MPIR_CVAR_PMI_VERSION=1
DPL=$W/dplasma/build-cpu/tests
N=${N:-30720}; NB=${NB:-512}; T=${T:-32}; REPS=${REPS:-3}; TMO=${TMO:-1500}
NODES=${SLURM_JOB_NUM_NODES:-1}
mpi() { local r=$1; shift; timeout $TMO $MPIEXEC -launcher slurm -n $r -ppn 1 "$@"; }
pjl() { local r=$1; shift; mpi $r julia -t 1 --project=$W/testenv-fix $B/dist_cholesky.jl "$@" 2>&1 | grep "^BENCH\|rror" \
            || echo "FAILED system=PaRSEC.jl ranks=$r args=$*"; }
dpl() { local r=$1 bin=$2; shift 2
        mpi $r env LD_LIBRARY_PATH=$MKLROOT/lib PARSEC_MCA_device_cuda_enabled=0 $DPL/$bin "$@" 2>&1 | sed 's/\x1b\[[0-9;]*m//g' \
            | grep "TIME(s)\|CORRECT\|INCORRECT\|rror" | sed "s/^/DPLASMA bin=$bin ranks=$r args=[$*] /" || echo "FAILED system=DPLASMA bin=$bin ranks=$r"; }
julia -t 1 --project=$W/testenv-fix -e 'using PaRSEC, MPI' > /dev/null 2>&1     # compile on the shared depot once
for section in "$@"; do
  log=$OUT/${PREFIX:-dist}_$section.log
  echo "# $(date -Is) $(hostname) nodes=$SLURM_JOB_NODELIST section=$section $(git -C $B rev-parse --short HEAD)+$(git -C $B status --short ../../src | wc -l)" >> $log
  case $section in
  pingpong)
    { lscpu | grep -E "^(Model name|Socket|Core|Thread|NUMA node\(s\))" | sed "s/^/LSCPU /"
      ibstat 2>/dev/null | grep -E "CA type|Rate" | sed "s/^/IB /"; free -g | grep Mem | sed "s/^/MEM /"; } >> $log
    mpi $NODES julia -t 1 --project=$W/testenv-fix $B/mpi_pingpong.jl >> $log 2>&1 ;;
  check)
    for r in 1 $NODES; do pjl $r 6144 256 $T $r 1 1 >> $log; done
    dpl $NODES testing_dpotrf -N 6144 -t 256 -c $T -P $NODES -o LFQ -x >> $log
    dpl $NODES testing_dpotrf_dtd -N 6144 -t 256 -c $T -P $NODES -x >> $log ;;
  scaling)
    for r in $(seq 1 $NODES); do
      pjl $r $N $NB $T $r $REPS 0 >> $log
      dpl $r testing_dpotrf -N $N -t $NB -c $T -P $r -o LFQ --nruns $REPS >> $log
      dpl $r testing_dpotrf_dtd -N $N -t $NB -c $T -P $r --nruns $REPS >> $log
    done ;;
  esac
  echo "# $(date -Is) done section=$section" >> $log
done
