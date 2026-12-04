# Multi-rank tests. Each runs in its own processes under mpiexec.
using MPI

const RANKS_TIMEOUT = parse(Int, get(ENV, "PARSEC_TEST_MPI_TIMEOUT", "600"))   # seconds per launch

function run_ranks(script, n)
    cmd = `$(mpiexec()) -n $n $(Base.julia_cmd()) --project=$(Base.active_project()) $(joinpath(@__DIR__, script))`
    # Inside a Slurm job MPICH's mpiexec starts its proxy with srun, which waits forever for
    # resources the job already holds; start the ranks as local processes instead.
    haskey(ENV, "SLURM_JOB_ID") && (cmd = addenv(cmd, "HYDRA_LAUNCHER" => "fork", "HYDRA_BOOTSTRAP" => "fork"))
    p = run(pipeline(cmd; stdout = devnull, stderr = stderr); wait = false)
    if timedwait(() -> process_exited(p), RANKS_TIMEOUT) === :timed_out
        kill(p)
        @error "mpiexec -n $n $script did not finish within $RANKS_TIMEOUT s (PARSEC_TEST_MPI_TIMEOUT)"
        return false
    end
    return success(p)
end

# arrays local to each rank: every rank runs its own task graph
@testset "MPI, rank-local arrays, $n ranks" for n in (2, 4)
    @test run_ranks("mpi_rank.jl", n)
end

# TileCollection: tiles owned by different ranks, moved by PaRSEC
@testset "MPI, distributed tiles, $n ranks" for n in (1, 2, 3, 4)
    @test run_ranks("mpi_dist.jl", n)
end
