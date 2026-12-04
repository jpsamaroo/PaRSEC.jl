# Run under mpiexec with several ranks. Arrays are local to each rank, so every rank runs
# its own copy of the task graph; this checks that the runtime starts, runs and shuts
# down cleanly in a multi-process PaRSEC and that ranks do not disturb each other.
using PaRSEC, MPI, Test
MPI.Init(threadlevel = :multiple)
const comm = MPI.COMM_WORLD
const rank = MPI.Comm_rank(comm)
ctx = PaRSEC.init(nthreads = 2, gpus = 0)
@testset "rank $rank" begin
    @test PaRSEC.nranks(ctx) == MPI.Comm_size(comm)
    @test PaRSEC.myrank(ctx) == rank
    x = zeros(8); o = ones(8)
    PaRSEC.taskpool(ctx) do tp
        for i in 1:200
            PaRSEC.@spawn tp ((y, a, s) -> (y .+= s .* a; nothing))(INOUT(x), IN(o), rank + 1)
        end
        PaRSEC.@spawn tp (k -> nothing)(rank)            # a task with no data
    end
    @test all(==(200.0 * (rank + 1)), x)
    # results can be combined with ordinary MPI calls between taskpools
    total = MPI.Allreduce(sum(x), +, comm)
    n = MPI.Comm_size(comm)
    @test total == 8 * 200.0 * n * (n + 1) / 2
    PaRSEC.taskpool(ctx) do tp
        PaRSEC.@spawn tp fill!(OUT(x), -1.0)
    end
    @test all(==(-1.0), x)
end
PaRSEC.finalize(ctx)
