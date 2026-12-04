# Distributed tiles. Run under mpiexec with 1 or more ranks: every rank inserts the same
# tasks, PaRSEC runs each on the owner of the tile it writes and moves the others.
using PaRSEC, MPI, Test, Random
MPI.Init(threadlevel = :multiple)
const comm = MPI.COMM_WORLD
const rank = MPI.Comm_rank(comm)
const nr = MPI.Comm_size(comm)
ctx = PaRSEC.init(nthreads = 2, gpus = 0)

axpy!(y, x, a) = (y .+= a .* x; nothing)
step!(c, a, b, k) = (c .= 0.5 .* c .+ a .* k .- b; nothing)

# value of every local tile, checked against a reference every rank can compute
function check(c, ref)
    ok = true
    for i in 1:length(c)
        PaRSEC.islocal(c[i]) || continue
        ok &= PaRSEC.localdata(c[i]) == ref[i]
    end
    return ok
end

@testset "rank $rank of $nr" begin
    nt, nb = 12, 16
    c = PaRSEC.TileCollection{Float64}(ctx, (nb,), nt)
    @test length(c) == nt
    @test all(PaRSEC.owner(c[i]) == (i - 1) % nr for i in 1:nt)
    @test count(PaRSEC.islocal(c[i]) for i in 1:nt) == count(==(rank), [(i - 1) % nr for i in 1:nt])
    @test occursin("12 tiles", sprint(show, c))

    # tasks that write a tile run on its owner
    where_ran = fill(-1, nt)
    PaRSEC.taskpool(ctx) do tp
        for i in 1:nt
            PaRSEC.@spawn tp ((t, v, w, k) -> (fill!(t, v); w[k] = rank; nothing))(OUT(c[i]), Float64(i), where_ran, i)
        end
    end
    @test check(c, [fill(Float64(i), nb) for i in 1:nt])
    @test all(where_ran[i] == (PaRSEC.islocal(c[i]) ? rank : -1) for i in 1:nt)

    # a chain that crosses ranks at every step
    PaRSEC.taskpool(ctx) do tp
        for i in 2:nt
            PaRSEC.@spawn tp axpy!(INOUT(c[i]), IN(c[i - 1]), 1.0)
        end
    end
    @test check(c, [fill(i * (i + 1) / 2, nb) for i in 1:nt])

    # random programs: same result as running the tasks one after the other
    for seed in 1:8
        rng = MersenneTwister(seed)
        init = [rand(rng, nb) for _ in 1:nt]
        prog = [(rand(rng, 1:nt), rand(rng, 1:nt), rand(rng, 1:nt), rand(rng)) for _ in 1:120]
        prog = [p for p in prog if p[1] != p[2] && p[1] != p[3] && p[2] != p[3]]
        ref = deepcopy(init)
        for (x, a, b, k) in prog
            step!(ref[x], ref[a], ref[b], k)
        end
        for i in 1:nt
            PaRSEC.islocal(c[i]) && copyto!(PaRSEC.localdata(c[i]), init[i])
        end
        PaRSEC.taskpool(ctx) do tp
            for (x, a, b, k) in prog
                PaRSEC.@spawn tp step!(INOUT(c[x]), IN(c[a]), IN(c[b]), k)
            end
        end
        @test check(c, ref)
    end

    # wait in the middle, read results, continue in the same taskpool
    for i in 1:nt
        PaRSEC.islocal(c[i]) && fill!(PaRSEC.localdata(c[i]), 1.0)
    end
    tp = PaRSEC.Taskpool(ctx)
    for round in 1:3
        for i in 1:nt
            PaRSEC.@spawn tp axpy!(INOUT(c[i]), IN(c[i % nt + 1]), 0.0)
            PaRSEC.@spawn tp (t -> (t .*= 2; nothing))(INOUT(c[i]))
        end
        wait(tp)
        @test check(c, [fill(2.0^round, nb) for _ in 1:nt])
    end
    # a read-only task runs on the owner of the tile it reads
    sums = zeros(nt)
    for i in 1:nt
        PaRSEC.@spawn tp ((t, s, k) -> (s[k] = sum(t); nothing))(IN(c[i]), sums, i)
    end
    close(tp)
    @test all(sums[i] == (PaRSEC.islocal(c[i]) ? 8.0 * nb : 0.0) for i in 1:nt)
    @test MPI.Allreduce(sum(sums), +, comm) == 8.0 * nb * nt

    # misuse
    PaRSEC.taskpool(ctx) do tp
        x = zeros(nb)
        if nr > 1
            @test_throws ArgumentError PaRSEC.@spawn tp axpy!(INOUT(c[1]), IN(x), 1.0)
            other = findfirst(i -> !PaRSEC.islocal(c[i]), 1:nt)
            @test_throws ArgumentError PaRSEC.localdata(c[other])
        else
            PaRSEC.@spawn tp axpy!(INOUT(c[1]), IN(x), 1.0)     # fine with one rank
        end
        @test_throws ArgumentError PaRSEC.@spawn tp axpy!(INOUT(c[1]), IN(c[1]), 1.0)
        @test_throws BoundsError c[nt + 1]
    end
    @test_throws ArgumentError PaRSEC.TileCollection{Float64}(ctx, (4,), 3; owner = i -> nr)
    @test_throws ArgumentError PaRSEC.TileCollection{String}(ctx, (4,), 3)

    # a second collection with another element type, shape and owner map
    m = PaRSEC.TileCollection{Int32}(ctx, (3, 5), 6; owner = i -> (nr - 1) - (i - 1) % nr)
    PaRSEC.taskpool(ctx) do tp
        for i in 1:6
            PaRSEC.@spawn tp ((t, v) -> (@assert size(t) == (3, 5); fill!(t, v); nothing))(OUT(m[i]), Int32(i))
        end
        for i in 2:6
            PaRSEC.@spawn tp ((t, p) -> (t .+= p; nothing))(INOUT(m[i]), IN(m[i - 1]))
        end
    end
    @test check(m, [fill(Int32(i * (i + 1) ÷ 2), 3, 5) for i in 1:6])
    close(m)
    @test !isopen(m)
    @test_throws ArgumentError PaRSEC.taskpool(tp -> PaRSEC.@spawn(tp, fill!(OUT(m[1]), Int32(0))), ctx)
    close(c)
end
PaRSEC.finalize(ctx)
