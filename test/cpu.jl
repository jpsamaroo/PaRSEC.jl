# CPU tests. Expects a global `ctx::PaRSEC.Context`.

axpy!(y, x, a) = (y .+= a .* x; nothing)

@testset "context" begin
    @test isopen(ctx)
    @test PaRSEC.version() >= v"4.0.0"
    @test PaRSEC.nranks(ctx) >= 1
    @test 0 <= PaRSEC.myrank(ctx) < PaRSEC.nranks(ctx)
    @test PaRSEC.ngpus(ctx) == 0
    @test ctx.nthreads == NTHREADS
    @test occursin("threads", sprint(show, ctx))
    @test_throws ErrorException PaRSEC.init()          # only one context per process
end

@testset "chain of INOUT tasks" begin
    y = zeros(8); x = ones(8)
    PaRSEC.taskpool(ctx) do tp
        for i in 1:1000
            PaRSEC.@spawn tp axpy!(INOUT(y), IN(x), 1.0)
        end
    end
    @test all(==(1000.0), y)
end

@testset "untracked values" begin
    # a read-modify-write that is only correct if the tasks are serialized, with
    # values of several kinds mixed in between tracked arguments
    acc = zeros(1)
    function bump!(tag::String, c, k, f, opt)
        v = c[1]
        s = 0.0
        for j in 1:2000; s += sin(j); end        # widen the race window
        c[1] = v + f(k) + 0 * s + (opt === nothing ? 0 : 1) + (tag == "t" ? 0 : 100)
        nothing
    end
    PaRSEC.taskpool(ctx) do tp
        for i in 1:400
            PaRSEC.@spawn tp bump!("t", INOUT(acc), VAL(2), x -> x / 2, nothing)
        end
    end
    @test acc[1] == 400.0

    # big values and mutable containers are passed by reference
    log = Vector{Int}[]
    lk = ReentrantLock()
    PaRSEC.taskpool(ctx) do tp
        for i in 1:50
            PaRSEC.@spawn tp ((l, v) -> lock(() -> push!(l, v), lk))(log, collect(1:i))
        end
    end
    @test sort(length.(log)) == 1:50
end

@testset "OUT and Ref" begin
    x = rand(100); y = similar(x)
    total = Ref(0.0)
    PaRSEC.taskpool(ctx) do tp
        PaRSEC.@spawn tp copyto!(OUT(y), IN(x))
        PaRSEC.@spawn tp ((r, v) -> (r[] = sum(v); nothing))(OUT(total), IN(y))
        PaRSEC.@spawn tp ((r, s) -> (r[] *= s; nothing))(INOUT(total), 2.0)
    end
    @test y == x
    @test total[] ≈ 2 * sum(x)
end

# Random programs over a few arrays. Each step reads two arrays and writes a third with a
# non-commutative update, so any ordering mistake changes the result.
@testset "random DAGs match sequential execution" begin
    step!(c, a, b, k) = (c .= 0.5 .* c .+ a .* k .- b; nothing)
    for seed in 1:20
        rng = MersenneTwister(seed)
        nd = rand(rng, 3:8)
        init = [rand(rng, 16) for _ in 1:nd]
        prog = [(rand(rng, 1:nd), rand(rng, 1:nd), rand(rng, 1:nd), rand(rng)) for _ in 1:300]
        prog = [(c, a, b, k) for (c, a, b, k) in prog if c != a && c != b && a != b]

        ref = deepcopy(init)
        for (c, a, b, k) in prog
            step!(ref[c], ref[a], ref[b], k)
        end

        par = deepcopy(init)
        PaRSEC.taskpool(ctx) do tp
            for (c, a, b, k) in prog
                PaRSEC.@spawn tp step!(INOUT(par[c]), IN(par[a]), IN(par[b]), k)
            end
        end
        @test all(par[i] == ref[i] for i in 1:nd)
    end
end

@testset "readers run concurrently" begin
    NTHREADS > 1 || return
    x = ones(4)
    running = Threads.Atomic{Int}(0)
    peak = Threads.Atomic{Int}(0)
    function reader(v)
        n = Threads.atomic_add!(running, 1) + 1
        Threads.atomic_max!(peak, n)
        t0 = time_ns()
        while time_ns() - t0 < 20_000_000 end     # 20 ms of work
        Threads.atomic_sub!(running, 1)
        nothing
    end
    PaRSEC.taskpool(ctx) do tp
        for i in 1:4 * NTHREADS
            PaRSEC.@spawn tp reader(IN(x))
        end
    end
    @test peak[] > 1
end

@testset "garbage collection under load" begin
    # bodies allocate, the main thread forces collections while workers run Julia code
    n = 64
    blocks = [rand(n, n) for _ in 1:8]
    expected = [b * b' for b in blocks]
    out = [zeros(n, n) for _ in 1:8]
    function alloc_heavy!(o, b)
        tmp = [b[:, j] for j in 1:size(b, 2)]      # many small allocations
        m = reduce(hcat, tmp)
        o .= m * m'
        nothing
    end
    PaRSEC.taskpool(ctx) do tp
        for rep in 1:30, i in 1:8
            PaRSEC.@spawn tp alloc_heavy!(OUT(out[i]), IN(blocks[i]))
            rep % 5 == 0 && i == 1 && GC.gc()
        end
        GC.gc(true)
    end
    @test all(out[i] ≈ expected[i] for i in 1:8)

    # a collection requested from inside a task body
    z = zeros(4)
    PaRSEC.taskpool(ctx) do tp
        for i in 1:20
            PaRSEC.@spawn tp (v -> (GC.gc(); v .+= 1; nothing))(INOUT(z))
        end
    end
    @test all(==(20.0), z)
end

@testset "printing from task bodies" begin
    io = IOBuffer()
    lk = ReentrantLock()
    x = zeros(1)
    PaRSEC.taskpool(ctx) do tp
        for i in 1:50
            PaRSEC.@spawn tp ((v, k) -> (lock(() -> println(io, "task ", k), lk); v[1] += 1; nothing))(INOUT(x), i)
        end
    end
    @test x[1] == 50
    @test count(==('\n'), String(take!(io))) == 50
    # stdout itself (goes through libuv from foreign threads)
    PaRSEC.taskpool(ctx) do tp
        for i in 1:3
            PaRSEC.@spawn tp (k -> (println(devnull, "hello ", k); nothing))(i)
        end
    end
    @test true
end

@testset "blocking Julia calls in task bodies" begin
    # sleep, timers and external processes need Julia's event loop, which only runs if
    # the thread that waits for the taskpool keeps returning to Julia
    x = zeros(Int, 1)
    PaRSEC.taskpool(ctx) do tp
        PaRSEC.@spawn tp (v -> (sleep(0.01); v[1] += 1; nothing))(INOUT(x))
        PaRSEC.@spawn tp (v -> (v[1] += length(read(`echo hello`, String)); nothing))(INOUT(x))
        PaRSEC.@spawn tp (v -> (t = Timer(0.01); wait(t); v[1] += 1; nothing))(INOUT(x))
        PaRSEC.@spawn tp (v -> (fetch(Threads.@spawn 40 + 2) == 42 && (v[1] += 1); nothing))(INOUT(x))
    end
    @test x[1] == 1 + 6 + 1 + 1
end

@testset "many tasks" begin
    # more tasks than PaRSEC's insertion window, so the inserting thread is throttled
    # and executes tasks itself
    k = 16
    counters = [zeros(Int, 1) for _ in 1:k]
    inc!(c) = (c[1] += 1; nothing)
    n = 200_000
    PaRSEC.taskpool(ctx) do tp
        for i in 1:n
            PaRSEC.@spawn tp inc!(INOUT(counters[i % k + 1]))
        end
    end
    @test sum(c[1] for c in counters) == n
end

@testset "wait and reuse" begin
    x = zeros(4)
    tp = PaRSEC.Taskpool(ctx)
    @test isopen(tp)
    for round in 1:5
        for i in 1:10
            PaRSEC.@spawn tp axpy!(INOUT(x), IN(ones(4)), 1.0)
        end
        wait(tp)
        @test all(==(10.0 * round), x)      # results visible after every wait
    end
    close(tp)
    @test !isopen(tp)
    @test close(tp) === nothing
    @test_throws ArgumentError PaRSEC.@spawn tp axpy!(INOUT(x), IN(x), 1.0)
    @test occursin("closed", sprint(show, tp))
end

@testset "several taskpools at once" begin
    a = zeros(4); b = zeros(4); o = ones(4)
    tp1 = PaRSEC.Taskpool(ctx)
    tp2 = PaRSEC.Taskpool(ctx)
    for i in 1:100
        PaRSEC.@spawn tp1 axpy!(INOUT(a), IN(o), 1.0)
        PaRSEC.@spawn tp2 axpy!(INOUT(b), IN(o), 2.0)
    end
    close(tp1)                       # tp2 still open
    @test all(==(100.0), a)
    for i in 1:100
        PaRSEC.@spawn tp2 axpy!(INOUT(b), IN(o), 2.0)
    end
    close(tp2)
    @test all(==(400.0), b)
    # nested do-blocks
    PaRSEC.taskpool(ctx) do outer
        PaRSEC.@spawn outer axpy!(INOUT(a), IN(o), 1.0)
        PaRSEC.taskpool(ctx) do inner
            PaRSEC.@spawn inner axpy!(INOUT(b), IN(o), 1.0)
        end
        @test all(==(401.0), b)
    end
    @test all(==(101.0), a)
end

@testset "task failures" begin
    x = zeros(4)
    boom!(v, i) = (i == 7 && error("boom $i"); v .+= 1; nothing)
    err = try
        PaRSEC.taskpool(ctx) do tp
            for i in 1:50
                PaRSEC.@spawn tp boom!(INOUT(x), i)
            end
        end
        nothing
    catch e
        e
    end
    @test err isa PaRSEC.TaskFailedError
    @test err.task == "boom!"
    @test err.exception isa ErrorException
    @test occursin("boom 7", sprint(showerror, err))
    @test all(==(6.0), x)            # tasks after the failing one were skipped

    # the context stays usable
    PaRSEC.taskpool(ctx) do tp
        PaRSEC.@spawn tp fill!(OUT(x), 3.0)
    end
    @test all(==(3.0), x)

    # wait() reports the failure and the taskpool keeps working
    tp = PaRSEC.Taskpool(ctx)
    PaRSEC.@spawn tp boom!(INOUT(x), 7)
    @test_throws PaRSEC.TaskFailedError wait(tp)
    PaRSEC.@spawn tp boom!(INOUT(x), 1)
    wait(tp)
    @test all(==(4.0), x)
    close(tp)

    # an exception while inserting: inserted tasks still complete, the error propagates
    @test_throws DomainError PaRSEC.taskpool(ctx) do tp
        PaRSEC.@spawn tp fill!(OUT(x), 9.0)
        throw(DomainError(1))
    end
    @test all(==(9.0), x)

    # tasks cannot insert tasks
    tp = PaRSEC.Taskpool(ctx)
    nested(v, pool) = (PaRSEC.@spawn pool fill!(OUT(v), 0.0); nothing)
    for i in 1:2 * NTHREADS
        PaRSEC.@spawn tp nested(IN(ones(2)), tp)
    end
    if NTHREADS > 1
        @test_throws PaRSEC.TaskFailedError close(tp)
    else
        try close(tp) catch end
    end
end

@testset "argument checks" begin
    PaRSEC.taskpool(ctx) do tp
        x = zeros(4)
        @test_throws ArgumentError PaRSEC.@spawn tp identity(IN(Float64[]))
        @test_throws ArgumentError PaRSEC.@spawn tp identity(IN(["a", "b"]))
        @test_throws ArgumentError PaRSEC.@spawn tp identity(IN(view(x, 1:2)))
        @test_throws ArgumentError PaRSEC.@spawn tp identity(IN(3.0))
        @test_throws ArgumentError PaRSEC.@spawn tp axpy!(INOUT(x), IN(x), 1.0)
        @test_throws ArgumentError PaRSEC.@spawn tp device = :fpga identity(IN(x))
        @test_throws ErrorException PaRSEC.@spawn tp device = :cuda identity(IN(x))
        # reshaped arrays share memory and therefore dependencies
        m = reshape(x, 2, 2)
        PaRSEC.@spawn tp fill!(OUT(x), 1.0)
        PaRSEC.@spawn tp (v -> (v .*= 2; nothing))(INOUT(m))
        # same start address, different extent: rejected
        @test_throws ArgumentError PaRSEC.@spawn tp identity(IN(unsafe_wrap(Array, pointer(x), 2)))
        wait(tp)
        @test all(==(2.0), x)
    end
    @test_throws LoadError @eval PaRSEC.@spawn tp 1 + 2 3
    @test_throws LoadError @eval PaRSEC.@spawn tp foo = 1 f(x)
    @test_throws LoadError @eval PaRSEC.@spawn tp f(x; k = 1)
end

@testset "many tracked arguments" begin
    n = PaRSEC.MAX_FLOWS
    xs = [fill(Float64(i), 2) for i in 1:n]
    sumall!(o, rest...) = (o .= 0; for r in rest; o .+= r; end; nothing)
    PaRSEC.taskpool(ctx) do tp
        PaRSEC.spawn(tp, sumall!, OUT(xs[1]), (IN(x) for x in xs[2:end])...)
        @test_throws ArgumentError PaRSEC.spawn(tp, sumall!, OUT(xs[1]), (IN(x) for x in xs[2:end])..., IN(zeros(2)))
    end
    @test all(==(sum(2:n)), xs[1])
end

@testset "many task signatures" begin
    # more distinct task names than PaRSEC DTD has room for: later ones share classes
    x = zeros(1)
    PaRSEC.taskpool(ctx) do tp
        for i in 1:60
            PaRSEC.@spawn tp "kernel_$i" (v -> (v[1] += 1; nothing))(INOUT(x))
        end
    end
    @test x[1] == 60
    # more distinct access signatures than can be supported: a clear error, no corruption
    xs = [zeros(1) for _ in 1:5]
    modes = (IN, OUT, INOUT)
    err = nothing
    try
        PaRSEC.taskpool(ctx) do tp
            for i in 1:60
                PaRSEC.@spawn tp "k$i" identity(1)
            end
            for sig in Iterators.product(modes, modes, modes, modes)
                PaRSEC.spawn(tp, (a...) -> nothing, (m(v) for (m, v) in zip(sig, xs))...)
            end
        end
    catch e
        err = e
    end
    @test err isa ErrorException && occursin("task classes", err.msg)
    # and the runtime is still healthy
    PaRSEC.taskpool(ctx) do tp
        PaRSEC.@spawn tp fill!(OUT(x), 5.0)
    end
    @test x[1] == 5.0
end

@testset "profiling" begin
    x = zeros(1); y = zeros(1)
    spin!(v, ms) = (t0 = time_ns(); while time_ns() - t0 < ms * 1_000_000 end; v[1] += 1; nothing)
    PaRSEC.reset_profile!()
    PaRSEC.profile!(true)
    PaRSEC.taskpool(ctx) do tp
        for i in 1:10
            PaRSEC.@spawn tp "slow" spin!(INOUT(x), 5)
            PaRSEC.@spawn tp "fast" spin!(INOUT(y), 1)
        end
    end
    PaRSEC.profile!(false)
    PaRSEC.taskpool(ctx) do tp
        PaRSEC.@spawn tp "not recorded" spin!(INOUT(x), 1)
    end
    prof = PaRSEC.profile_summary()
    @test [t.name for t in prof.tasks] == ["slow", "fast"]
    @test prof.tasks[1].count == 10 && prof.tasks[2].count == 10
    @test 0.05 <= prof.tasks[1].seconds < 0.5
    @test 0.01 <= prof.tasks[2].seconds < 0.2
    @test sum(t.count for t in prof.threads) == 20
    @test sum(t.seconds for t in prof.threads) ≈ sum(t.seconds for t in prof.tasks)
    PaRSEC.reset_profile!()
    @test isempty(PaRSEC.profile_summary().tasks)
end

@testset "priority and names" begin
    x = zeros(2)
    PaRSEC.taskpool(ctx) do tp
        PaRSEC.@spawn tp "first" priority = 10 fill!(OUT(x), 1.0)
        PaRSEC.@spawn tp name = "second" priority = -3 (v -> (v .+= 1; nothing))(INOUT(x))
        PaRSEC.spawn(tp, v -> (v .*= 3; nothing), INOUT(x); name = "third")
    end
    @test all(==(6.0), x)
    struct Scaler; s::Float64; end
    (sc::Scaler)(v) = (v .*= sc.s; nothing)
    PaRSEC.taskpool(ctx) do tp
        PaRSEC.@spawn tp Scaler(0.5)(INOUT(x))       # callable objects work as task bodies
    end
    @test all(==(3.0), x)
end

if Threads.nthreads() > 1
    @testset "calls from another Julia thread are rejected" begin
        t = Threads.@spawn begin
            Threads.threadid() == ctx.owner && return :same
            try PaRSEC.Taskpool(ctx); :no_error catch e; e end
        end
        r = fetch(t)
        @test r === :same || r isa ErrorException
    end
end

@testset "invocation table" begin
    tp = PaRSEC.Taskpool(ctx)
    try
        mk(waits = PaRSEC.Counter[]) = PaRSEC.Invocation(tp, "t", nothing, waits, PaRSEC.Counter[])
        @test PaRSEC._claim_invocation(UInt64(0)) === nothing        # remote task: no body
        a = mk(); ida = PaRSEC._register_invocation(a)
        @test ida & PaRSEC._OVERFLOW == 0
        # ids up to the one that comes back to a's slot, which a still holds
        ids = [PaRSEC._register_invocation(mk()) for _ in 1:PaRSEC._RING]
        @test count(id -> id & PaRSEC._OVERFLOW != 0, ids) == 1
        @test last(ids) & PaRSEC._OVERFLOW != 0
        @test PaRSEC._claim_invocation(ida) === a
        @test PaRSEC._claim_invocation(ida) === nothing                # claimed once
        @test all(id -> PaRSEC._claim_invocation(id) isa PaRSEC.Invocation, ids)
        # a writer waits for its readers; the entry stays until it may run
        c = PaRSEC.Counter(1); w = mk([c]); idw = PaRSEC._register_invocation(w)
        @test PaRSEC._claim_invocation(idw) === :blocked
        Threads.atomic_sub!(c, 1)
        @test PaRSEC._claim_invocation(idw) === w
        idd = PaRSEC._register_invocation(mk()); PaRSEC._drop_invocation(idd)
        @test PaRSEC._claim_invocation(idd) === nothing
        @test isempty(PaRSEC._overflow)
    finally
        close(tp)
    end
end

@testset "tiles written by PaRSEC's workers" begin
    A = [rand(24, 16) for _ in 1:3, _ in 1:2]
    B = PaRSEC.copy_tiles(ctx, A)
    @test size(B) == size(A)
    @test B == A
    @test all(B[i] !== A[i] for i in eachindex(A))
    Z = PaRSEC.zeros_tiles(ctx, Float32, (8, 4), 5)
    @test Z isa Vector{Matrix{Float32}} && length(Z) == 5
    @test all(z -> size(z) == (8, 4) && all(iszero, z), Z)
    Z2 = PaRSEC.zeros_tiles(ctx, Int, (3,), 2, 2)
    @test size(Z2) == (2, 2) && all(z -> z == zeros(Int, 3), Z2)
    @test_throws ArgumentError PaRSEC.zeros_tiles(ctx, String, (2,), 1)
end

# Tiled Cholesky factorization (right-looking), the classic PaRSEC example.
@testset "tiled Cholesky" begin
    nt, nb = 6, 32
    n = nt * nb
    M = let B = rand(MersenneTwister(1), n, n); B * B' + n * I end
    tiles = [M[(i-1)*nb+1:i*nb, (j-1)*nb+1:j*nb] for i in 1:nt, j in 1:nt]

    potrf!(a) = (LAPACK.potrf!('L', a); nothing)
    trsm!(b, l) = (BLAS.trsm!('R', 'L', 'T', 'N', 1.0, l, b); nothing)
    syrk!(c, a) = (BLAS.syrk!('L', 'N', -1.0, a, 1.0, c); nothing)
    gemm!(c, a, b) = (BLAS.gemm!('N', 'T', -1.0, a, b, 1.0, c); nothing)

    BLAS.set_num_threads(1)
    PaRSEC.taskpool(ctx) do tp
        for k in 1:nt
            PaRSEC.@spawn tp potrf!(INOUT(tiles[k, k]))
            for i in k+1:nt
                PaRSEC.@spawn tp trsm!(INOUT(tiles[i, k]), IN(tiles[k, k]))
            end
            for i in k+1:nt
                PaRSEC.@spawn tp syrk!(INOUT(tiles[i, i]), IN(tiles[i, k]))
                for j in k+1:i-1
                    PaRSEC.@spawn tp gemm!(INOUT(tiles[i, j]), IN(tiles[i, k]), IN(tiles[j, k]))
                end
            end
        end
    end
    Lfac = zeros(n, n)
    for i in 1:nt, j in 1:i
        Lfac[(i-1)*nb+1:i*nb, (j-1)*nb+1:j*nb] = i == j ? tril(tiles[i, j]) : tiles[i, j]
    end
    @test norm(Lfac * Lfac' - M) / norm(M) < 1e-12
end
