# GPU tests. Run directly (`julia --project test/cuda.jl`) or through runtests.jl.
# Exits successfully without testing when no usable GPU is present.
using PaRSEC
using CUDA
using Test
using LinearAlgebra
using Random

# PARSEC_TEST_CUDA=true makes a missing GPU an error instead of a skip
const REQUIRED = get(ENV, "PARSEC_TEST_CUDA", "auto") == "true"
function skip(reason)
    REQUIRED && error("GPU tests were required (PARSEC_TEST_CUDA=true) but cannot run: $reason")
    println("GPU TESTS SKIPPED: $reason")
    exit(0)
end

CUDA.functional() || skip("CUDA.jl is not functional on this machine")

const NTHREADS = parse(Int, get(ENV, "PARSEC_TEST_THREADS", "4"))
# keep PaRSEC's device memory pool small: test machines are shared
const ctx = PaRSEC.init(nthreads = NTHREADS, gpus = get(ENV, "PARSEC_TEST_GPUS", "1") == "all" ? :all : parse(Int, get(ENV, "PARSEC_TEST_GPUS", "1")),
                        mca = ("device_cuda_memory_use" => parse(Int, get(ENV, "PARSEC_TEST_GPU_MEMORY_PERCENT", "10")),))

PaRSEC.ngpus(ctx) == 0 && skip("PaRSEC has no CUDA device (library built without CUDA, or GPUs disabled)")
@info "GPU tests" ctx gpus = PaRSEC.ngpus(ctx)

scale!(v, a) = (v .*= a; nothing)
axpy!(y, x, a) = (y .+= a .* x; nothing)

@testset "PaRSEC GPU" begin

@testset "body receives device arrays" begin
    x = collect(1.0:8.0)
    seen = Ref{Any}(nothing)
    record!(v, r) = (r[] = (typeof(v), size(v)); v .*= 2; nothing)
    PaRSEC.taskpool(ctx) do tp
        PaRSEC.@spawn tp device = :cuda record!(INOUT(x), seen)
    end
    @test seen[][1] <: CuArray{Float64, 1}
    @test seen[][2] == (8,)
    @test x == 2 .* (1.0:8.0)
end

@testset "chain on one GPU array" begin
    x = ones(Float32, 1000)
    PaRSEC.taskpool(ctx) do tp
        for i in 1:200
            PaRSEC.@spawn tp device = :cuda axpy!(INOUT(x), IN(x .* 0 .+ 1), 1.0f0)
        end
    end
    @test all(==(201.0f0), x)
end

@testset "element types and shapes" begin
    for T in (Float32, Float64, ComplexF64, Int32)
        a = T.(reshape(1:24, 2, 3, 4))
        b = zeros(T, 2, 3, 4)
        PaRSEC.taskpool(ctx) do tp
            PaRSEC.@spawn tp device = :cuda copyto!(OUT(b), IN(a))
            PaRSEC.@spawn tp device = :cuda scale!(INOUT(b), T(3))
        end
        @test b == 3 .* a
        @test a == T.(reshape(1:24, 2, 3, 4))        # inputs untouched
    end
end

@testset "CPU and GPU tasks on the same data" begin
    # non-commutative updates alternating between devices
    x = ones(16)
    ref = ones(16)
    step_cpu!(v, k) = (v .= v .* 0.5 .+ k; nothing)
    step_gpu!(v, k) = (v .= v .* 2.0 .- k; nothing)
    PaRSEC.taskpool(ctx) do tp
        for i in 1:60
            if i % 3 == 0
                PaRSEC.@spawn tp step_cpu!(INOUT(x), i)
                ref .= ref .* 0.5 .+ i
            else
                PaRSEC.@spawn tp device = :cuda step_gpu!(INOUT(x), i)
                ref .= ref .* 2.0 .- i
            end
        end
    end
    @test x == ref

    # a CPU reader between GPU writers sees the GPU result
    y = zeros(4); snapshot = zeros(4)
    PaRSEC.taskpool(ctx) do tp
        PaRSEC.@spawn tp device = :cuda fill!(OUT(y), 5.0)
        PaRSEC.@spawn tp copyto!(OUT(snapshot), IN(y))
        PaRSEC.@spawn tp device = :cuda scale!(INOUT(y), 2.0)
    end
    @test all(==(5.0), snapshot)
    @test all(==(10.0), y)
end

@testset "random DAGs across devices" begin
    step!(c, a, b, k) = (c .= 0.5 .* c .+ a .* k .- b; nothing)
    for seed in 1:10
        rng = MersenneTwister(seed)
        nd = rand(rng, 3:6)
        init = [rand(rng, 32) for _ in 1:nd]
        prog = [(rand(rng, 1:nd), rand(rng, 1:nd), rand(rng, 1:nd), rand(rng), rand(rng, Bool)) for _ in 1:150]
        prog = [p for p in prog if p[1] != p[2] && p[1] != p[3] && p[2] != p[3]]
        ref = deepcopy(init)
        for (c, a, b, k, _) in prog
            step!(ref[c], ref[a], ref[b], k)
        end
        par = deepcopy(init)
        PaRSEC.taskpool(ctx) do tp
            for (c, a, b, k, gpu) in prog
                PaRSEC.spawn(tp, step!, INOUT(par[c]), IN(par[a]), IN(par[b]), k;
                             device = gpu ? :cuda : :cpu)
            end
        end
        @test all(par[i] ≈ ref[i] for i in 1:nd)
    end
end

@testset "tiled matrix product with CUBLAS" begin
    nt, nb = 4, 128
    rng = MersenneTwister(7)
    A = [rand(rng, nb, nb) for _ in 1:nt, _ in 1:nt]
    B = [rand(rng, nb, nb) for _ in 1:nt, _ in 1:nt]
    C = [zeros(nb, nb) for _ in 1:nt, _ in 1:nt]
    gemm!(c, a, b) = (mul!(c, a, b, 1.0, 1.0); nothing)
    PaRSEC.taskpool(ctx) do tp
        for i in 1:nt, j in 1:nt, k in 1:nt
            PaRSEC.@spawn tp device = :cuda gemm!(INOUT(C[i, j]), IN(A[i, k]), IN(B[k, j]))
        end
    end
    full(M) = reduce(vcat, [reduce(hcat, M[i, :]) for i in 1:nt])
    @test full(C) ≈ full(A) * full(B)
end

@testset "host changes between waits are seen" begin
    x = ones(8)
    tp = PaRSEC.Taskpool(ctx)
    PaRSEC.@spawn tp device = :cuda scale!(INOUT(x), 2.0)
    wait(tp)
    @test all(==(2.0), x)
    x .= 10.0                       # direct host write, outside any task
    PaRSEC.@spawn tp device = :cuda scale!(INOUT(x), 2.0)
    wait(tp)
    @test all(==(20.0), x)
    close(tp)
end

@testset "failures in GPU bodies" begin
    x = ones(4)
    @test_throws PaRSEC.TaskFailedError PaRSEC.taskpool(ctx) do tp
        PaRSEC.@spawn tp device = :cuda (v -> error("gpu boom"))(INOUT(x))
    end
    PaRSEC.taskpool(ctx) do tp
        PaRSEC.@spawn tp device = :cuda scale!(INOUT(x), 3.0)
    end
    @test all(==(3.0), x)            # the runtime keeps working
    PaRSEC.taskpool(ctx) do tp
        @test_throws ArgumentError PaRSEC.@spawn tp device = :cuda identity(IN(Ref(1.0)))
    end
end

@testset "preferred GPU" begin
    x = ones(64)
    PaRSEC.taskpool(ctx) do tp
        @test_throws ArgumentError PaRSEC.prefer_gpu!(tp, x, 0)
        @test_throws ArgumentError PaRSEC.prefer_gpu!(tp, x, PaRSEC.ngpus(ctx) + 1)
        PaRSEC.prefer_gpu!(tp, x, PaRSEC.ngpus(ctx))
        PaRSEC.@spawn tp device = :cuda scale!(INOUT(x), 2.0)
        wait(tp)                                   # the preference survives the data being recreated
        PaRSEC.@spawn tp device = :cuda scale!(INOUT(x), 2.0)
    end
    @test all(==(4.0), x)
end

@testset "pin for the whole context" begin
    tiles = [fill(Float64(i), 256) for i in 1:4]
    @test PaRSEC.pin(ctx, tiles)
    @test length(ctx.pinned) == 4
    @test PaRSEC.pin(ctx, tiles[1])                # pinning again is a no-op
    for _ in 1:2                                   # several taskpools reuse the registration
        PaRSEC.taskpool(ctx) do tp
            for t in tiles
                PaRSEC.@spawn tp device = :cuda scale!(INOUT(t), 2.0)
            end
        end
        @test length(ctx.pinned) == 4
    end
    @test [t[1] for t in tiles] == [4.0, 8.0, 12.0, 16.0]
    PaRSEC.unpin(ctx, tiles)
    @test isempty(ctx.pinned)

    # with init(pin = true), an array registered by an open taskpool is taken over, and
    # stays pinned after it
    @test !ctx.autopin                             # the default: host memory stays pageable
    ctx.autopin = true
    y = ones(512)
    PaRSEC.taskpool(ctx) do tp
        PaRSEC.@spawn tp device = :cuda scale!(INOUT(y), 3.0)
        wait(tp)
        @test PaRSEC.pin(ctx, y)
        PaRSEC.@spawn tp device = :cuda scale!(INOUT(y), 3.0)
    end
    ctx.autopin = false
    @test all(==(9.0), y)
    @test haskey(ctx.pinned, Ptr{Cvoid}(pointer(y)))
    PaRSEC.taskpool(ctx) do tp                      # pinned memory works in a new taskpool
        PaRSEC.@spawn tp device = :cuda scale!(INOUT(y), 2.0)
    end
    @test all(==(18.0), y)
    PaRSEC.unpin(ctx, y)
    @test isempty(ctx.pinned)
    @test_throws ArgumentError PaRSEC.pin(ctx, [:a, :b])
end

@testset "writeback after the last write" begin
    x = ones(1024); y = zeros(1024)
    PaRSEC.taskpool(ctx) do tp
        PaRSEC.@spawn tp device = :cuda scale!(INOUT(x), 2.0)
        PaRSEC.@spawn tp device = :cuda scale!(INOUT(x; writeback = true), 3.0)
        @test !tp.data[Ptr{Cvoid}(pointer(x))].gpu_dirty      # nothing left to copy back
        PaRSEC.@spawn tp device = :cuda axpy!(INOUT(y), IN(x), 1.0)   # later GPU readers still work
        PaRSEC.@spawn tp copyto!(OUT(y), IN(x))                       # and CPU tasks see the result
        PaRSEC.@spawn tp device = :cuda scale!(OUT(x; writeback = true), 1.0)
    end
    @test all(==(6.0), x)
    @test all(==(6.0), y)
    # a later write without writeback makes the array pending again
    PaRSEC.taskpool(ctx) do tp
        PaRSEC.@spawn tp device = :cuda scale!(INOUT(x; writeback = true), 2.0)
        PaRSEC.@spawn tp device = :cuda scale!(INOUT(x), 2.0)
        @test tp.data[Ptr{Cvoid}(pointer(x))].gpu_dirty
    end
    @test all(==(24.0), x)
end

@testset "many taskpools with large arrays" begin
    # device memory is released between taskpools: 40 × 64 MB would not fit in the pool
    n = 8_000_000
    x = ones(n)
    for round in 1:40
        PaRSEC.taskpool(ctx) do tp
            PaRSEC.@spawn tp device = :cuda scale!(INOUT(x), 1.0 + 1 / round)
        end
    end
    @test x[1] ≈ prod(1.0 + 1 / r for r in 1:40)
    @test x[1] == x[end]
end

end # PaRSEC GPU

PaRSEC.finalize(ctx)
println("GPU TESTS RAN on ", CUDA.name(CUDA.device()))
