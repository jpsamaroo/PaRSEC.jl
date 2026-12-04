# Dagger.jl side of the comparison: the same tiles, kernels and task order, through
# Dagger's datadeps (spawn_datadeps with In/InOut). Start Julia with -t <threads>.
#   julia -t T dagger.jl <cpu|gpu> <potrf|gemm> <n> <nb> <threads> <gpus> <reps> [check=1]
include("common.jl")
using Dagger
mode, kernel = ARGS[1], ARGS[2]
n, nb, threads, ngpu, reps = parse.(Int, ARGS[3:7])
docheck = length(ARGS) < 8 || ARGS[8] == "1"
gpu = mode == "gpu"
if gpu
    include("gpu_kernels.jl")
    using DaggerGPU
end
Threads.nthreads() == threads || @warn "Julia runs $(Threads.nthreads()) threads, expected $threads"
blas = setup_blas!()
nt = n ÷ nb
sched = Symbol(get(ENV, "BENCH_DAGGER_SCHED", "roundrobin"))

function cholesky!(L)
    nt = size(L, 1)
    Dagger.spawn_datadeps(; scheduler = sched) do
        for k in 1:nt
            Dagger.@spawn potrf!(InOut(L[k, k]))
            for m in k+1:nt
                Dagger.@spawn trsm!(InOut(L[m, k]), In(L[k, k]))
            end
            for j in k+1:nt
                Dagger.@spawn syrk!(InOut(L[j, j]), In(L[j, k]))
                for m in j+1:nt
                    Dagger.@spawn gemm!(InOut(L[m, j]), In(L[m, k]), In(L[j, k]))
                end
            end
        end
    end
end

function product!(C, A, B)
    nt = size(C, 1)
    Dagger.spawn_datadeps(; scheduler = sched) do
        for k in 1:nt, j in 1:nt, i in 1:nt
            Dagger.@spawn gemm_nn!(InOut(C[i, j]), In(A[i, k]), In(B[k, j]))
        end
    end
end

scope = gpu ? Dagger.scope(cuda_gpus = 1:ngpu) : Dagger.scope(threads = 1:threads)
run(f) = Dagger.with_options(f; scope = scope)

w = make_tiles(4, 64); g = [rand(64, 64) for _ in 1:2, _ in 1:2]; g2 = [rand(64, 64) for _ in 1:2, _ in 1:2]
run(() -> cholesky!(w))
run(() -> product!([zeros(64, 64) for _ in 1:2, _ in 1:2], g, g2))
if kernel == "potrf"
    A = make_tiles(nt, nb)
    for r in 1:reps
        L = copy_tiles(A)
        GC.gc()
        prof = gpu && get(ENV, "BENCH_NSYS", "0") == "1" && r == reps
        prof && CUDA.Profile.start()
        t = @elapsed run(() -> cholesky!(L))
        prof && CUDA.Profile.stop()
        res = (docheck && r == 1) ? check_cholesky(A, L) : NaN
        report(system = "Dagger.jl", kernel = kernel, device = mode, threads = threads, gpus = ngpu,
               n = n, nb = nb, seconds = t, check = res, extra = "rep=$r blas=$blas sched=$sched" * (mode == "gpu" ? " variant=$(KERNELS)" : ""))
    end
else
    rng = MersenneTwister(3)
    A = [rand(rng, nb, nb) for _ in 1:nt, _ in 1:nt]; B = [rand(rng, nb, nb) for _ in 1:nt, _ in 1:nt]
    for r in 1:reps
        C = [zeros(nb, nb) for _ in 1:nt, _ in 1:nt]
        GC.gc()
        t = @elapsed run(() -> product!(C, A, B))
        res = NaN
        if docheck && r == 1
            ref = reduce(+, A[1, k] * B[k, 1] for k in 1:nt)
            res = norm(C[1, 1] - ref) / norm(ref)
        end
        report(system = "Dagger.jl", kernel = kernel, device = mode, threads = threads, gpus = ngpu,
               n = n, nb = nb, seconds = t, check = res, extra = "rep=$r blas=$blas sched=$sched" * (mode == "gpu" ? " variant=$(KERNELS)" : ""))
    end
end
