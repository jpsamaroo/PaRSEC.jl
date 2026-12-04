# PaRSEC.jl side of the comparison, variant for the NUMA experiment: with BENCH_NUMA=1 the
# tiles of each repetition are written by PaRSEC tasks (first touch by the pinned worker
# threads, as DPLASMA initialises its matrix) instead of by Julia threads.
#   julia parsecjl.jl <cpu|gpu> <potrf|gemm> <n> <nb> <threads> <gpus> <reps> [check=1]
include("common.jl")
using PaRSEC
mode, kernel = ARGS[1], ARGS[2]
n, nb, threads, ngpu, reps = parse.(Int, ARGS[3:7])
docheck = length(ARGS) < 8 || ARGS[8] == "1"
gpu = mode == "gpu"
gpu && include("gpu_kernels.jl")
# ablation: BENCH_NO_PIN=1 leaves host arrays pageable (no page-locking by the CUDA extension)
gpu && get(ENV, "BENCH_NO_PIN", "0") == "1" && (PaRSEC._gpu_pin[] = nothing)
blas = setup_blas!()
nt = n ÷ nb
dev = gpu ? :cuda : :cpu
# BENCH_PREPIN=1: page-lock the tiles before the timer starts and unlock them after it
# stops, as DPLASMA does (its matrix is registered when the taskpool is created, outside
# the factorisation time). The package then finds the memory already pinned.
const PREPIN = gpu && get(ENV, "BENCH_PREPIN", "0") == "1"
prepin(ts) = PREPIN ? Any[CUDA.register(CUDA.HostMemory, pointer(t), sizeof(t), CUDA.MEMHOSTREGISTER_PORTABLE)
                          for t in ts] : Any[]
unpin(hs) = for h in hs; CUDA.unregister(h); end
lower(t) = [t[i, j] for j in axes(t, 2) for i in j:size(t, 1)]
variant = let v = String[]
    get(ENV, "BENCH_NUMA", "0") == "1" && push!(v, "numa")
    Threads.nthreads() == 1 && push!(v, "jt1")
    PREPIN && push!(v, "prepin")
    get(ENV, "BENCH_NO_PIN", "0") == "1" && push!(v, "nopin")
    get(ENV, "BENCH_DEVICE_SCALARS", "1") == "0" && push!(v, "hostscalars")
    isempty(v) ? "" : " variant=" * join(v, "+")
end

function cholesky!(tp, L)
    nt = size(L, 1)
    for k in 1:nt
        PaRSEC.@spawn tp device = dev potrf!(INOUT(L[k, k]))
        for m in k+1:nt
            PaRSEC.@spawn tp device = dev trsm!(INOUT(L[m, k]), IN(L[k, k]))
        end
        for j in k+1:nt
            PaRSEC.@spawn tp device = dev syrk!(INOUT(L[j, j]), IN(L[j, k]))
            for m in j+1:nt
                PaRSEC.@spawn tp device = dev gemm!(INOUT(L[m, j]), IN(L[m, k]), IN(L[j, k]))
            end
        end
    end
end

function product!(tp, C, A, B)
    nt = size(C, 1)
    for k in 1:nt, j in 1:nt, i in 1:nt
        PaRSEC.@spawn tp device = dev gemm_nn!(INOUT(C[i, j]), IN(A[i, k]), IN(B[k, j]))
    end
end

mca = Any["device_cuda_memory_use" => parse(Int, get(ENV, "BENCH_GPU_MEM", "80"))]
haskey(ENV, "BENCH_SCHED") && push!(mca, "mca_sched" => ENV["BENCH_SCHED"])
PaRSEC.init(nthreads = threads, gpus = gpu ? ngpu : 0, mca = Tuple(mca)) do ctx
    gpu && PaRSEC.ngpus(ctx) != ngpu && error("PaRSEC sees $(PaRSEC.ngpus(ctx)) GPUs, expected $ngpu")
    # compile everything on a small problem first
    w = make_tiles(4, 64); g = [rand(64, 64) for _ in 1:2, _ in 1:2]; g2 = [rand(64, 64) for _ in 1:2, _ in 1:2]
    PaRSEC.taskpool(tp -> cholesky!(tp, w), ctx)
    PaRSEC.taskpool(tp -> product!(tp, [zeros(64, 64) for _ in 1:2, _ in 1:2], g, g2), ctx)
    if kernel == "potrf"
        A = make_tiles(nt, nb)
        for r in 1:reps
            if get(ENV, "BENCH_NUMA", "0") == "1"
                L = similar(A)
                for j in 1:nt, i in j:nt
                    L[i, j] = Matrix{Float64}(undef, nb, nb)
                end
                PaRSEC.taskpool(ctx) do tp
                    for j in 1:nt, i in j:nt
                        PaRSEC.@spawn tp copyto!(OUT(L[i, j]), IN(A[i, j]))
                    end
                end
            else
                L = copy_tiles(A)
            end
            GC.gc()
            pins = prepin(lower(L))
            PaRSEC.reset_profile!(); PaRSEC.profile!(get(ENV, "BENCH_PROFILE", "0") == "1")
            prof = gpu && get(ENV, "BENCH_NSYS", "0") == "1" && r == reps
            prof && CUDA.Profile.start()
            t = @elapsed PaRSEC.taskpool(tp -> cholesky!(tp, L), ctx)
            prof && CUDA.Profile.stop()
            PaRSEC.profile!(false)
            unpin(pins)
            res = (docheck && r == 1) ? check_cholesky(A, L) : NaN
            report(system = "PaRSEC.jl", kernel = kernel, device = mode, threads = threads, gpus = ngpu,
                   n = n, nb = nb, seconds = t, check = res, extra = "rep=$r blas=$blas" * variant)
            if get(ENV, "BENCH_PROFILE", "0") == "1"
                for p in PaRSEC.profile_summary().tasks
                    @printf("PROFILE system=PaRSEC.jl threads=%d gpus=%d n=%d nb=%d task=%s count=%d seconds=%.4f\n",
                            threads, ngpu, n, nb, p.name, p.count, p.seconds)
                end
            end
        end
    else
        rng = MersenneTwister(3)
        A = [rand(rng, nb, nb) for _ in 1:nt, _ in 1:nt]; B = [rand(rng, nb, nb) for _ in 1:nt, _ in 1:nt]
        pinsAB = prepin(vcat(vec(A), vec(B)))
        for r in 1:reps
            C = [zeros(nb, nb) for _ in 1:nt, _ in 1:nt]
            GC.gc()
            pins = prepin(vec(C))
            t = @elapsed PaRSEC.taskpool(tp -> product!(tp, C, A, B), ctx)
            unpin(pins)
            res = NaN
            if docheck && r == 1     # check one block row against a CPU product
                ref = reduce(+, A[1, k] * B[k, j] for k in 1:nt for j in 1:1)
                res = norm(C[1, 1] - ref) / norm(ref)
            end
            report(system = "PaRSEC.jl", kernel = kernel, device = mode, threads = threads, gpus = ngpu,
                   n = n, nb = nb, seconds = t, check = res, extra = "rep=$r blas=$blas" * variant)
        end
        unpin(pinsAB)
    end
end
