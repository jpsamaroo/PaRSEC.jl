# PaRSEC.jl side of the comparison.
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
# BENCH_PREPIN=1: page-lock the tiles with PaRSEC.pin before the timer starts and unlock
# them after it stops, as DPLASMA does (its matrix is registered when the taskpool is
# created, outside the factorisation time).
const PREPIN = gpu && get(ENV, "BENCH_PREPIN", "0") == "1"
prepin(ctx, ts) = (PREPIN && PaRSEC.pin(ctx, ts); ts)
unpin(ctx, ts) = (PREPIN && PaRSEC.unpin(ctx, ts); nothing)
lower(t) = [t[i, j] for j in axes(t, 2) for i in j:size(t, 1)]
variant = let v = String[]
    gpu && get(ENV, "BENCH_PLACE", "0") == "1" && push!(v, "place")
    PREPIN && push!(v, "prepin")
    get(ENV, "BENCH_PRIO", "0") == "1" && push!(v, "prio")
    get(ENV, "BENCH_WRITEBACK", "0") == "1" && push!(v, "wb")
    get(ENV, "BENCH_GEMM_ORDER", "k") == "tile" && push!(v, "tileorder")
    get(ENV, "BENCH_GEMM_ORDER", "k") == "stagger" && push!(v, "stagger")
    get(ENV, "BENCH_GEMM_PRIO", "0") == "1" && push!(v, "gprio")
    get(ENV, "BENCH_GEMM_FRESH", "0") == "1" && push!(v, "fresh")
    haskey(ENV, "PARSEC_MCA_device_cuda_max_streams") && push!(v, "streams" * ENV["PARSEC_MCA_device_cuda_max_streams"])
    get(ENV, "PARSEC_MCA_device_cuda_exec_delay_batch", "1") == "0" && push!(v, "nodelay")
    get(ENV, "BENCH_NO_PIN", "0") == "1" && push!(v, "nopin")
    gpu && push!(v, KERNELS)                 # how the GPU kernels call cuBLAS (gpu_kernels.jl)
    isempty(v) ? "" : " variant=" * join(v, "+")
end

# BENCH_PLACE=1: give every tile a preferred GPU with DPLASMA's map (dplasma_advise_data_on_device,
# 2D cyclic over a near-square grid of the GPUs), as DPLASMA's testing programs do.
const PLACE = gpu && get(ENV, "BENCH_PLACE", "0") == "1"
function gpu_grid(g)
    p = floor(Int, sqrt(g + 1.0))
    while g % p != 0; p -= 1; end
    return g ÷ p, p                       # (rows, cols), cols = DPLASMA's dplasma_grid_calculation
end
function place!(tp, T, lower)
    PLACE || return
    rows, cols = gpu_grid(ngpu)
    for j in axes(T, 2), i in (lower ? (j:size(T, 1)) : axes(T, 1))
        PaRSEC.prefer_gpu!(tp, T[i, j], ((i - 1) % rows) * cols + (j - 1) % cols + 1)
    end
end

# BENCH_PRIO=1: DPLASMA's Cholesky priorities (zpotrf_L.jdf), which favour the tasks on the
# critical path (the next panel) over the trailing updates. In 0-based tile indices, with
# MT tiles per side: potrf(k) (MT-k)^3, trsm(m,k) (MT-m)^3 + 3(m-k)(2MT-k-m-1),
# syrk(k,m) (MT-m)^3 + 3(m-k), gemm(m,n,k) (MT-m)^3 + 3(m-n)(2MT-m-n-3) + 6(m-k).
const PRIO = get(ENV, "BENCH_PRIO", "0") == "1"
# BENCH_WRITEBACK=1: copy each tile back to the host right after its last write
# (INOUT(x; writeback = true)), as DPLASMA does, instead of all of them when the taskpool waits
const WB = get(ENV, "BENCH_WRITEBACK", "0") == "1"
prio_potrf(T, k) = PRIO ? (T - k)^3 : 0
prio_trsm(T, m, k) = PRIO ? (T - m)^3 + 3 * (m - k) * (2T - k - m - 1) : 0
prio_syrk(T, k, m) = PRIO ? (T - m)^3 + 3 * (m - k) : 0
prio_gemm(T, m, n, k) = PRIO ? (T - m)^3 + 3 * (m - n) * (2T - m - n - 3) + 6 * (m - k) : 0

function cholesky!(tp, L)
    nt = size(L, 1)
    place!(tp, L, true)
    for k in 1:nt
        k0 = k - 1
        PaRSEC.@spawn tp device = dev priority = prio_potrf(nt, k0) potrf!(INOUT(L[k, k]; writeback = WB))
        for m in k+1:nt
            PaRSEC.@spawn tp device = dev priority = prio_trsm(nt, m - 1, k0) trsm!(INOUT(L[m, k]; writeback = WB), IN(L[k, k]))
        end
        for j in k+1:nt
            PaRSEC.@spawn tp device = dev priority = prio_syrk(nt, k0, j - 1) syrk!(INOUT(L[j, j]), IN(L[j, k]))
            for m in j+1:nt
                PaRSEC.@spawn tp device = dev priority = prio_gemm(nt, m - 1, j - 1, k0) gemm!(INOUT(L[m, j]), IN(L[m, k]), IN(L[j, k]))
            end
        end
    end
end

function product!(tp, C, A, B)
    nt = size(C, 1)
    place!(tp, C, false); place!(tp, A, false); place!(tp, B, false)
    # BENCH_GEMM_PRIO=1: earlier updates (smaller k) first, so that the tiles of A and B for the
    # next updates are fetched while the current ones compute
    prio(k) = get(ENV, "BENCH_GEMM_PRIO", "0") == "1" ? nt - k + 1 : 0
    order = get(ENV, "BENCH_GEMM_ORDER", "k")
    if order == "stagger"
        # every GPU starts its tiles of C at a different k, so that a tile of A or B is fetched
        # from the host by the first GPU that needs it and copied over NVLink to the others
        rows, cols = PLACE ? gpu_grid(ngpu) : (1, 1)
        g(i, j) = PLACE ? ((i - 1) % rows) * cols + (j - 1) % cols : 0
        for s in 1:nt, j in 1:nt, i in 1:nt
            k = mod(s - 1 + g(i, j) * nt ÷ ngpu, nt) + 1
            PaRSEC.@spawn tp device = dev priority = prio(s) gemm_nn!(INOUT(C[i, j]; writeback = WB && s == nt), IN(A[i, k]), IN(B[k, j]))
        end
    elseif order == "k"                              # one rank-nb update of all of C after the other
        for k in 1:nt, j in 1:nt, i in 1:nt
            PaRSEC.@spawn tp device = dev priority = prio(k) gemm_nn!(INOUT(C[i, j]; writeback = WB && k == nt), IN(A[i, k]), IN(B[k, j]))
        end
    else                                             # all updates of one tile of C after the other
        for j in 1:nt, i in 1:nt, k in 1:nt
            PaRSEC.@spawn tp device = dev priority = prio(k) gemm_nn!(INOUT(C[i, j]; writeback = WB && k == nt), IN(A[i, k]), IN(B[k, j]))
        end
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
            L = copy_tiles(A)
            GC.gc()
            tpin = @elapsed pins = prepin(ctx, lower(L))
            PaRSEC.reset_profile!(); PaRSEC.profile!(get(ENV, "BENCH_PROFILE", "0") == "1")
            prof = gpu && get(ENV, "BENCH_NSYS", "0") == "1" && r == reps
            prof && CUDA.Profile.start()
            t = @elapsed PaRSEC.taskpool(tp -> cholesky!(tp, L), ctx)
            prof && CUDA.Profile.stop()
            PaRSEC.profile!(false)
            tunpin = @elapsed unpin(ctx, pins)
            # time spent page-locking and unlocking the tiles, outside the timer
            PREPIN && println("PIN system=PaRSEC.jl kernel=potrf gpus=$ngpu n=$n nb=$nb rep=$r tiles=$(length(pins)) ",
                              "GB=$(round(sum(sizeof, pins) / 1e9, digits = 3)) pin_s=$(round(tpin, digits = 4)) ",
                              "unpin_s=$(round(tunpin, digits = 4))")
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
        pinsAB = prepin(ctx, vcat(vec(A), vec(B)))
        # BENCH_GEMM_FRESH=1: new copies of A and B for every repetition (as Cholesky copies its matrix)
        fresh = get(ENV, "BENCH_GEMM_FRESH", "0") == "1"
        fresh && unpin(ctx, pinsAB)
        A0, B0 = A, B
        for r in 1:reps
            if fresh
                A = [copy(t) for t in A0]; B = [copy(t) for t in B0]
                pinsAB = prepin(ctx, vcat(vec(A), vec(B)))
            end
            C = [zeros(nb, nb) for _ in 1:nt, _ in 1:nt]
            GC.gc()
            pins = prepin(ctx, vec(C))
            prof = gpu && get(ENV, "BENCH_NSYS", "0") == "1" && r == reps
            prof && CUDA.Profile.start()
            t = @elapsed PaRSEC.taskpool(tp -> product!(tp, C, A, B), ctx)
            prof && CUDA.Profile.stop()
            unpin(ctx, pins)
            res = NaN
            if docheck && r == 1     # check one block row against a CPU product
                ref = reduce(+, A[1, k] * B[k, j] for k in 1:nt for j in 1:1)
                res = norm(C[1, 1] - ref) / norm(ref)
            end
            report(system = "PaRSEC.jl", kernel = kernel, device = mode, threads = threads, gpus = ngpu,
                   n = n, nb = nb, seconds = t, check = res, extra = "rep=$r blas=$blas" * variant)
            fresh && r < reps && unpin(ctx, pinsAB)
        end
        unpin(ctx, pinsAB)
    end
end
