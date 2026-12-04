# Where PaRSEC.jl's time per task goes with small tiles.
#   julia -t 1 insert_profile.jl <n> <nb> <threads>      (PROFILE=0: timings only)
# 1. Cholesky with MKL kernels: total time, and when the inserting thread finished inserting.
# 2. The same task graph with empty bodies: the runtime's cost alone (insertion, scheduling,
#    body calls), against the number of tasks.
# 3. A sampling profile of the inserting thread during (2), flat, by function.
include("common.jl")
using PaRSEC, Profile, Printf
n, nb, threads = parse.(Int, ARGS[1:3])
nt = n ÷ nb
blas = setup_blas!()
ntasks = nt + nt * (nt - 1) + (nt - 2) * (nt - 1) * nt ÷ 6

noop1!(a) = nothing
noop2!(a, b) = nothing
noop3!(a, b, c) = nothing

function cholesky!(tp, L; empty = false)
    nt = size(L, 1)
    for k in 1:nt
        if empty
            PaRSEC.@spawn tp noop1!(INOUT(L[k, k]))
        else
            PaRSEC.@spawn tp potrf!(INOUT(L[k, k]))
        end
        for m in k+1:nt
            empty ? PaRSEC.@spawn(tp, noop2!(INOUT(L[m, k]), IN(L[k, k]))) :
                    PaRSEC.@spawn(tp, trsm!(INOUT(L[m, k]), IN(L[k, k])))
        end
        for j in k+1:nt
            empty ? PaRSEC.@spawn(tp, noop2!(INOUT(L[j, j]), IN(L[j, k]))) :
                    PaRSEC.@spawn(tp, syrk!(INOUT(L[j, j]), IN(L[j, k])))
            for m in j+1:nt
                empty ? PaRSEC.@spawn(tp, noop3!(INOUT(L[m, j]), IN(L[m, k]), IN(L[j, k]))) :
                        PaRSEC.@spawn(tp, gemm!(INOUT(L[m, j]), IN(L[m, k]), IN(L[j, k])))
            end
        end
    end
end

function timed(ctx, L; empty = false)
    t0 = time_ns(); tins = 0.0
    PaRSEC.taskpool(ctx) do tp
        cholesky!(tp, L; empty)
        tins = (time_ns() - t0) / 1e9
    end
    return tins, (time_ns() - t0) / 1e9
end

PaRSEC.init(nthreads = threads, gpus = 0, mca = ("mca_sched" => "lfq",)) do ctx
    w = make_tiles(4, 64)
    PaRSEC.taskpool(tp -> cholesky!(tp, w), ctx); PaRSEC.taskpool(tp -> cholesky!(tp, w; empty = true), ctx)
    A = make_tiles(nt, nb)
    for r in 1:3
        L = copy_tiles(A); GC.gc()
        tins, ttot = timed(ctx, L)
        @printf("INSERT kind=mkl n=%d nb=%d threads=%d tasks=%d rep=%d insert_s=%.3f total_s=%.3f us_per_task=%.2f gflops=%.1f\n",
                n, nb, threads, ntasks, r, tins, ttot, 1e6 * ttot / ntasks, n^3 / 3 / ttot / 1e9)
    end
    for r in 1:3
        L = copy_tiles(A); GC.gc()
        tins, ttot = timed(ctx, L; empty = true)
        @printf("INSERT kind=empty n=%d nb=%d threads=%d tasks=%d rep=%d insert_s=%.3f total_s=%.3f us_per_task=%.2f\n",
                n, nb, threads, ntasks, r, tins, ttot, 1e6 * ttot / ntasks)
    end
    get(ENV, "PROFILE", "1") == "1" || return
    # PROFILE_KIND=mkl profiles the run with real kernels; PROFILE_C=1 includes C frames
    pempty = get(ENV, "PROFILE_KIND", "empty") == "empty"
    L = copy_tiles(A); GC.gc()
    Profile.init(n = 10^7, delay = 0.0005)
    Profile.clear()
    gc0 = Base.gc_num()
    @profile timed(ctx, L; empty = pempty)
    gcd = Base.GC_Diff(Base.gc_num(), gc0)
    @printf("GC during the profiled run: %d collections (%d full), %.3f s paused, %.1f MB allocated\n",
            gcd.pause, gcd.full_sweep, gcd.total_time / 1e9, gcd.allocd / 1e6)
    println("PROFILE of the inserting thread (thread 1), kind=", pempty ? "empty" : "mkl", ", flat:")
    Profile.print(stdout; format = :flat, sortedby = :count, threads = 1, mincount = 20, noisefloor = 0,
                  C = get(ENV, "PROFILE_C", "0") == "1", maxdepth = 200)
end
