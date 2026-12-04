# Cost per task of PaRSEC.jl's insertion, Julia side: the Cholesky task graph with empty
# bodies (no kernels), timed, then profiled on the inserting thread by self time.
#   julia -t 1 insert_jlprof.jl <nt> <threads>        (JLPROF_PROFILE=0: timings only)
using PaRSEC, Profile, Printf
nt, threads = parse.(Int, ARGS[1:2])
ntasks = nt + nt * (nt - 1) + (nt - 2) * (nt - 1) * nt ÷ 6

noop1!(a) = nothing
noop2!(a, b) = nothing
noop3!(a, b, c) = nothing

function graph!(tp, L)
    nt = size(L, 1)
    for k in 1:nt
        PaRSEC.@spawn tp noop1!(INOUT(L[k, k]))
        for m in k+1:nt
            PaRSEC.@spawn tp noop2!(INOUT(L[m, k]), IN(L[k, k]))
        end
        for j in k+1:nt
            PaRSEC.@spawn tp noop2!(INOUT(L[j, j]), IN(L[j, k]))
            for m in j+1:nt
                PaRSEC.@spawn tp noop3!(INOUT(L[m, j]), IN(L[m, k]), IN(L[j, k]))
            end
        end
    end
end

PaRSEC.init(nthreads = threads, gpus = 0) do ctx
    L = [zeros(8, 8) for _ in 1:nt, _ in 1:nt]
    w = [zeros(8, 8) for _ in 1:4, _ in 1:4]
    PaRSEC.taskpool(tp -> graph!(tp, w), ctx)
    for r in 1:5
        GC.gc()
        a0 = Base.gc_num().allocd
        t = @elapsed PaRSEC.taskpool(tp -> graph!(tp, L), ctx)
        @printf("JLPROF nt=%d tasks=%d threads=%d rep=%d seconds=%.3f us_per_task=%.2f bytes_per_task=%.0f\n",
                nt, ntasks, threads, r, t, 1e6 * t / ntasks, (Base.gc_num().allocd - a0) / ntasks)
    end
    get(ENV, "JLPROF_PROFILE", "1") == "1" || return
    Profile.init(n = 10^7, delay = 0.0001)
    Profile.clear()
    @profile for r in 1:2
        PaRSEC.taskpool(tp -> graph!(tp, L), ctx)
    end
    println("PROFILE inserting thread, Julia frames, by self time:")
    Profile.print(stdout; format = :flat, sortedby = :overhead, threads = 1, mincount = 30, C = false, noisefloor = 0)
end
