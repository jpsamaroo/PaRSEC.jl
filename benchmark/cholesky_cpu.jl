# Tiled Cholesky on CPU cores, with the task profiler.
#   julia --project benchmark/cholesky_cpu.jl <threads> [tiles=32] [tile size=512]
using PaRSEC, LinearAlgebra, Printf
nth = parse(Int, ARGS[1]); nt = length(ARGS) > 1 ? parse(Int, ARGS[2]) : 32
nb = length(ARGS) > 2 ? parse(Int, ARGS[3]) : 512
n = nt * nb
potrf!(a) = (LAPACK.potrf!('L', a); nothing)
trsm!(b, l) = (BLAS.trsm!('R', 'L', 'T', 'N', 1.0, l, b); nothing)
syrk!(c, a) = (BLAS.syrk!('L', 'N', -1.0, a, 1.0, c); nothing)
gemm!(c, a, b) = (BLAS.gemm!('N', 'T', -1.0, a, b, 1.0, c); nothing)
function factor!(ctx, tiles)
    nt = size(tiles, 1)
    tins = 0.0
    twall = @elapsed PaRSEC.taskpool(ctx) do tp
        tins = @elapsed for k in 1:nt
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
    return twall, tins
end
maketiles(nt, nb) = (t = [zeros(nb, nb) for _ in 1:nt, _ in 1:nt]; for k in 1:nt; t[k, k] .= rand(nb, nb); t[k, k] .= t[k, k] * t[k, k]' + nt * nb * I; end;
                     for i in 1:nt, j in 1:i-1; t[i, j] .= rand(nb, nb) ./ nb; end; t)
BLAS.set_num_threads(1)
PaRSEC.init(nthreads = nth, gpus = 0) do ctx
    factor!(ctx, maketiles(4, 64))                       # compile
    tiles = maketiles(nt, nb)
    PaRSEC.reset_profile!(); PaRSEC.profile!(true)
    twall, tins = factor!(ctx, tiles)
    PaRSEC.profile!(false)
    prof = PaRSEC.profile_summary()
    body = sum(t.seconds for t in prof.tasks); ntasks = sum(t.count for t in prof.tasks)
    @printf("RESULT cholesky threads=%d n=%d tasks=%d wall=%.3f s  gflops=%.1f  insert=%.3f s  in_bodies=%.1f%% of threads*wall\n",
            nth, n, ntasks, twall, n^3 / 3 / twall / 1e9, tins, 100 * body / (nth * twall))
    for t in prof.tasks
        @printf("PROFILE threads=%d %-6s count=%5d total=%8.3f s mean=%7.3f ms\n", nth, t.name, t.count, t.seconds, 1e3 * t.seconds / t.count)
    end
    busy = [t.seconds for t in prof.threads]
    @printf("THREADS threads=%d ran_tasks_on=%d  busiest=%.2f s  idlest=%.2f s\n", nth, length(busy), maximum(busy), minimum(busy))
end
