# A tile-to-tile chain that crosses ranks at every step: cost of moving a tile between ranks.
#   mpiexec -n 2 julia --project benchmark/dist_chain.jl
using PaRSEC, MPI, Printf
MPI.Init(threadlevel = :multiple)
rank = MPI.Comm_rank(MPI.COMM_WORLD); nr = MPI.Comm_size(MPI.COMM_WORLD)
add!(y, x) = (y .+= x; nothing)
PaRSEC.init(nthreads = 2, gpus = 0) do ctx
    for nbytes in (8 * 1024, 1024^2, 64 * 1024^2)
        n = nbytes ÷ 8; nt = 2 * nr; hops = nbytes > 10^7 ? 40 : 400
        c = PaRSEC.TileCollection{Float64}(ctx, (n,), nt)
        for i in 1:nt; PaRSEC.islocal(c[i]) && fill!(PaRSEC.localdata(c[i]), 1.0); end
        chain(tp, k) = for h in 1:k; PaRSEC.@spawn tp add!(INOUT(c[h % nt + 1]), IN(c[(h - 1) % nt + 1])); end
        PaRSEC.taskpool(tp -> chain(tp, 4), ctx)
        MPI.Barrier(MPI.COMM_WORLD)
        t = @elapsed PaRSEC.taskpool(tp -> chain(tp, hops), ctx)
        rank == 0 && @printf("RESULT dist ranks=%d tile=%d KiB hops=%d  %.1f us/hop  %.0f MB/s\n", nr, nbytes ÷ 1024, hops, 1e6 * t / hops, nbytes * hops / t / 1e6)
        close(c)
    end
end
