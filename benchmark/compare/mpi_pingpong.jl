# Point-to-point bandwidth and latency between rank 0 and every other rank (MPI.jl, the
# same MPI library as PaRSEC.jl and DPLASMA).  mpiexec -n R julia mpi_pingpong.jl
using MPI, Printf
MPI.Init()
comm = MPI.COMM_WORLD; rank = MPI.Comm_rank(comm); nr = MPI.Comm_size(comm)
for peer in 1:nr-1
    for bytes in (8, 1 << 20, 32 << 20)
        buf = zeros(UInt8, bytes); reps = bytes > (1 << 20) ? 20 : 200
        MPI.Barrier(comm)
        t0 = time_ns()
        for _ in 1:reps
            if rank == 0
                MPI.Send(buf, comm; dest = peer, tag = 1); MPI.Recv!(buf, comm; source = peer, tag = 2)
            elseif rank == peer
                MPI.Recv!(buf, comm; source = 0, tag = 1); MPI.Send(buf, comm; dest = 0, tag = 2)
            end
        end
        t = (time_ns() - t0) / 1e9 / reps / 2      # one way
        rank == 0 && @printf("PINGPONG peer=%d host=%s bytes=%d one_way_us=%.1f GB_per_s=%.2f\n",
                             peer, gethostname(), bytes, 1e6 * t, bytes / t / 1e9)
    end
end
MPI.Barrier(comm)
println("HOST rank=$rank host=$(gethostname()) threads=$(Sys.CPU_THREADS)")
