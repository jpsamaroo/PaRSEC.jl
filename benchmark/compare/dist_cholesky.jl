# Distributed tiled Cholesky with PaRSEC.jl: tiles in a PaRSEC.TileCollection, owned by the
# ranks in a P × Q block-cyclic map (DPLASMA's distribution), CPU kernels from common.jl.
#   mpiexec -n R julia dist_cholesky.jl <n> <nb> <threads per rank> <P> <reps> [check=1]
# Every rank inserts the whole task graph; PaRSEC runs each task on the owner of the tile it
# writes and moves the tiles it reads. The matrix is generated tile by tile on the owners
# (tasks with OUT), so its memory is also first written by PaRSEC's workers. Times are
# taken between two barriers, as DPLASMA's testing programs do; check=1 gathers the factor
# on rank 0 (small n only) and compares L Lᵀ with A.
using MPI
MPI.Init(threadlevel = :multiple)
include("common.jl")
using PaRSEC, Random, LinearAlgebra, Printf
const comm = MPI.COMM_WORLD
const rank = MPI.Comm_rank(comm)
const nr = MPI.Comm_size(comm)
n, nb, threads, P, reps = parse.(Int, ARGS[1:5])
docheck = length(ARGS) < 6 || ARGS[6] == "1"
nr % P == 0 || error("P = $P does not divide the number of ranks $nr")
const Q = nr ÷ P
const nt = n ÷ nb
idx(m, k) = (k - 1) * nt + m
tile_owner(i) = (m = (i - 1) % nt + 1; k = (i - 1) ÷ nt + 1; ((m - 1) % P) * Q + (k - 1) % Q)

# A = R + Rᵀ + n I with R(m, k) drawn from a seed of its own: any rank can make any tile
function gen!(a, m, k)
    a .= rand(MersenneTwister(m * 100_003 + k), nb, nb) .+ rand(MersenneTwister(k * 100_003 + m), nb, nb)'
    if m == k
        for d in 1:nb
            a[d, d] += n
        end
    end
    return nothing
end

# DPLASMA's Cholesky priorities (zpotrf_L.jdf), 0-based tile indices
prio_potrf(k) = (nt - k)^3
prio_trsm(m, k) = (nt - m)^3 + 3 * (m - k) * (2nt - k - m - 1)
prio_syrk(k, m) = (nt - m)^3 + 3 * (m - k)
prio_gemm(m, j, k) = (nt - m)^3 + 3 * (m - j) * (2nt - m - j - 3) + 6 * (m - k)

function cholesky!(tp, c)
    for k in 1:nt
        PaRSEC.@spawn tp priority = prio_potrf(k - 1) potrf!(INOUT(c[idx(k, k)]))
        for m in k+1:nt
            PaRSEC.@spawn tp priority = prio_trsm(m - 1, k - 1) trsm!(INOUT(c[idx(m, k)]), IN(c[idx(k, k)]))
        end
        for j in k+1:nt
            PaRSEC.@spawn tp priority = prio_syrk(k - 1, j - 1) syrk!(INOUT(c[idx(j, j)]), IN(c[idx(j, k)]))
            for m in j+1:nt
                PaRSEC.@spawn tp priority = prio_gemm(m - 1, j - 1, k - 1) gemm!(INOUT(c[idx(m, j)]), IN(c[idx(m, k)]),
                                                                                IN(c[idx(j, k)]))
            end
        end
    end
end

generate!(tp, c) = for k in 1:nt, m in k:nt
    PaRSEC.@spawn tp gen!(OUT(c[idx(m, k)]), m, k)
end

# ‖A − L Lᵀ‖ / ‖A‖ with the factor gathered on rank 0
function check(c)
    L = rank == 0 ? zeros(n, n) : nothing
    for k in 1:nt, m in k:nt
        i = idx(m, k); o = tile_owner(i)
        if o == rank
            t = PaRSEC.localdata(c[i])
            rank == 0 ? (L[(m-1)*nb+1:m*nb, (k-1)*nb+1:k*nb] .= t) : MPI.Send(t, comm; dest = 0, tag = i)
        elseif rank == 0
            buf = Matrix{Float64}(undef, nb, nb)
            MPI.Recv!(buf, comm; source = o, tag = i)
            L[(m-1)*nb+1:m*nb, (k-1)*nb+1:k*nb] .= buf
        end
    end
    rank == 0 || return NaN
    A = zeros(n, n); t = zeros(nb, nb)
    for k in 1:nt, m in k:nt
        gen!(t, m, k)
        A[(m-1)*nb+1:m*nb, (k-1)*nb+1:k*nb] .= t
        m == k || (A[(k-1)*nb+1:k*nb, (m-1)*nb+1:m*nb] .= t')
    end
    for k in 1:nt   # keep the lower triangle of the diagonal tiles
        b = view(L, (k-1)*nb+1:k*nb, (k-1)*nb+1:k*nb); b .= tril(b)
    end
    return norm(A - L * L') / norm(A)
end

blas = setup_blas!()
mca = Any["mca_sched" => get(ENV, "BENCH_SCHED", "lfq")]
PaRSEC.init(nthreads = threads, gpus = 0, mca = Tuple(mca)) do ctx
    PaRSEC.nranks(ctx) == nr || error("PaRSEC sees $(PaRSEC.nranks(ctx)) ranks, MPI $nr")
    c = PaRSEC.TileCollection{Float64}(ctx, (nb, nb), nt * nt; owner = tile_owner)
    for r in 1:reps
        PaRSEC.taskpool(tp -> generate!(tp, c), ctx)
        GC.gc()
        MPI.Barrier(comm)
        t0 = time_ns()
        PaRSEC.taskpool(tp -> cholesky!(tp, c), ctx)
        MPI.Barrier(comm)
        t = MPI.Allreduce((time_ns() - t0) / 1e9, max, comm)
        res = (docheck && r == 1 && n <= 12288) ? check(c) : NaN
        rank == 0 && report(system = "PaRSEC.jl", kernel = "potrf", device = "cpu", threads = threads, gpus = 0,
                            n = n, nb = nb, seconds = t, check = res,
                            extra = "rep=$r blas=$blas ranks=$nr P=$P Q=$Q variant=dist")
    end
    close(c)
end
