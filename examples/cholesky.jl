# Tiled Cholesky factorization on CPU cores.
#   julia --project examples/cholesky.jl [tiles] [tile size] [threads]
using PaRSEC, LinearAlgebra

nt = length(ARGS) >= 1 ? parse(Int, ARGS[1]) : 8
nb = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : 256
nthreads = length(ARGS) >= 3 ? parse(Int, ARGS[3]) : nothing
n = nt * nb

M = let B = rand(n, n); B * B' + n * I end
tiles = [M[(i-1)*nb+1:i*nb, (j-1)*nb+1:j*nb] for i in 1:nt, j in 1:nt]

potrf!(a) = (LAPACK.potrf!('L', a); nothing)
trsm!(b, l) = (BLAS.trsm!('R', 'L', 'T', 'N', 1.0, l, b); nothing)
syrk!(c, a) = (BLAS.syrk!('L', 'N', -1.0, a, 1.0, c); nothing)
gemm!(c, a, b) = (BLAS.gemm!('N', 'T', -1.0, a, b, 1.0, c); nothing)

BLAS.set_num_threads(1)          # PaRSEC provides the parallelism

PaRSEC.init(; nthreads, gpus = 0) do ctx
    t = @elapsed PaRSEC.taskpool(ctx) do tp
        for k in 1:nt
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
    L = zeros(n, n)
    for i in 1:nt, j in 1:i
        L[(i-1)*nb+1:i*nb, (j-1)*nb+1:j*nb] = i == j ? tril(tiles[i, j]) : tiles[i, j]
    end
    println("n = $n, $(ctx.nthreads) threads: $(round(t, digits = 3)) s, ",
            "residual = ", norm(L * L' - M) / norm(M))
end
