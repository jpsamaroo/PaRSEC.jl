# Shared pieces of the comparison: BLAS selection, the tiled matrix, the kernels,
# the correctness check and the result format. Included by parsecjl.jl and dagger.jl.
using LinearAlgebra, Printf, Random, Libdl

# All systems use the same BLAS. BENCH_MKL_RT points at libmkl_rt.so (the one DPLASMA
# links); Julia then forwards its BLAS/LAPACK calls there through libblastrampoline.
function setup_blas!()
    mkl = get(ENV, "BENCH_MKL_RT", "")
    if !isempty(mkl)
        # 64-bit integers and the gfortran calling convention, as Julia's BLAS calls
        # expect; sequential MKL, as DPLASMA links it (mkl_sequential)
        h = Libdl.dlopen(mkl, Libdl.RTLD_GLOBAL)
        ccall(Libdl.dlsym(h, :MKL_Set_Interface_Layer), Cint, (Cint,), 1 | 2)
        ccall(Libdl.dlsym(h, :MKL_Set_Threading_Layer), Cint, (Cint,), 1)
        BLAS.lbt_forward(mkl; clear = true)
    end
    BLAS.set_num_threads(1)
    lib = first(BLAS.get_config().loaded_libs)
    a = rand(64, 64); b = rand(64, 64)
    a * b ≈ Float64[sum(a[i, k] * b[k, j] for k in 1:64) for i in 1:64, j in 1:64] ||
        error("BLAS forwarding to $(lib.libname) gives wrong results")
    return "$(basename(lib.libname))($(lib.interface))"
end

# Lower-triangular tiles of an SPD matrix of order nt*nb: random off-diagonal tiles in
# [0, 1), symmetric random diagonal tiles plus n*I (diagonally dominant, hence SPD).
function make_tiles(nt::Int, nb::Int; seed = 42)
    n = nt * nb
    tiles = Matrix{Matrix{Float64}}(undef, nt, nt)
    idx = [(i, j) for j in 1:nt for i in j:nt]
    Threads.@threads for k in eachindex(idx)
        i, j = idx[k]
        rng = MersenneTwister(seed + 1_000_003 * i + j)
        t = rand(rng, nb, nb)
        if i == j
            t .= (t .+ t') ./ 2
            t[diagind(t)] .+= n
        end
        tiles[i, j] = t
    end
    return tiles
end

function copy_tiles(t)
    c = similar(t)
    idx = [(i, j) for j in axes(t, 2) for i in j:size(t, 1)]
    Threads.@threads for k in eachindex(idx)
        i, j = idx[k]
        c[i, j] = copy(t[i, j])
    end
    return c
end

# Relative residual of A x = b solved with the computed factor L:
#   ||A x - b||_inf / (||A||_inf ||x||_inf + ||b||_inf), O(n^2), so it is affordable at any size.
function check_cholesky(A, L)
    nt = size(A, 1); nb = size(A[1, 1], 1)
    b = [rand(MersenneTwister(7 + i), nb) for i in 1:nt]
    y = [copy(bi) for bi in b]
    for i in 1:nt                                    # L y = b
        for j in 1:i-1
            BLAS.gemv!('N', -1.0, L[i, j], y[j], 1.0, y[i])
        end
        BLAS.trsv!('L', 'N', 'N', L[i, i], y[i])
    end
    for i in nt:-1:1                                 # L' x = y
        for j in i+1:nt
            BLAS.gemv!('T', -1.0, L[j, i], y[j], 1.0, y[i])
        end
        BLAS.trsv!('L', 'T', 'N', L[i, i], y[i])
    end
    x = y
    r = [-copy(bi) for bi in b]                      # r = A x - b with A symmetric, lower tiles
    for j in 1:nt, i in j:nt
        if i == j
            BLAS.symv!('L', 1.0, A[i, i], x[i], 1.0, r[i])
        else
            BLAS.gemv!('N', 1.0, A[i, j], x[j], 1.0, r[i])
            BLAS.gemv!('T', 1.0, A[i, j], x[i], 1.0, r[j])
        end
    end
    rowsum = zeros(nt * nb)
    for j in 1:nt, i in j:nt
        rowsum[(i-1)*nb+1:i*nb] .+= vec(sum(abs, A[i, j]; dims = 2))
        i == j || (rowsum[(j-1)*nb+1:j*nb] .+= vec(sum(abs, A[i, j]; dims = 1)))
    end
    nA = maximum(rowsum)
    nx = maximum(maximum(abs, xi) for xi in x); nb_ = maximum(maximum(abs, bi) for bi in b)
    return maximum(maximum(abs, ri) for ri in r) / (nA * nx + nb_)
end

# CPU kernels (lower Cholesky, right-looking)
potrf!(a::Matrix{Float64}) = (LAPACK.potrf!('L', a); nothing)
trsm!(b::Matrix{Float64}, l::Matrix{Float64}) = (BLAS.trsm!('R', 'L', 'T', 'N', 1.0, l, b); nothing)
syrk!(c::Matrix{Float64}, a::Matrix{Float64}) = (BLAS.syrk!('L', 'N', -1.0, a, 1.0, c); nothing)
gemm!(c::Matrix{Float64}, a::Matrix{Float64}, b::Matrix{Float64}) =
    (BLAS.gemm!('N', 'T', -1.0, a, b, 1.0, c); nothing)
# plain product kernel for the GEMM benchmark: C += A * B
gemm_nn!(c::Matrix{Float64}, a::Matrix{Float64}, b::Matrix{Float64}) =
    (BLAS.gemm!('N', 'N', 1.0, a, b, 1.0, c); nothing)

ntasks_cholesky(nt) = nt + nt * (nt - 1) ÷ 2 * 2 + (nt - 2) * (nt - 1) * nt ÷ 6

# One line per measurement, parsed by the report scripts.
function report(; system, kernel, device, threads, gpus, n, nb, seconds, check, extra = "")
    flops = kernel == "potrf" ? n^3 / 3 : 2.0 * n^3
    @printf("BENCH system=%s kernel=%s device=%s threads=%d gpus=%d n=%d nb=%d seconds=%.5f gflops=%.1f check=%.2e %s\n",
            system, kernel, device, threads, gpus, n, nb, seconds, flops / seconds / 1e9, check, extra)
    flush(stdout)
end
