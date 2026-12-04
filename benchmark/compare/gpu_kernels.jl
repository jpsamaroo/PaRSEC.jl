# GPU versions of the Cholesky and GEMM kernels, used by both Julia systems.
#
# BENCH_KERNELS selects how they call cuBLAS and cuSOLVER:
#
#   lean (default)  cuBLAS in host pointer mode with the scalars passed from the host, and
#                   cusolverDnDpotrf with a workspace and status word from the stream-ordered
#                   pool. Nothing is copied or synchronized besides the kernels themselves,
#                   which is how DPLASMA's CUDA task bodies call the libraries.
#   cudajl          CUDA.jl's wrappers (CUBLAS.gemm! etc.). They run cuBLAS in device pointer
#                   mode, so each call uploads its scalars (an 8-byte copy), and
#                   CUSOLVER.potrf! reads the status word back, which blocks the calling
#                   thread until the stream is done.
#   devscalars      CUDA.jl's wrappers with the scalars kept in GPU memory, shared by every
#                   stream of a GPU (the campaign's setting). CUDA.jl synchronizes from the
#                   host whenever such shared memory moves to another stream.
using CUDA
using Libdl: Libdl
const _CUBLAS = CUDA.CUBLAS
const _CUSOLVER = CUDA.CUSOLVER
const KERNELS = get(ENV, "BENCH_KERNELS", get(ENV, "BENCH_DEVICE_SCALARS", "0") == "1" ? "devscalars" : "lean")
KERNELS in ("lean", "cudajl", "devscalars") || error("BENCH_KERNELS must be lean, cudajl or devscalars")

# ─── CUDA.jl's wrappers ──────────────────────────────────────────────────────
const _consts = Dict{Int, Tuple{Any, Any}}()
const _consts_lock = Threads.SpinLock()
function scalars()
    KERNELS == "devscalars" || return (1.0, -1.0)
    d = CUDA.deviceid(CUDA.device())
    lock(_consts_lock)
    try
        return get!(_consts, d) do
            one, mone = CuRef{Float64}(1.0), CuRef{Float64}(-1.0)
            CUDA.synchronize()
            (one, mone)
        end
    finally
        unlock(_consts_lock)
    end
end
jl_potrf!(a) = (_CUSOLVER.potrf!('L', a); nothing)
jl_trsm!(b, l) = (_CUBLAS.trsm!('R', 'L', 'T', 'N', scalars()[1], l, b); nothing)
jl_syrk!(c, a) = ((o, m) = scalars(); _CUBLAS.syrk!('L', 'N', m, a, o, c); nothing)
jl_gemm!(c, a, b, tb) = ((o, m) = scalars(); _CUBLAS.gemm!('N', tb, tb == 'T' ? m : o, a, b, o, c); nothing)

# ─── lean calls ──────────────────────────────────────────────────────────────
const _sym = Dict{Symbol, Ptr{Cvoid}}()
const _sym_lock = Threads.SpinLock()
function sym(lib, name::Symbol)
    lock(_sym_lock)
    try
        return get!(() -> Libdl.dlsym(Libdl.dlopen(lib), name), _sym, name)
    finally
        unlock(_sym_lock)
    end
end
check(status, what) = status == 0 || error("$what failed with status $status")

const OP_N, OP_T = Cint(0), Cint(1)
const LOWER, RIGHT, NONUNIT = Cint(0), Cint(1), Cint(0)

# cuBLAS in host pointer mode for one call; CUDA.jl's handles are otherwise in device mode
function host_mode(f, h)
    _CUBLAS.cublasSetPointerMode_v2(h, _CUBLAS.CUBLAS_POINTER_MODE_HOST)
    try
        f()
    finally
        _CUBLAS.cublasSetPointerMode_v2(h, _CUBLAS.CUBLAS_POINTER_MODE_DEVICE)
    end
end

function lean_gemm!(c::CuMatrix{Float64}, a::CuMatrix{Float64}, b::CuMatrix{Float64}, tb::Char, alpha::Float64)
    h = _CUBLAS.handle()
    m, n = size(c); k = size(a, 2)
    host_mode(h) do
        check(ccall(sym(_CUBLAS.libcublas, :cublasDgemm_v2), Cint,
                    (_CUBLAS.cublasHandle_t, Cint, Cint, Cint, Cint, Cint, Ref{Cdouble}, CuPtr{Cdouble}, Cint,
                     CuPtr{Cdouble}, Cint, Ref{Cdouble}, CuPtr{Cdouble}, Cint),
                    h, OP_N, tb == 'T' ? OP_T : OP_N, m, n, k, alpha, a, stride(a, 2), b, stride(b, 2),
                    1.0, c, stride(c, 2)), "cublasDgemm")
    end
    return nothing
end

function lean_syrk!(c::CuMatrix{Float64}, a::CuMatrix{Float64})
    h = _CUBLAS.handle()
    host_mode(h) do
        check(ccall(sym(_CUBLAS.libcublas, :cublasDsyrk_v2), Cint,
                    (_CUBLAS.cublasHandle_t, Cint, Cint, Cint, Cint, Ref{Cdouble}, CuPtr{Cdouble}, Cint,
                     Ref{Cdouble}, CuPtr{Cdouble}, Cint),
                    h, LOWER, OP_N, size(c, 1), size(a, 2), -1.0, a, stride(a, 2), 1.0, c, stride(c, 2)),
              "cublasDsyrk")
    end
    return nothing
end

function lean_trsm!(b::CuMatrix{Float64}, l::CuMatrix{Float64})
    h = _CUBLAS.handle()
    host_mode(h) do
        check(ccall(sym(_CUBLAS.libcublas, :cublasDtrsm_v2), Cint,
                    (_CUBLAS.cublasHandle_t, Cint, Cint, Cint, Cint, Cint, Cint, Ref{Cdouble}, CuPtr{Cdouble},
                     Cint, CuPtr{Cdouble}, Cint),
                    h, RIGHT, LOWER, OP_T, NONUNIT, size(b, 1), size(b, 2), 1.0, l, stride(l, 2), b, stride(b, 2)),
              "cublasDtrsm")
    end
    return nothing
end

# The status word is not read: a failed factorization shows in the residual check.
function lean_potrf!(a::CuMatrix{Float64})
    dh = _CUSOLVER.dense_handle()
    n = size(a, 1)
    lwork = Ref{Cint}(0)
    _CUSOLVER.cusolverDnDpotrf_bufferSize(dh, 'L', n, a, stride(a, 2), lwork)
    work = CuVector{Float64}(undef, max(Int(lwork[]), 1))
    info = CuVector{Cint}(undef, 1)
    _CUSOLVER.cusolverDnDpotrf(dh, 'L', n, a, stride(a, 2), work, lwork[], info)
    CUDA.unsafe_free!(work); CUDA.unsafe_free!(info)
    return nothing
end

# ─── the kernels the drivers call ────────────────────────────────────────────
const LEAN = KERNELS == "lean"
potrf!(a::CuMatrix{Float64}) = LEAN ? lean_potrf!(a) : jl_potrf!(a)
trsm!(b::CuMatrix{Float64}, l::CuMatrix{Float64}) = LEAN ? lean_trsm!(b, l) : jl_trsm!(b, l)
syrk!(c::CuMatrix{Float64}, a::CuMatrix{Float64}) = LEAN ? lean_syrk!(c, a) : jl_syrk!(c, a)
gemm!(c::CuMatrix{Float64}, a::CuMatrix{Float64}, b::CuMatrix{Float64}) =
    LEAN ? lean_gemm!(c, a, b, 'T', -1.0) : jl_gemm!(c, a, b, 'T')
gemm_nn!(c::CuMatrix{Float64}, a::CuMatrix{Float64}, b::CuMatrix{Float64}) =
    LEAN ? lean_gemm!(c, a, b, 'N', 1.0) : jl_gemm!(c, a, b, 'N')
