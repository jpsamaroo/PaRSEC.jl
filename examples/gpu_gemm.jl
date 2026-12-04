# Tiled matrix product on a GPU through CUBLAS.
#   julia --project examples/gpu_gemm.jl [tiles] [tile size]
using PaRSEC, CUDA, LinearAlgebra

nt = length(ARGS) >= 1 ? parse(Int, ARGS[1]) : 4
nb = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : 1024

A = [rand(nb, nb) for _ in 1:nt, _ in 1:nt]
B = [rand(nb, nb) for _ in 1:nt, _ in 1:nt]
C = [zeros(nb, nb) for _ in 1:nt, _ in 1:nt]

gemm!(c, a, b) = (mul!(c, a, b, 1.0, 1.0); nothing)     # c, a, b are CuArrays here

PaRSEC.init(nthreads = 4, mca = ("device_cuda_memory_use" => 50,)) do ctx
    PaRSEC.ngpus(ctx) > 0 || error("PaRSEC found no CUDA device")
    t = @elapsed PaRSEC.taskpool(ctx) do tp
        for i in 1:nt, j in 1:nt, k in 1:nt
            PaRSEC.@spawn tp device = :cuda gemm!(INOUT(C[i, j]), IN(A[i, k]), IN(B[k, j]))
        end
    end
    full(M) = reduce(vcat, [reduce(hcat, M[i, :]) for i in 1:nt])
    println("n = $(nt * nb): $(round(t, digits = 3)) s (includes kernel compilation), ",
            "error = ", norm(full(C) - full(A) * full(B)) / norm(full(C)))
end
