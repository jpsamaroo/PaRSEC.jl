# Independent chains of GEMM tasks on GPUs: C[i] += A[i] * B[i], several times per tile.
#   julia --project benchmark/gemm_gpu.jl <gpus> [tile size=4096] [tiles per GPU=6] [repetitions=24]
using PaRSEC, CUDA, LinearAlgebra, Printf
ngpu = parse(Int, ARGS[1]); nb = length(ARGS) > 1 ? parse(Int, ARGS[2]) : 4096
per = length(ARGS) > 2 ? parse(Int, ARGS[3]) : 6; reps = length(ARGS) > 3 ? parse(Int, ARGS[4]) : 24
nt = per * ngpu
A = [rand(nb, nb) for _ in 1:nt]; B = [rand(nb, nb) for _ in 1:nt]; C = [zeros(nb, nb) for _ in 1:nt]
used = Dict{Int, Int}(); lk = Threads.SpinLock()
function gemm!(c, a, b)
    mul!(c, a, b, 1.0, 1.0)
    d = CUDA.deviceid(CUDA.device()); lock(lk); used[d] = get(used, d, 0) + 1; unlock(lk)
    nothing
end
flops = 2.0 * nb^3
# reference: the same number of products, straight through CUBLAS on one GPU, data already on the device
ref = let a = CuArray(A[1]), b = CuArray(B[1]), c = CUDA.zeros(Float64, nb, nb)
    CUDA.@sync for _ in 1:8; mul!(c, a, b, 1.0, 1.0); end        # warm up the device and CUBLAS
    t = @elapsed CUDA.@sync for _ in 1:32; mul!(c, a, b, 1.0, 1.0); end
    r = 32 * flops / t / 1e9
    CUDA.unsafe_free!(a); CUDA.unsafe_free!(b); CUDA.unsafe_free!(c); CUDA.reclaim()
    r
end
PaRSEC.init(nthreads = 2 * ngpu + 2, gpus = ngpu, mca = ("device_cuda_memory_use" => 70, "device_show_statistics" => 1)) do ctx
    w = [rand(8, 8) for _ in 1:3]
    PaRSEC.taskpool(ctx) do tp; PaRSEC.@spawn tp device = :cuda gemm!(INOUT(w[1]), IN(w[2]), IN(w[3])); end   # compile
    empty!(used)
    t = @elapsed PaRSEC.taskpool(ctx) do tp
        for r in 1:reps, i in 1:nt
            PaRSEC.@spawn tp device = :cuda gemm!(INOUT(C[i]), IN(A[i]), IN(B[i]))
        end
    end
    ok = C[1] ≈ reps .* (A[1] * B[1]) && C[end] ≈ reps .* (A[end] * B[end])
    @printf("RESULT gemm gpus=%d (PaRSEC sees %d) nb=%d tasks=%d wall=%.3f s  gflops=%.0f  raw_cublas_one_gpu=%.0f gflops  correct=%s  tasks_per_gpu=%s\n",
            ngpu, PaRSEC.ngpus(ctx), nb, reps * nt, t, reps * nt * flops / t / 1e9, ref, ok, sort(collect(used)))
end
