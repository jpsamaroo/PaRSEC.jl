using PaRSEC
using Test
using LinearAlgebra
using Random

const NTHREADS = parse(Int, get(ENV, "PARSEC_TEST_THREADS", "4"))

const CUDA_SETTING_BEFORE = get(ENV, "PARSEC_MCA_device_cuda_enabled", nothing)

# One PaRSEC context serves the whole CPU suite. GPUs are disabled here so that the CPU
# tests behave the same with a CUDA-enabled PaRSEC library; test/cuda.jl covers GPUs.
const ctx = PaRSEC.init(nthreads = NTHREADS, gpus = 0)

include("cpu.jl")

PaRSEC.finalize(ctx)

@testset "finalize" begin
    # settings passed to PaRSEC through the environment do not outlive the context
    @test get(ENV, "PARSEC_MCA_device_cuda_enabled", nothing) == CUDA_SETTING_BEFORE
    @test !isopen(ctx)
    @test PaRSEC.finalize(ctx) === nothing          # idempotent
    @test_throws ArgumentError PaRSEC.Taskpool(ctx)
    @test occursin("finalized", sprint(show, ctx))
    # the PaRSEC library cannot be started twice in one process; this must be an
    # error, not a crash
    @test_throws ErrorException PaRSEC.init(nthreads = 2)
end

if get(ENV, "PARSEC_TEST_MPI", "true") == "true"
    include("mpi.jl")
end

if get(ENV, "PARSEC_TEST_CUDA", "auto") != "false"
    include("cuda_launcher.jl")
end
