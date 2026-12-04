# The GPU tests need their own process: the CPU suite has already used (and finalized)
# the one PaRSEC context a process can have.
if Base.find_package("CUDA") === nothing
    get(ENV, "PARSEC_TEST_CUDA", "auto") == "true" &&
        error("GPU tests were required (PARSEC_TEST_CUDA=true) but CUDA.jl is not installed")
    println("GPU TESTS SKIPPED: CUDA.jl is not installed in the test environment")
else
    cmd = `$(Base.julia_cmd()) --project=$(Base.active_project()) $(joinpath(@__DIR__, "cuda.jl"))`
    @testset "GPU (separate process)" begin
        @test success(pipeline(cmd; stdout = stdout, stderr = stderr))
    end
end
