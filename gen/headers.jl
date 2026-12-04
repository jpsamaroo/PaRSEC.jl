# Where the headers are. Included by generator.jl and check_layout.jl, which must have
# imported PaRSEC_jll, MPI and Hwloc_jll. Each location can be overridden with an
# environment variable.

# PaRSEC: from the JLL, unless PARSEC_INCLUDE_DIR names another install.
const include_dir = normpath(get(ENV, "PARSEC_INCLUDE_DIR",
                                 joinpath(PaRSEC_jll.artifact_dir, "include")))
const parsec_dir = joinpath(include_dir, "parsec")
isfile(joinpath(parsec_dir, "parsec_config.h")) ||
    error("no PaRSEC headers in $include_dir (set PARSEC_INCLUDE_DIR)")

# MPI: next to the MPI library MPI.jl is configured for.
const mpi_include_dir = normpath(get(ENV, "MPI_INCLUDE_DIR",
                                     joinpath(dirname(dirname(MPI.API.libmpi)), "include")))
isfile(joinpath(mpi_include_dir, "mpi.h")) ||
    error("no mpi.h in $mpi_include_dir (set MPI_INCLUDE_DIR)")

# hwloc
const hwloc_include_dir = normpath(get(ENV, "HWLOC_INCLUDE_DIR",
                                       joinpath(Hwloc_jll.artifact_dir, "include")))
isfile(joinpath(hwloc_include_dir, "hwloc.h")) ||
    error("no hwloc.h in $hwloc_include_dir (set HWLOC_INCLUDE_DIR)")

# CUDA toolkit: needed when the PaRSEC install has the CUDA device headers, which include
# <cuda.h> and <cuda_runtime_api.h>.
const cuda_headers_dir = joinpath(parsec_dir, "mca", "device", "cuda")
const have_cuda_headers = isfile(joinpath(cuda_headers_dir, "device_cuda.h"))

function find_cuda_include_dir()
    candidates = String[]
    haskey(ENV, "CUDA_INCLUDE_DIR") && push!(candidates, ENV["CUDA_INCLUDE_DIR"])
    for var in ("CUDA_HOME", "CUDA_PATH", "CUDA_ROOT")
        haskey(ENV, var) && push!(candidates, joinpath(ENV[var], "include"))
    end
    nvcc = Sys.which("nvcc")
    nvcc === nothing || push!(candidates, joinpath(dirname(dirname(realpath(nvcc))), "include"))
    for dir in candidates
        isfile(joinpath(dir, "cuda.h")) && isfile(joinpath(dir, "cuda_runtime_api.h")) &&
            return normpath(realpath(dir))
    end
    error("""
        The PaRSEC install in $include_dir has CUDA device headers ($cuda_headers_dir),
        which include <cuda.h>, but no CUDA toolkit include directory was found.
        Set CUDA_INCLUDE_DIR to the directory that contains cuda.h, or CUDA_HOME to the
        toolkit root (tried: $(isempty(candidates) ? "nothing" : join(candidates, ", "))).""")
end

const cuda_include_dir = have_cuda_headers ? find_cuda_include_dir() : nothing

# PaRSEC major.minor of the headers. Struct layouts differ between minor versions, so
# there is one bindings file per major.minor: src/bindings/LibPaRSEC_<major>.<minor>.jl.
const headers_version = let config = read(joinpath(parsec_dir, "parsec_config.h"), String)
    number(name) = parse(Int, match(Regex("#define\\s+PARSEC_VERSION_" * name * "\\s+(\\d+)"), config)[1])
    (number("MAJOR"), number("MINOR"))
end
const bindings_path = normpath(get(ENV, "PARSEC_BINDINGS_OUTPUT",
    joinpath(@__DIR__, "..", "src", "bindings",
             "LibPaRSEC_$(headers_version[1]).$(headers_version[2]).jl")))

