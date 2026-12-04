"""
    PaRSEC

Julia interface to the [PaRSEC](https://github.com/ICLDisco/parsec) task-based runtime.

The high-level API inserts Julia functions as tasks through PaRSEC's Dynamic Task Discovery
(DTD) interface. PaRSEC orders the tasks from the access mode declared for each array
argument (`IN`, `OUT`, `INOUT`) and runs them on its own worker threads, or on a GPU when
CUDA.jl is loaded.

```julia
using PaRSEC

PaRSEC.init(nthreads = 4) do ctx
    x = rand(1000); y = zeros(1000)
    PaRSEC.taskpool(ctx) do tp
        PaRSEC.@spawn tp copyto!(OUT(y), IN(x))
        PaRSEC.@spawn tp scale!(INOUT(y), 2.0)
    end                      # returns once every task has run
end
```

The raw C API is available as `PaRSEC.LibPaRSEC`.
"""
module PaRSEC

# MPI.jl must be loaded before PaRSEC_jll. Loading libparsec loads the MPI library, and
# with Open MPI its UCX transport installs a SIGSEGV handler when it is loaded. Julia uses
# SIGSEGV for its GC safepoints, so that handler would kill the process; MPI.jl turns it
# off through the environment, which only works if it runs first.
using MPI: MPI
import PaRSEC_jll
using Libdl: Libdl

# The low-level bindings are generated per PaRSEC major.minor, because the layout of the
# runtime's structs changes between them (gen/README.md). Include the file that matches
# the library PaRSEC_jll provides; `__init__` checks that the library loaded at run time
# is still that version.
function _library_version(path::AbstractString)
    handle = Libdl.dlopen(path)
    major = Ref{Cint}(0); minor = Ref{Cint}(0); release = Ref{Cint}(0)
    ccall(Libdl.dlsym(handle, :parsec_version), Cint, (Ptr{Cint}, Ptr{Cint}, Ptr{Cint}),
          major, minor, release)
    return VersionNumber(major[], minor[], release[])
end

const _bindings_dir = joinpath(@__DIR__, "bindings")
const _bindings_file = let v = _library_version(PaRSEC_jll.libparsec_path)
    file = joinpath(_bindings_dir, "LibPaRSEC_$(v.major).$(v.minor).jl")
    isfile(file) || error(
        "PaRSEC.jl has no bindings for PaRSEC $v. Available: " *
        join(sort(filter(endswith(".jl"), readdir(_bindings_dir))), ", ") *
        ". Generate them from the headers of that version with gen/generator.jl.")
    file
end
include(_bindings_file)

export IN, OUT, INOUT, VAL

include("runtime.jl")
include("context.jl")
include("data.jl")
include("profile.jl")
include("taskpool.jl")
include("collection.jl")
include("hooks.jl")
include("spawn.jl")
include("tiles.jl")

function __init__()
    loaded = _library_version(PaRSEC_jll.libparsec_path)
    (loaded.major, loaded.minor) == (BINDINGS_VERSION.major, BINDINGS_VERSION.minor) || error(
        "PaRSEC.jl was precompiled with bindings for PaRSEC $(BINDINGS_VERSION.major)." *
        "$(BINDINGS_VERSION.minor), but the library now provided by PaRSEC_jll is $loaded. " *
        "Struct layouts differ between these versions; force a recompilation of PaRSEC.jl.")
    _init_runtime!()
    _init_dc_callbacks!()
    _init_hooks!()
    return nothing
end

end # module PaRSEC
