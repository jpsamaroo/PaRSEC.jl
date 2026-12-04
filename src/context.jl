# PaRSEC context lifecycle.

"""
    PaRSEC.Context

Handle to an initialized PaRSEC runtime. Create one with [`PaRSEC.init`](@ref) and release
it with [`PaRSEC.finalize`](@ref). A process can create one context in its lifetime: the
PaRSEC library does not support being initialized again after it was finalized.

PaRSEC designates the thread that calls `init` as its master thread. Every later call that
takes the context or one of its taskpools must come from that same thread.
"""
mutable struct Context
    ptr::Ptr{L.parsec_context_t}
    owner::Int                 # Julia thread id of the PaRSEC master thread
    active::Bool               # between parsec_context_start and parsec_context_wait
    open::Vector{Any}          # taskpools that accept tasks
    closed::Vector{Any}        # taskpools waiting for teardown (see `close`)
    nthreads::Int
    saved_env::Dict{String, Union{Nothing, String}}   # PARSEC_MCA_* values to restore
    collections::Vector{Any}   # open TileCollections
    pinned::Dict{Ptr{Cvoid}, Any}   # memory page-locked with `pin`: address => (handle, object)
    autopin::Bool              # page-lock arrays for a taskpool when a GPU task first uses them
end

const _context = Ref{Union{Nothing, Context}}(nothing)
const _finalized = Ref(false)      # PaRSEC cannot be started again after parsec_fini

Base.unsafe_convert(::Type{Ptr{L.parsec_context_t}}, ctx::Context) = ctx.ptr
Base.isopen(ctx::Context) = ctx.ptr != C_NULL

function Base.show(io::IO, ctx::Context)
    if isopen(ctx)
        print(io, "PaRSEC.Context(", ctx.nthreads, " threads, ", ngpus(ctx), " GPUs, ",
              length(ctx.open), " open taskpools)")
    else
        print(io, "PaRSEC.Context(finalized)")
    end
end

function _check_owner(ctx::Context)
    isopen(ctx) || throw(ArgumentError("this PaRSEC context has been finalized"))
    Threads.threadid() == ctx.owner ||
        error("PaRSEC must be driven from the thread that called PaRSEC.init " *
              "(Julia thread $(ctx.owner)); this is thread $(Threads.threadid()). " *
              "Inserting tasks from inside a task body or from Threads.@spawn is not supported.")
    return nothing
end

"""
    PaRSEC.init(; nthreads = nothing, gpus = 1, pin = false, mca = (), args = String[]) -> Context
    PaRSEC.init(f; kwargs...)

Start the PaRSEC runtime.

- `nthreads`: number of PaRSEC worker threads, including the calling thread. `nothing`
  lets PaRSEC use every core of the process binding.
- `gpus`: how many CUDA devices PaRSEC may use: an integer (default `1`; `0` disables
  GPUs) or `:all`. More than one GPU is opt-in because PaRSEC 4.0.2411 can give a task
  stale data when it reads, on one GPU, an array that another GPU has written since this
  GPU last cached it. Several GPUs are safe when every array is always used on the same
  device, for example independent chains of tasks.
- `pin`: page-lock every array a GPU task uses, from its first GPU task to the release of
  its taskpool (default `false`). Page-locked memory makes PaRSEC's copies asynchronous,
  but registering it holds up every GPU while it runs and costs more with each GPU (on
  A100s, about 4 ms per 32 MB with one GPU and 16 ms with eight). Copies from pageable
  memory are made by each GPU's own thread, and are faster end to end on 1 to 8 A100s.
  Arrays used in many taskpools are best page-locked once with [`PaRSEC.pin`](@ref).
- `mca`: PaRSEC MCA parameters as `name => value` pairs, for example
  `mca = ("device_cuda_memory_use" => 50,)`. They are passed through the environment
  (`PARSEC_MCA_<name>`), which is restored by `finalize`; processes started while the
  context is alive inherit them.
- `args`: extra command-line arguments handed to `parsec_init`.
MPI is initialized with `MPI.THREAD_MULTIPLE` if the program has not done so.

The second form calls `f(ctx)` and finalizes the runtime afterwards, also when `f` throws.
"""
function init(; nthreads::Union{Nothing, Integer} = nothing, gpus::Union{Integer, Symbol} = 1,
              pin::Bool = false, mca = (), args::AbstractVector{<:AbstractString} = String[])
    (gpus === :all || (gpus isa Integer && gpus >= 0)) || throw(ArgumentError(
        "gpus must be a non-negative integer or :all, got $(repr(gpus))"))
    _context[] === nothing ||
        error("PaRSEC is already initialized; use the existing context")
    _finalized[] && error(
        "PaRSEC was finalized in this process and cannot be initialized again " *
        "(a limitation of the PaRSEC library); keep one context for the whole program")
    MPI.Finalized() && error("MPI has been finalized; PaRSEC cannot be initialized any more")
    MPI.Initialized() || MPI.Init(threadlevel = :multiple)

    params = _mca_pairs(mca)
    if !haskey(params, "device_cuda_enabled") && !haskey(params, "device_cuda_mask") &&
       !haskey(ENV, "PARSEC_MCA_device_cuda_enabled") && !haskey(ENV, "PARSEC_MCA_device_cuda_mask")
        params["device_cuda_enabled"] = gpus === :all ? -1 : Int(gpus)
    end
    # PaRSEC reads some parameters lazily (the DTD ones at the first taskpool), so the
    # variables stay set while the context lives and are restored by `finalize`.
    saved_env = Dict{String, Union{Nothing, String}}()
    for (name, value) in params
        key = "PARSEC_MCA_" * name
        saved_env[key] = get(ENV, key, nothing)
        ENV[key] = string(value)
    end

    argv_strings = String["julia"; String.(args)]
    argv = Ptr{Cchar}[Base.unsafe_convert(Ptr{Cchar}, s) for s in argv_strings]
    push!(argv, C_NULL)
    argc = Ref{Cint}(length(argv_strings))
    argv_ref = Ref{Ptr{Ptr{Cchar}}}(pointer(argv))
    ncores = nthreads === nothing ? Cint(-1) : Cint(nthreads)
    nthreads === nothing || nthreads >= 1 ||
        throw(ArgumentError("nthreads must be at least 1, got $nthreads"))

    ptr = GC.@preserve argv_strings argv L.parsec_init(ncores, argc, argv_ref)
    ptr == C_NULL && error("parsec_init failed")

    ctx = Context(ptr, Threads.threadid(), false, Any[], Any[], _nb_cores(ptr), saved_env, Any[],
                  Dict{Ptr{Cvoid}, Any}(), false)
    ctx.autopin = pin
    _context[] = ctx
    return ctx
end

function init(f::Function; kwargs...)
    ctx = init(; kwargs...)
    try
        return f(ctx)
    finally
        finalize(ctx)
    end
end

_mca_pairs(mca::NamedTuple) = Dict{String, Any}(String(k) => v for (k, v) in pairs(mca))
_mca_pairs(mca::AbstractDict) = Dict{String, Any}(String(k) => v for (k, v) in mca)
_mca_pairs(mca) = Dict{String, Any}(String(first(p)) => last(p) for p in mca)

# Total number of PaRSEC execution streams (worker threads, master included).
function _nb_cores(ptr::Ptr{L.parsec_context_t})
    base = Ptr{UInt8}(ptr)
    nvp = Int(unsafe_load(Ptr{Int32}(base + _offsetof(L.parsec_context_t, :nb_vp))))
    vps = Ptr{Ptr{UInt8}}(base + _offsetof(L.parsec_context_t, :virtual_processes))
    total = 0
    for i in 1:nvp
        vp = unsafe_load(vps, i)
        total += Int(unsafe_load(Ptr{Int32}(vp + _offsetof(L.parsec_vp_t, :nb_cores))))
    end
    return total
end

"""
    PaRSEC.nranks(ctx) -> Int

Number of MPI processes PaRSEC runs on.
"""
nranks(ctx::Context) =
    Int(unsafe_load(Ptr{Int32}(Ptr{UInt8}(ctx.ptr) + _offsetof(L.parsec_context_t, :nb_nodes))))

"""
    PaRSEC.myrank(ctx) -> Int

Rank of this process (0-based, as in MPI).
"""
myrank(ctx::Context) =
    Int(unsafe_load(Ptr{Int32}(Ptr{UInt8}(ctx.ptr) + _offsetof(L.parsec_context_t, :my_rank))))

"""
    PaRSEC.ngpus(ctx) -> Int

Number of CUDA devices PaRSEC has enabled. It is 0 when the PaRSEC library was built
without CUDA, when no device is visible, or when `device_cuda_enabled` is 0.
"""
ngpus(ctx::Context) = isopen(ctx) ? length(_gpu_device_indices()) : 0

# PaRSEC device indices of the CUDA devices, in PaRSEC's order (device 0 is the CPU)
function _gpu_device_indices()
    out = Int[]
    type_off = _offsetof(L.parsec_device_module_t, :type)
    for i in 0:Int(unsafe_load(_nb_devices_ptr[])) - 1
        dev = L.parsec_mca_device_get(UInt32(i))
        dev == C_NULL && continue
        type = unsafe_load(Ptr{UInt8}(Ptr{UInt8}(dev) + type_off))
        (Cint(type) & DEV_CUDA) != 0 && push!(out, i)
    end
    return out
end

# Start the scheduler if it is parked.
function _activate!(ctx::Context)
    if !ctx.active
        rc = L.parsec_context_start(ctx.ptr)
        rc == 0 || error("parsec_context_start failed with code $rc")
        ctx.active = true
    end
    return nothing
end

# Park the worker threads. PaRSEC completes every attached taskpool here.
function _park!(ctx::Context)
    if ctx.active
        state = _gc_safe_enter()
        rc = ccall((:parsec_context_wait, L.libparsec), Cint, (Ptr{L.parsec_context_t},), ctx.ptr)
        _gc_safe_leave(state)
        ctx.active = false
        rc == 0 || error("parsec_context_wait failed with code $rc")
    end
    return nothing
end

"""
    PaRSEC.finalize(ctx)

Shut the PaRSEC runtime down. Every taskpool of the context must be closed first.
MPI is left initialized (MPI.jl finalizes it when Julia exits).
"""
function finalize(ctx::Context)
    isopen(ctx) || return nothing
    _check_owner(ctx)
    isempty(ctx.open) ||
        error("cannot finalize PaRSEC: $(length(ctx.open)) taskpool(s) are still open")
    _park!(ctx)
    _teardown_closed!(ctx)
    foreach(close, copy(ctx.collections))
    _unpin_all!(ctx)
    _gpu_finalize_hooks[] === nothing || _gpu_finalize_hooks[]()
    ref = Ref(ctx.ptr)
    state = _gc_safe_enter()
    ccall((:parsec_fini, L.libparsec), Cint, (Ptr{Ptr{L.parsec_context_t}},), ref)
    _gc_safe_leave(state)
    ctx.ptr = C_NULL
    _context[] = nothing
    _finalized[] = true
    for (key, value) in ctx.saved_env
        value === nothing ? delete!(ENV, key) : (ENV[key] = value)
    end
    empty!(ctx.saved_env)
    return nothing
end
