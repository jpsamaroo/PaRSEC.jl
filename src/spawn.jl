# Task insertion.

_device_mask(device::Symbol) =
    device === :cpu  ? DEV_CPU  :
    device === :cuda ? DEV_CUDA :
    throw(ArgumentError("unknown device $(repr(device)); supported devices are :cpu and :cuda"))

@inline _store(a::Access) = Tracked(a.val)
@inline _store(x) = x

"""
    PaRSEC.spawn(tp, f, args...; name = string(f), device = :cpu, priority = 0)

Insert the task `f(args...)` into the taskpool `tp`. This is the function behind
[`PaRSEC.@spawn`](@ref).

Arguments wrapped in [`IN`](@ref), [`OUT`](@ref) or [`INOUT`](@ref) are tracked: PaRSEC
orders this task against every other task that uses the same array, and the body receives
the array (on a GPU, a device array with the same shape and element type). All other
arguments are passed through unchanged. The return value of `f` is discarded; results go
into `OUT`/`INOUT` arguments.

- `name`: label of the task class in PaRSEC traces and error messages.
- `device`: `:cpu`, or `:cuda` to run the body on a GPU (needs CUDA.jl loaded and a
  PaRSEC library built with CUDA).
- `priority`: PaRSEC scheduling priority; larger runs earlier among ready tasks.

Task bodies run on PaRSEC worker threads. They must not insert tasks, and anything they
share outside their tracked arguments needs its own synchronisation.
"""
function spawn(tp::Taskpool, f::F, args::Vararg{Any, M};
               name::AbstractString = _default_name(f), device::Symbol = :cpu,
               priority::Integer = 0) where {F, M}
    _check_open(tp)
    devmask = _device_mask(device)
    if devmask == DEV_CUDA
        _gpu_backend[] === nothing && error(
            "device = :cuda needs CUDA.jl: run `using CUDA` before inserting GPU tasks")
        ngpus(tp.ctx) > 0 || error(
            "device = :cuda was requested but PaRSEC has no CUDA device " *
            "(library built without CUDA, no visible GPU, or device_cuda_enabled = 0)")
    end

    accesses = _accesses(args...)
    N = length(accesses)
    N <= MAX_FLOWS || throw(ArgumentError(
        "a task can have at most $MAX_FLOWS tracked arguments, got $N"))
    devmask == DEV_CUDA && foreach(_check_gpu_trackable, accesses)
    data = map(a -> _datum!(tp, a.val), accesses)
    modes = map(a -> a.mode, accesses)
    _check_distinct(data)
    _check_placement(tp, data, devmask)
    thunk = Thunk(f, map(_store, args))
    flags = devmask == DEV_CUDA ? map((d, a) -> d.flags | a.extra, data, accesses) : map(d -> d.flags, data)
    _insert!(tp, String(name), thunk, data, modes, devmask, Cint(priority), flags)
    return nothing
end

# PaRSEC DTD stops the inserting thread when too many tasks are pending and makes it
# execute tasks until the backlog is below `parsec_dtd_threshold_size`. That loop runs
# in C and would starve Julia's event loop (see `_progress_until`), so the same
# throttling is done here first, from Julia, just below that limit.
#
# The wait only lasts until the workers have run a few hundred tasks, which takes them
# milliseconds or less. It resumes inserting as soon as that many have run, and it never
# sleeps for a whole millisecond (as `_progress_until` does when idle): with small tasks
# the workers would run out of work before this thread inserted again.
function _throttle(tp::Taskpool)
    threshold = Int(unsafe_load(_dtd_threshold_ptr[]))
    high = max(threshold - max(threshold ÷ 32, 16), 1)
    _pending_tasks(tp) > high || return nothing
    low = max(high - max(threshold ÷ 8, 32), 1)
    misses = 0
    while _pending_tasks(tp) > low
        ran = ccall((:parsec_taskpool_test, L.libparsec), Cint, (Ptr{Cvoid},), tp.ptr)
        ran < 0 && error("parsec_taskpool_test failed with code $ran")
        if ran > 0
            misses = 0
        elseif (misses += 1) > 1000
            Libc.systemsleep(2e-6)
        end
        yield()
    end
    return nothing
end

# Insert one task. `data`, `modes` and `flags` describe its tracked arguments in order.
function _insert!(tp::Taskpool, name::String, thunk, data::NTuple{N, Datum},
                  modes::NTuple{N, UInt8}, devmask::Cint, priority::Cint,
                  flags::NTuple{N, Cint}) where {N}
    if devmask == DEV_CUDA
        for i in 1:N
            data[i].gpu_used = true
            _pin!(tp.ctx, data[i])
            # without PUSHOUT the newest version stays on the device after a write;
            # with it (INOUT(x; writeback = true)) the task copies it back to the host
            modes[i] != MODE_IN && (data[i].gpu_dirty = (flags[i] & OP_PUSHOUT) == 0)
        end
    else
        # a CPU task reads and writes host memory: bring back anything newer on a GPU
        for d in data
            d.gpu_dirty && _sync_to_host!(tp, d)
        end
    end

    tc = _task_class!(tp, name, modes, devmask)
    tiles = map(d -> _tile!(tp, d), data)
    _throttle(tp)

    # With several ranks every rank inserts every task, and PaRSEC runs it on the rank
    # that owns the data of the affinity argument. Elsewhere the task only exists so
    # that PaRSEC knows which data to send: no body is kept for it.
    aff = _affinity_index(modes)
    if aff != 0 && data[aff].owner != myrank(tp.ctx)
        for i in 1:N
            # a remote writer still starts a new generation of readers
            modes[i] != MODE_IN && data[i].readers[] > 0 && (data[i].readers = Counter(0))
        end
        _insert_task(Ptr{Cvoid}(tp.ptr), tc, priority, devmask, UInt64(0), flags, tiles)
        tp.ninserted += 1
        return nothing
    end

    # Reader bookkeeping (see `Datum.readers`): a reader holds the current count of its
    # data until it has run; a writer waits for the readers inserted before it and
    # starts a new count for the readers that follow.
    waits = _no_counters
    releases = _no_counters
    for i in 1:N
        d = data[i]
        if modes[i] == MODE_IN
            releases === _no_counters && (releases = sizehint!(Counter[], N))
            Threads.atomic_add!(d.readers, 1)
            push!(releases, d.readers)
        elseif d.readers[] > 0
            waits === _no_counters && (waits = sizehint!(Counter[], N))
            push!(waits, d.readers)
            d.readers = Counter(0)
        end
    end

    id = _register_invocation(Invocation(tp, name, thunk, waits, releases))
    try
        _insert_task(Ptr{Cvoid}(tp.ptr), tc, priority, devmask, id, flags, tiles)
    catch
        _drop_invocation(id)
        foreach(c -> Threads.atomic_sub!(c, 1), releases)
        rethrow()
    end
    tp.ninserted += 1
    return nothing
end

# The default task name, made once per function type rather than once per task.
function _default_name(f::F) where {F}
    name = _type_name(F)
    return name === nothing ? _runtime_name(f) : name
end
@generated function _type_name(::Type{F}) where {F}
    F <: Function ? (isdefined(F, :instance) ? string(nameof(F.instance)) : nothing) : string(nameof(F))
end
_runtime_name(f::Function) = string(nameof(f))
_runtime_name(f) = string(nameof(typeof(f)))

# the tracked arguments, in order, as a tuple
@inline _accesses() = ()
@inline _accesses(a::Access, rest...) = (a, _accesses(rest...)...)
@inline _accesses(_, rest...) = _accesses(rest...)

function _check_distinct(data::Tuple)
    for i in 1:length(data), j in i+1:length(data)
        data[i] === data[j] && throw(ArgumentError(
            "the same array is passed twice as tracked data to one task; " *
            "declare it once with the strongest access mode (INOUT)"))
    end
    return nothing
end

# Arrays passed directly belong to the rank that inserts the task, tiles of a
# TileCollection have one owner. Each rank would describe a task that mixes them
# differently to PaRSEC, so with several ranks a task tracks one kind or the other.
function _check_placement(tp::Taskpool, data::Tuple, devmask::Cint)
    any_tile = any(d -> d.dc != tp.dc, data)
    any_tile || return nothing
    devmask == DEV_CUDA && throw(ArgumentError(
        "GPU tasks on tiles of a TileCollection are not supported yet"))
    nranks(tp.ctx) > 1 && any(d -> d.dc == tp.dc, data) && throw(ArgumentError(
        "with several MPI ranks a task cannot track both tiles of a TileCollection and " *
        "plain arrays (which are local to each rank); put the arrays in a collection too"))
    return nothing
end

_check_gpu_trackable(a::Access{<:Array}) = nothing
_check_gpu_trackable(a::Access) = throw(ArgumentError(
    "GPU tasks can only track Arrays, got $(typeof(a.val))"))

"""
    PaRSEC.@spawn tp [name] [option = value ...] f(args...)

Insert the task `f(args...)` into the taskpool `tp`.

```julia
PaRSEC.@spawn tp axpy!(INOUT(y), IN(x), 2.0)
PaRSEC.@spawn tp "update" priority = 5 gemm!(INOUT(C), IN(A), IN(B))
PaRSEC.@spawn tp device = :cuda gemm!(INOUT(C), IN(A), IN(B))
```

`name` is an optional string label. The options are those of [`PaRSEC.spawn`](@ref):
`name`, `device` and `priority`.
"""
macro spawn(tp, rest...)
    isempty(rest) && throw(ArgumentError("@spawn needs a call expression: @spawn tp f(args...)"))
    call = rest[end]
    Meta.isexpr(call, :call) ||
        throw(ArgumentError("@spawn expects a call f(args...) as its last argument, got: $call"))
    any(a -> Meta.isexpr(a, :parameters) || Meta.isexpr(a, :kw), call.args[2:end]) &&
        throw(ArgumentError("@spawn does not support keyword arguments in the task call; " *
                            "wrap the call in a function that takes positional arguments"))
    kwargs = Expr[]
    for opt in rest[1:end-1]
        if Meta.isexpr(opt, :(=)) && opt.args[1] isa Symbol
            opt.args[1] in (:name, :device, :priority) ||
                throw(ArgumentError("unknown @spawn option `$(opt.args[1])`"))
            push!(kwargs, Expr(:kw, opt.args[1], esc(opt.args[2])))
        else
            push!(kwargs, Expr(:kw, :name, esc(opt)))
        end
    end
    f = esc(call.args[1])
    args = map(esc, call.args[2:end])
    return :(spawn($(esc(tp)), $f, $(args...); $(kwargs...)))
end
