# DTD taskpools.

"""
    PaRSEC.TaskFailedError

Thrown by `wait(tp)`, `close(tp)` and [`PaRSEC.taskpool`](@ref) when a task body threw.
It carries the task name and the first exception with its backtrace. Tasks that had not
started when the failure happened are skipped.
"""
struct TaskFailedError <: Exception
    task::String
    exception::Any
    backtrace::Any
end

function Base.showerror(io::IO, err::TaskFailedError)
    print(io, "PaRSEC.TaskFailedError: task \"", err.task, "\" failed:\n  ")
    showerror(io, err.exception, err.backtrace)
end

# mirror of parsec_dtd_param_t with a plain integer `op`, so that flag
# combinations do not have to be valid members of the generated enum
struct _DTDParam
    op::Cint
    size::Clong
    profile_info::Ptr{Cchar}
end

"""
    PaRSEC.Taskpool

A set of tasks inserted with [`PaRSEC.@spawn`](@ref). Tasks start running as soon as they
are inserted. `wait(tp)` blocks until all inserted tasks have run and the results are in
the Julia arrays; the taskpool can be used again afterwards. `close(tp)` waits and
releases the taskpool.

[`PaRSEC.taskpool`](@ref) with a `do` block is the usual way to get one.
"""
mutable struct Taskpool
    ctx::Context
    ptr::Ptr{L.parsec_taskpool_t}
    dc::Ptr{Cvoid}
    data::Dict{Ptr{Cvoid}, Datum}
    bykey::Vector{Datum}
    classes::Dict{Tuple{String, UInt64, Cint}, Ptr{Cvoid}}   # see `_task_class!`
    class_names::Vector{Ptr{Cchar}}
    ngeneric::Int
    failed::Threads.Atomic{Bool}
    failure_lock::Threads.SpinLock
    failure::Union{Nothing, TaskFailedError}
    isopen::Bool
    ninserted::Int
    collections::Vector{Any}     # TileCollections used by tasks of this pool
end

Base.unsafe_convert(::Type{Ptr{L.parsec_taskpool_t}}, tp::Taskpool) = tp.ptr
Base.isopen(tp::Taskpool) = tp.isopen

function Base.show(io::IO, tp::Taskpool)
    print(io, "PaRSEC.Taskpool(", tp.isopen ? "open" : "closed", ", ", tp.ninserted,
          " tasks inserted, ", length(tp.bykey), " data)")
end

"""
    PaRSEC.Taskpool(ctx) -> Taskpool

Create a taskpool and attach it to the context. Prefer [`PaRSEC.taskpool`](@ref), which
also closes it.
"""
function Taskpool(ctx::Context)
    _check_owner(ctx)
    ptr = L.parsec_dtd_taskpool_new()
    ptr == C_NULL && error("parsec_dtd_taskpool_new failed")
    rc = L.parsec_context_add_taskpool(ctx.ptr, ptr)
    rc == 0 || error("parsec_context_add_taskpool failed with code $rc")
    _activate!(ctx)
    tp = Taskpool(ctx, ptr, C_NULL, Dict{Ptr{Cvoid}, Datum}(), Datum[],
                  Dict{Tuple{String, UInt64, Cint}, Ptr{Cvoid}}(), Ptr{Cchar}[], 0,
                  Threads.Atomic{Bool}(false), Threads.SpinLock(), nothing, true, 0, Any[])
    tp.dc = _dc_create(nranks(ctx), myrank(ctx))
    # the data collection finds its taskpool through this back pointer; `ctx.open`
    # keeps the taskpool alive for as long as the pointer is in use
    unsafe_store!(Ptr{Ptr{Cvoid}}(tp.dc + sizeof(_DC)), pointer_from_objref(tp))
    push!(ctx.open, tp)
    return tp
end

"""
    PaRSEC.taskpool(f, ctx)

Create a taskpool, call `f(tp)` to insert tasks, wait for all of them and release the
taskpool. On return, every array written by a task holds its final content, including
arrays last written on a GPU. If a task threw, a [`PaRSEC.TaskFailedError`](@ref) is
thrown here.

```julia
PaRSEC.taskpool(ctx) do tp
    PaRSEC.@spawn tp scale!(INOUT(A), 2.0)
end
```
"""
function taskpool(f, ctx::Context)
    tp = Taskpool(ctx)
    try
        f(tp)
    catch
        # drain what was inserted and release the pool, but report the caller's error
        try
            close(tp)
        catch
        end
        rethrow()
    end
    close(tp)
    return nothing
end

function _check_open(tp::Taskpool)
    tp.isopen || throw(ArgumentError("this PaRSEC taskpool is closed"))
    _check_owner(tp.ctx)
    return nothing
end

# ─── Data registration ───────────────────────────────────────────────────────

function _datum!(tp::Taskpool, object)
    ptr = _host_pointer(object)
    nbytes = _host_nbytes(object)
    d = get(tp.data, ptr, nothing)
    if d !== nothing
        d.nbytes == nbytes || throw(ArgumentError(
            "two tracked objects start at the same address but differ in size " *
            "($(d.nbytes) and $nbytes bytes); PaRSEC cannot order tasks on overlapping data"))
        return d
    end
    key = UInt64(length(tp.bykey) + 1)
    data = _create_data(tp, key, ptr, nbytes)
    d = Datum(key, object, ptr, nbytes, data, C_NULL, false, false, Counter(0),
              tp.dc, Cint(0), myrank(tp.ctx), nothing, -1)
    push!(tp.bykey, d)
    tp.data[ptr] = d
    return d
end

function _create_data(tp::Taskpool, key::UInt64, ptr::Ptr{Cvoid}, nbytes::Csize_t)
    data = ccall((:parsec_data_create_with_type, L.libparsec), Ptr{L.parsec_data_t},
                 (Ptr{Cvoid}, UInt64, Ptr{Cvoid}, Csize_t, typeof(MPI.BYTE.val)),
                 tp.dc, key, ptr, nbytes, MPI.BYTE.val)
    data == C_NULL && error("parsec_data_create_with_type failed")
    return data
end

# PaRSEC runs a GPU task on the preferred device of the first data it writes, if that
# data has one (otherwise where the data already is, or on the least loaded GPU).
const _ADVICE_PREFERRED_DEVICE = Cint(0x02)     # PARSEC_DEV_DATA_ADVICE_PREFERRED_DEVICE
_advise!(d::Datum) = (d.preferred >= 0 && d.data != C_NULL &&
    L.parsec_advise_data_on_device(d.data, Cint(d.preferred), _ADVICE_PREFERRED_DEVICE); nothing)

"""
    PaRSEC.prefer_gpu!(tp, x, gpu)

Ask PaRSEC to run the GPU tasks that write `x` on GPU number `gpu` (1 to
`PaRSEC.ngpus(ctx)`), and to keep `x` there between them. Without a preference PaRSEC
places each GPU task on the GPU that already holds the data it writes, or on the least
loaded one, which with several GPUs can move data back and forth. A fixed owner per
array, for example a 2D cyclic map of the tiles of a matrix over the GPUs, keeps each
tile on one device:

```julia
for j in 1:nt, i in j:nt
    PaRSEC.prefer_gpu!(tp, L[i, j], (i - 1) % 4 * 2 + (j - 1) % 2 + 1)   # 8 GPUs as 4 × 2
end
```
"""
function prefer_gpu!(tp::Taskpool, x, gpu::Integer)
    _check_open(tp)
    idx = _gpu_device_indices()
    1 <= gpu <= length(idx) || throw(ArgumentError("gpu must be between 1 and $(length(idx)), got $gpu"))
    d = _datum!(tp, _trackable(x))
    d.preferred = idx[gpu]
    _advise!(d)
    return nothing
end

function _tile!(tp::Taskpool, d::Datum)
    if d.tile == C_NULL
        # data of a TileCollection is created by its data_of_key callback
        if d.dc == tp.dc && d.data == C_NULL
            d.data = _create_data(tp, d.key, d.ptr, d.nbytes)
            _advise!(d)
        end
        d.tile = Ptr{Cvoid}(L.parsec_dtd_tile_of(Ptr{_DC}(d.dc), d.key))
        d.tile == C_NULL && error("parsec_dtd_tile_of failed")
    end
    return d.tile
end

# ─── Task classes ────────────────────────────────────────────────────────────

_mode_op(mode::UInt8) = mode == MODE_IN ? OP_INPUT : mode == MODE_OUT ? OP_OUTPUT : OP_INOUT

# The access modes of a task as one integer: their number, then 2 bits per mode.
@inline function _modes_key(modes::NTuple{N, UInt8}) where {N}
    k = UInt64(N)
    for m in modes
        k = (k << 2) | m
    end
    return k
end

# One C task class per (name, access modes, device). PaRSEC fixes the access mode of
# each flow per class and uses it to decide what to move to and from a GPU, so tasks
# with different modes cannot share a class. When a taskpool runs out of room for named
# classes, later signatures share an anonymous class per (modes, device), stored under
# the name "". The key has a concrete type: this lookup is made for every task.
function _task_class!(tp::Taskpool, name::String, modes::NTuple{N, UInt8}, device::Cint) where {N}
    mk = _modes_key(modes)
    tc = get(tp.classes, (name, mk, device), nothing)
    tc === nothing || return tc
    if length(tp.classes) - tp.ngeneric >= MAX_NAMED_CLASSES
        tc = get(tp.classes, ("", mk, device), nothing)
        tc === nothing || return tc
        length(tp.classes) + 3 > DTD_MAX_TASK_CLASSES && error(
            "too many distinct task signatures in one taskpool: PaRSEC DTD supports " *
            "$DTD_MAX_TASK_CLASSES task classes per taskpool. Close this taskpool and open a new one.")
        tc = _create_class!(tp, "julia_task", modes, device)
        tp.classes[("", mk, device)] = tc
        tp.ngeneric += 1
        return tc
    end
    tc = _create_class!(tp, name, modes, device)
    tp.classes[(name, mk, device)] = tc
    return tc
end

# The tracked argument that decides where a task runs: the first one it writes, or the
# first one if it only reads. 0 for a task without tracked arguments.
function _affinity_index(modes::NTuple{N, UInt8}) where {N}
    for i in 1:N
        modes[i] != MODE_IN && return i
    end
    return N == 0 ? 0 : 1
end

function _create_class!(tp::Taskpool, name::String, modes::NTuple{N, UInt8}, device::Cint) where {N}
    params = Vector{_DTDParam}(undef, N + 1)
    params[1] = _DTDParam(OP_VALUE, Clong(sizeof(UInt64)), C_NULL)
    for i in 1:N
        op = _mode_op(modes[i])
        if i == _affinity_index(modes)
            # the task runs on the rank that owns this data
            op |= OP_AFFINITY
        end
        params[i + 1] = _DTDParam(op, BY_REF, C_NULL)
    end
    # PaRSEC keeps the name pointer, it does not copy the string
    cname = ccall(:strdup, Ptr{Cchar}, (Cstring,), name)
    push!(tp.class_names, cname)
    tc = ccall((:parsec_dtd_create_task_classv, L.libparsec), Ptr{Cvoid},
               (Ptr{Cchar}, Cint, Ptr{_DTDParam}), cname, N + 1, params)
    tc == C_NULL && error("parsec_dtd_create_task_classv failed")
    hook = device == DEV_CUDA ? _gpu_hooks[][N + 1] : _cpu_hooks[][N + 1]
    rc = ccall((:parsec_dtd_task_class_add_chore, L.libparsec), Cint,
               (Ptr{Cvoid}, Ptr{Cvoid}, Cint, Ptr{Cvoid}), tp.ptr, tc, device, hook)
    rc == 0 || error("parsec_dtd_task_class_add_chore failed with code $rc")
    return tc
end

# ─── GPU → host synchronisation ──────────────────────────────────────────────
#
# PaRSEC leaves the newest version of data written by a GPU task on the device.
# DTD copies it back to host memory only for flows flagged PUSHOUT. The taskpool
# therefore remembers which data may be newer on a GPU and, before a CPU task
# uses such data and before `wait` returns, inserts an empty GPU task with
# INOUT|PUSHOUT on it.

function _sync_to_host!(tp::Taskpool, d::Datum)
    d.gpu_dirty = false
    _insert!(tp, "gpu_to_host", nothing, (d,), (MODE_INOUT,), DEV_CUDA, Cint(0), (OP_PUSHOUT,))
    tp.ninserted -= 1
    return nothing
end

# ─── Waiting and closing ─────────────────────────────────────────────────────

function _record_failure!(tp::Taskpool, name::String, err, bt)
    lock(tp.failure_lock)
    try
        if tp.failure === nothing
            tp.failure = TaskFailedError(name, err, bt)
        end
    finally
        unlock(tp.failure_lock)
    end
    tp.failed[] = true
    return nothing
end

# ─── Progress ────────────────────────────────────────────────────────────────
#
# The master thread never blocks inside PaRSEC while tasks are pending. It calls
# parsec_taskpool_test, which runs at most one task, and returns to Julia between
# calls. Two reasons:
#
# * Task bodies run on PaRSEC's threads, which Julia adopts as foreign threads. Julia
#   I/O that needs the event loop (pipes, processes, timers; CUDA.jl compiles kernels
#   through an external assembler) only completes if a Julia-owned thread keeps
#   running the scheduler. With the master parked in C, such a body waits forever.
# * parsec_taskpool_wait has a race in PaRSEC 4.0.2411: the taskpool can be destroyed
#   under the master if a worker completes the last task while the master enters the
#   wait (termdet "local" publishes the taskpool as ready before retaining it).
#
# `nb_pending_actions` is the counter PaRSEC's own termination detection uses.

const _tp_pending_offset = _offsetof(L.parsec_taskpool_t, :nb_pending_actions)
const _tp_nb_tasks_offset = _offsetof(L.parsec_taskpool_t, :nb_tasks)

@inline _pending_actions(tp::Taskpool) =
    unsafe_load(Ptr{Int32}(Ptr{UInt8}(tp.ptr) + _tp_pending_offset))
@inline _pending_tasks(tp::Taskpool) =
    unsafe_load(Ptr{Int32}(Ptr{UInt8}(tp.ptr) + _tp_nb_tasks_offset))

# Run tasks on this thread and keep Julia's scheduler alive until `done(tp)` holds.
function _progress_until(done::F, tp::Taskpool) where {F}
    misses = 0
    while !done(tp)
        ran = ccall((:parsec_taskpool_test, L.libparsec), Cint, (Ptr{Cvoid},), tp.ptr)
        ran < 0 && error("parsec_taskpool_test failed with code $ran")
        if ran > 0
            misses = 0
            yield()
        else
            misses += 1
            # spin briefly (GPU completions are polled from here when this thread
            # manages a device), then sleep so that an idle master costs nothing
            misses < 2000 ? yield() : sleep(0.001)
        end
    end
    return nothing
end

function _drain!(tp::Taskpool)
    for d in tp.bykey
        d.gpu_dirty && _sync_to_host!(tp, d)
    end
    state = _gc_safe_enter()
    ccall((:parsec_dtd_data_flush_all, L.libparsec), Cint, (Ptr{Cvoid}, Ptr{Cvoid}), tp.ptr, tp.dc)
    for c in tp.collections
        # brings every tile back to the rank that owns it
        ccall((:parsec_dtd_data_flush_all, L.libparsec), Cint, (Ptr{Cvoid}, Ptr{Cvoid}),
              tp.ptr, (c::TileCollection).dc)
    end
    _gc_safe_leave(state)
    _progress_until(tp -> _pending_actions(tp) == 0, tp)
    for d in tp.bykey
        d.tile = C_NULL        # the flush released every tile
        if d.gpu_used
            # Host memory is now current and the caller may change it directly, which
            # PaRSEC cannot see. Forget the device copies so the next GPU task uploads
            # the host content again.
            L.parsec_data_destroy(d.data)
            d.data = C_NULL
            d.gpu_used = false
        end
    end
    for c in tp.collections
        _collection_flushed!(c::TileCollection)
    end
    return nothing
end

function _throw_failure(tp::Taskpool)
    if tp.failure !== nothing
        err = tp.failure
        tp.failure = nothing
        tp.failed[] = false
        throw(err)
    end
    return nothing
end

"""
    wait(tp::PaRSEC.Taskpool)

Block until every task inserted so far has run. When it returns, host arrays hold the
results (data last written on a GPU has been copied back) and more tasks can be inserted.
Throws [`PaRSEC.TaskFailedError`](@ref) if a task body threw.
"""
function Base.wait(tp::Taskpool)
    _check_open(tp)
    _drain!(tp)
    _throw_failure(tp)
    return nothing
end

"""
    close(tp::PaRSEC.Taskpool)

Wait for the tasks of `tp` and release it. Throws [`PaRSEC.TaskFailedError`](@ref) if a
task body threw.
"""
function Base.close(tp::Taskpool)
    tp.isopen || return nothing
    _check_owner(tp.ctx)
    ctx = tp.ctx
    _drain!(tp)
    tp.isopen = false
    filter!(x -> x !== tp, ctx.open)
    push!(ctx.closed, tp)
    if isempty(ctx.open)
        # No taskpool is accepting tasks: park the workers. PaRSEC terminates the
        # DTD taskpools during this call, after which they can be freed. While other
        # taskpools are open the context keeps running and teardown is deferred.
        _park!(ctx)
        _teardown_closed!(ctx)
    end
    _throw_failure(tp)
    return nothing
end

function _teardown_closed!(ctx::Context)
    for tp in ctx.closed
        _teardown!(tp::Taskpool)
    end
    empty!(ctx.closed)
    return nothing
end

function _teardown!(tp::Taskpool)
    for tc in values(tp.classes)
        ccall((:parsec_dtd_task_class_release, L.libparsec), Cvoid, (Ptr{Cvoid}, Ptr{Cvoid}), tp.ptr, tc)
    end
    empty!(tp.classes)
    L.parsec_taskpool_free(tp.ptr)
    tp.ptr = C_NULL
    _dc_destroy(tp.dc)
    tp.dc = C_NULL
    for d in tp.bykey
        d.data == C_NULL || L.parsec_data_destroy(d.data)
        _unpin!(d)
    end
    empty!(tp.bykey)
    empty!(tp.data)
    for c in tp.collections
        (c::TileCollection).tp === tp && (c.tp = nothing)
    end
    empty!(tp.collections)
    foreach(Libc.free, tp.class_names)
    empty!(tp.class_names)
    return nothing
end
