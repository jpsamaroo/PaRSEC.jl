# C entry points PaRSEC calls to run a task, and the Julia side of running it.

# ─── What a task body runs with ──────────────────────────────────────────────

struct Tracked{T}
    val::T
end

"Where a task body runs. `HostDevice()` for CPU tasks; GPU back ends define their own."
abstract type Device end
struct HostDevice <: Device end

"""
    PaRSEC.view_on(device, object, ptr)

Return what a task body running on `device` receives for the tracked `object`, given the
address `ptr` of PaRSEC's copy of the data on that device. GPU back ends add methods.
"""
view_on(::HostDevice, object, ptr::Ptr{Cvoid}) = _host_view(object, ptr)

# The function and arguments of one task. Tracked arguments are stored as `Tracked`
# and replaced by a view of PaRSEC's data copy when the task runs; everything else
# is passed through unchanged.
struct Thunk{F, A <: Tuple}
    f::F
    args::A
end

@inline _materialize(::Device, ::Tuple{}, ::Tuple) = ()
@inline _materialize(dev::Device, args::Tuple{Tracked, Vararg{Any}}, ptrs::Tuple) =
    (view_on(dev, first(args).val, first(ptrs)),
     _materialize(dev, Base.tail(args), Base.tail(ptrs))...)
@inline _materialize(dev::Device, args::Tuple{Any, Vararg{Any}}, ptrs::Tuple) =
    (first(args), _materialize(dev, Base.tail(args), ptrs)...)

function (t::Thunk)(dev::Device, ptrs::Tuple)
    t.f(_materialize(dev, t.args, ptrs)...)
    return nothing
end

const Counter = Threads.Atomic{Int}
const _no_counters = Counter[]

struct Invocation
    tp::Taskpool
    name::String
    thunk::Any                   # `nothing` for the GPU→host synchronisation task
    waits::Vector{Counter}       # reader counts that must reach zero before this task runs
    releases::Vector{Counter}    # reader counts this task holds and gives back when done
end

# ─── Invocation table ────────────────────────────────────────────────────────
#
# A PaRSEC task carries one 8-byte value: the id of an entry in this table. The
# entry holds the Julia function and its arguments, which keeps them alive until
# the task has run. The inserting thread adds an entry for every task and the worker
# that runs the task removes it, so this is on the path of every task.
#
# Entries live in a ring of slots indexed by id. The inserting thread takes the slot
# of a new id with one compare-and-swap, and the worker empties it with one atomic
# store: no lock on either side. Ids grow by one per task, so a slot comes round again
# only after `_RING` more tasks; if its previous task is still pending then (a task
# blocked for that long), the entry goes to a dictionary under a spin lock instead,
# and its id is marked with `_OVERFLOW`. Worker threads are foreign threads adopted by
# Julia: a `ReentrantLock` could switch Julia tasks on a thread that has no scheduler
# loop of its own.

mutable struct _Slot
    @atomic inv::Union{Nothing, Invocation}
end
const _RING = 1 << 14
const _ring = [_Slot(nothing) for _ in 1:_RING]
const _OVERFLOW = UInt64(1) << 63
const _overflow = Dict{UInt64, Invocation}()
const _overflow_lock = Threads.SpinLock()
const _next_invocation = Threads.Atomic{UInt64}(1)      # 0 is "no body" (remote tasks)
@inline _slot(id::UInt64) = @inbounds _ring[(id & UInt64(_RING - 1)) + 1]

function _register_invocation(inv::Invocation)::UInt64
    id = Threads.atomic_add!(_next_invocation, UInt64(1))
    slot = _slot(id)
    if (@atomic :monotonic slot.inv) === nothing
        _, ok = @atomicreplace :release :monotonic slot.inv nothing => inv
        ok && return id
    end
    id |= _OVERFLOW
    lock(_overflow_lock)
    try
        _overflow[id] = inv
    finally
        unlock(_overflow_lock)
    end
    return id
end

@inline function _may_run(inv::Invocation)
    for counter in inv.waits
        counter[] > 0 && return false
    end
    return true
end

# Remove and return the invocation `id` if it may run now. Returns `:blocked` (leaving
# the entry in place) while readers inserted before this writer are still pending, and
# `nothing` if there is no such entry. Only the worker running task `id` calls this,
# and PaRSEC runs a task on one worker at a time.
function _claim_invocation(id::UInt64)::Union{Nothing, Symbol, Invocation}
    id == 0 && return nothing
    if id & _OVERFLOW != 0
        lock(_overflow_lock)
        try
            inv = get(_overflow, id, nothing)
            inv === nothing && return nothing
            _may_run(inv) || return :blocked
            delete!(_overflow, id)
            return inv
        finally
            unlock(_overflow_lock)
        end
    end
    slot = _slot(id)
    inv = @atomic :acquire slot.inv
    inv === nothing && return nothing
    _may_run(inv) || return :blocked
    @atomic :release slot.inv = nothing
    return inv
end

function _drop_invocation(id::UInt64)
    if id & _OVERFLOW != 0
        lock(_overflow_lock)
        try
            delete!(_overflow, id)
        finally
            unlock(_overflow_lock)
        end
    else
        @atomic :release _slot(id).inv = nothing
    end
    return nothing
end

@inline function _release_readers(inv::Invocation)
    for counter in inv.releases
        Threads.atomic_sub!(counter, 1)
    end
    return nothing
end

# Runs on a PaRSEC worker thread. Never throws: an exception crossing the C frames of
# the runtime would corrupt it, so failures are stored in the taskpool instead.
function _execute(id::UInt64, dev::Device, ptrs::Tuple)::Cint
    inv = _claim_invocation(id)
    inv === nothing && return HOOK_DONE
    inv === :blocked && return HOOK_AGAIN      # PaRSEC reschedules the task
    inv = inv::Invocation
    tp = inv.tp
    if !tp.failed[]                            # after a failure the rest of the DAG is skipped
        t0 = _profiling[] ? time_ns() : UInt64(0)
        try
            inv.thunk(dev, ptrs)
        catch err
            _record_failure!(tp, inv.name, err, catch_backtrace())
        end
        t0 == 0 || _profile_record(inv.name, time_ns() - t0)
    end
    _release_readers(inv)
    return HOOK_DONE
end

# ─── GPU back end registration ───────────────────────────────────────────────

# Set by a package extension (PaRSECCUDAExt): `run(inv_thunk, ptrs, gpu_device, gpu_stream)`
# must call `thunk(device, ptrs)` with the device state (context, stream) made current.
const _gpu_backend = Ref{Any}(nothing)
# Called by `finalize` before PaRSEC tears its devices down.
const _gpu_finalize_hooks = Ref{Any}(nothing)
# `pin(ptr, nbytes)` page-locks host memory for the GPU back end and returns a handle (or
# `false` if it cannot), `unpin(handle)` undoes it.
const _gpu_pin = Ref{Any}(nothing)
const _gpu_unpin = Ref{Any}(nothing)

# PaRSEC copies tiles between host and device with cudaMemcpyAsync. From pageable memory
# that call returns only once the copy is done, and it is made by the thread that drives
# the GPU, which then submits nothing else for the duration. Page-locked memory makes
# the copies asynchronous, but registering memory holds up all GPUs and costs more with
# each one, so by default host memory stays pageable. With `init(pin = true)` a host array
# is pinned the first time a GPU task uses it and unpinned when its taskpool is released,
# unless the application pinned it for the whole context with `pin`.
function _pin!(ctx::Context, d::Datum)
    d.pinned === nothing || return nothing
    pin = _gpu_pin[]
    d.pinned = (!ctx.autopin || pin === nothing || d.ptr == C_NULL || haskey(ctx.pinned, d.ptr)) ? false :
               pin(d.ptr, d.nbytes)
    return nothing
end

"""
    PaRSEC.pin(ctx, x) -> Bool

Page-lock the host memory of `x` for every GPU, until [`PaRSEC.unpin`](@ref) or
[`PaRSEC.finalize`](@ref), whatever `PaRSEC.init(pin = ...)` says. `x` is an `Array` with `isbits` elements, or an array of such
arrays (for example the tiles of a matrix), whose elements are then pinned one by one.
Returns `true` if all of the memory is page-locked. Without a GPU back end (CUDA.jl not
loaded) it does nothing and returns `false`.

Copies between the GPUs and page-locked memory are asynchronous; by default PaRSEC copies
from pageable memory. Registering memory holds up every GPU of the process while it runs,
and it costs more with every GPU: on A100s, a 32 MB tile takes about 4 ms with one GPU and
16 ms with eight. So pin arrays once, before the work starts, if several taskpools use
them (`PaRSEC.init(pin = true)` instead registers each array inside every taskpool):

```julia
PaRSEC.pin(ctx, tiles)            # once
for it in 1:100
    PaRSEC.taskpool(ctx) do tp ... end   # no registration inside the task graphs
end
PaRSEC.unpin(ctx, tiles)          # or let finalize do it
```
"""
function pin(ctx::Context, x)
    isopen(ctx) || throw(ArgumentError("the PaRSEC context is finalized"))
    _check_owner(ctx)
    if x isa AbstractArray && !isbitstype(eltype(x))
        ok = true
        for e in x
            ok &= pin(ctx, e)
        end
        return ok
    end
    a = _trackable(x)
    ptr = _host_pointer(a)
    haskey(ctx.pinned, ptr) && return true
    pinfn = _gpu_pin[]
    pinfn === nothing && return false
    # a taskpool that has not been released may have registered it already: take that over
    for tp in Iterators.flatten((ctx.open, ctx.closed))
        d = get(tp.data, ptr, nothing)
        if d !== nothing && d.pinned !== nothing && d.pinned !== false
            ctx.pinned[ptr] = (d.pinned, a)
            d.pinned = false
            return true
        end
    end
    handle = pinfn(ptr, _host_nbytes(a))
    handle === false && return false
    ctx.pinned[ptr] = (handle, a)
    return true
end

"""
    PaRSEC.unpin(ctx, x)

Undo [`PaRSEC.pin`](@ref). Call it once the GPU tasks that use `x` are done (after the
taskpool's `wait`). Taskpools that use `x` later page-lock it again for their own life.
"""
function unpin(ctx::Context, x)
    isopen(ctx) || return nothing
    _check_owner(ctx)
    if x isa AbstractArray && !isbitstype(eltype(x))
        foreach(e -> unpin(ctx, e), x)
        return nothing
    end
    entry = pop!(ctx.pinned, _host_pointer(_trackable(x)), nothing)
    entry === nothing || _gpu_unpin[](entry[1])
    return nothing
end

function _unpin_all!(ctx::Context)
    for (handle, _) in values(ctx.pinned)
        _gpu_unpin[](handle)
    end
    empty!(ctx.pinned)
    return nothing
end

function _unpin!(d::Datum)
    if d.pinned !== nothing && d.pinned !== false
        _gpu_unpin[](d.pinned)
    end
    d.pinned = nothing
    return nothing
end

function _execute_gpu(id::UInt64, ptrs::Tuple, gpu_device::Ptr{Cvoid}, gpu_stream::Ptr{Cvoid})::Cint
    inv = _claim_invocation(id)
    inv === nothing && return HOOK_DONE
    inv === :blocked && return HOOK_AGAIN
    inv = inv::Invocation
    tp = inv.tp
    if !tp.failed[] && inv.thunk !== nothing
        t0 = _profiling[] ? time_ns() : UInt64(0)
        try
            backend = _gpu_backend[]
            backend === nothing && error("no GPU back end is loaded (load CUDA.jl)")
            backend(inv.thunk, ptrs, gpu_device, gpu_stream)
        catch err
            _record_failure!(tp, inv.name, err, catch_backtrace())
        end
        t0 == 0 || _profile_record(inv.name, time_ns() - t0)
    end
    _release_readers(inv)
    return HOOK_DONE
end

"The `parsec_task_t*` of a GPU task (`parsec_gpu_task_t.ec`)."
_gpu_task_ec(gpu_task::Ptr{Cvoid}) =
    unsafe_load(Ptr{Ptr{Cvoid}}(gpu_task + _offsetof(L.parsec_gpu_task_t, :ec)))

"`cudaStream_t` of a PaRSEC CUDA execution stream (`parsec_cuda_exec_stream_t`)."
cuda_stream_handle(gpu_stream::Ptr{Cvoid}) =
    unsafe_load(Ptr{Ptr{Cvoid}}(gpu_stream + _offsetof(L.parsec_cuda_exec_stream_t, :cuda_stream)))

"CUDA ordinal of a PaRSEC CUDA device module (`parsec_device_cuda_module_t`)."
cuda_device_index(gpu_device::Ptr{Cvoid}) =
    Int(unsafe_load(Ptr{UInt8}(gpu_device + _offsetof(L.parsec_device_cuda_module_t, :cuda_index))))

# ─── Generated C entry points, one per number of tracked arguments ───────────
#
# `parsec_dtd_unpack_args` and the insert function are variadic, and the number of
# arguments they take depends on the task class. A C function pointer has a fixed
# signature, so there is one hook and one insert method per arity.

const _cpu_hooks = Ref{NTuple{MAX_FLOWS + 1, Ptr{Cvoid}}}(ntuple(_ -> C_NULL, MAX_FLOWS + 1))
const _gpu_hooks = Ref{NTuple{MAX_FLOWS + 1, Ptr{Cvoid}}}(ntuple(_ -> C_NULL, MAX_FLOWS + 1))

# `@ccall $fptr(fixed...; varargs...)::Cvoid`
function _variadic_ccall(fptr::Symbol, fixed::Vector, varargs::Vector)
    call = Expr(:call, Expr(:$, fptr), Expr(:parameters, varargs...), fixed...)
    return Expr(:macrocall, Symbol("@ccall"), LineNumberNode(@__LINE__, @__FILE__),
                Expr(:(::), call, :Cvoid))
end

for N in 0:MAX_FLOWS
    slots = [Symbol(:p, i) for i in 1:N]
    unpack = _variadic_ccall(:unpack, Any[:(task::Ptr{Cvoid})],
                             Any[:(id::Ptr{UInt64}); [:($s::Ptr{Ptr{Cvoid}}) for s in slots]])
    cpu = Symbol(:_cpu_hook_, N)
    gpu = Symbol(:_gpu_hook_, N)

    @eval function $cpu(es::Ptr{Cvoid}, task::Ptr{Cvoid})::Cint
        id = Ref{UInt64}(0)
        $([:($s = Ref{Ptr{Cvoid}}(C_NULL)) for s in slots]...)
        unpack = _unpack_args_ptr[]
        GC.@preserve id $(slots...) $unpack
        return _execute(id[], HostDevice(), ($([:($s[]) for s in slots]...),))
    end

    @eval function $gpu(gpu_device::Ptr{Cvoid}, gpu_task::Ptr{Cvoid}, gpu_stream::Ptr{Cvoid})::Cint
        task = _gpu_task_ec(gpu_task)
        id = Ref{UInt64}(0)
        $([:($s = Ref{Ptr{Cvoid}}(C_NULL)) for s in slots]...)
        unpack = _unpack_args_ptr[]
        GC.@preserve id $(slots...) $unpack      # only the id is used; slots get host pointers
        ptrs = ($([:(ccall((:parsec_dtd_get_dev_ptr, L.libparsec), Ptr{Cvoid},
                           (Ptr{Cvoid}, Cint), task, $(i - 1))) for i in 1:N]...),)
        return _execute_gpu(id[], ptrs, gpu_device, gpu_stream)
    end

    # insert: (flags, pointer) pairs; the first pair is the invocation id
    argpairs = Any[:(Cint(0)::Cint), :(idptr::Ptr{UInt64})]
    for i in 1:N
        push!(argpairs, :(flags[$i]::Cint), :(tiles[$i]::Ptr{Cvoid}))
    end
    push!(argpairs, :(ARG_END::Cint))
    insert = _variadic_ccall(:insert, Any[:(tp::Ptr{Cvoid}), :(tc::Ptr{Cvoid}),
                                          :(priority::Cint), :(device::Cint)], argpairs)
    @eval function _insert_task(tp::Ptr{Cvoid}, tc::Ptr{Cvoid}, priority::Cint, device::Cint,
                                id::UInt64, flags::NTuple{$N, Cint}, tiles::NTuple{$N, Ptr{Cvoid}})
        idref = Ref{UInt64}(id)
        insert = _insert_task_ptr[]
        GC.@preserve idref begin
            idptr = Base.unsafe_convert(Ptr{UInt64}, idref)
            # Inserting can block (PaRSEC throttles insertion when its window is full
            # and then runs tasks on this thread), so it is a GC-safe region.
            state = _gc_safe_enter()
            $insert
            _gc_safe_leave(state)
        end
        return nothing
    end
end

@eval function _init_hooks!()
    _cpu_hooks[] = ($([:(@cfunction($(Symbol(:_cpu_hook_, N)), Cint, (Ptr{Cvoid}, Ptr{Cvoid})))
                       for N in 0:MAX_FLOWS]...),)
    _gpu_hooks[] = ($([:(@cfunction($(Symbol(:_gpu_hook_, N)), Cint, (Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid})))
                       for N in 0:MAX_FLOWS]...),)
    return nothing
end
