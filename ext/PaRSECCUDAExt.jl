# CUDA back end: lets PaRSEC run task bodies inserted with `device = :cuda`.
#
# PaRSEC owns the GPU side of the data. Before it calls a GPU task body it has copied
# the inputs to device memory on one of its own CUDA streams, and after the body returns
# it waits for that stream before releasing the task's successors. The body receives
# `CuArray`s that wrap PaRSEC's device memory.
#
# CUDA.jl does not let its arrays be used on a stream it does not own, so the body runs
# on a CUDA.jl stream paired with the PaRSEC stream (one per PaRSEC stream, created on
# first use). PaRSEC spreads tasks over several streams per device; pairing keeps that
# concurrency, where one stream per thread would serialize the kernels of all tasks.
# Two events order the pair: the body's kernels after PaRSEC's transfers, and PaRSEC's
# completion after the body's kernels, so nothing blocks.
module PaRSECCUDAExt

using PaRSEC
using CUDA

# the driver-level stream handle type, taken from CuStream so that this file does not
# depend on which CUDA.jl submodule defines it
const StreamHandle = fieldtype(CuStream, :handle)

struct CUDADevice <: PaRSEC.Device
    ctx::CuContext
end

function PaRSEC.view_on(dev::CUDADevice, a::Array{T, N}, ptr::Ptr{Cvoid}) where {T, N}
    return unsafe_wrap(CuArray{T, N, CUDA.DeviceMemory}, CuPtr{T}(UInt(ptr)), size(a);
                       own = false, ctx = dev.ctx)
end

# PaRSEC stream handle => the wrapper of PaRSEC's stream, the CUDA.jl stream paired with
# it, two events that order them, and the task-local storage the bodies run with.
#
# One thread at a time drives a PaRSEC device, so the tasks of a stream pair run their
# bodies one after the other and can share the events (a wait captures the event's state
# when it is enqueued; creating an event per task costs more than the rest of a small
# task's host work).
#
# CUDA.jl keeps its state in the task-local storage of the running Julia task: the active
# context and stream, and the cuBLAS and cuSOLVER handles, one per task and context. The
# bodies run on whichever PaRSEC worker drives the device at the time, so with that
# storage every (worker, GPU) pair would create its own library handles in the middle of
# the work, and each handle would be moved from stream to stream (which makes cuBLAS
# reallocate its workspace). Running the bodies of a stream pair with storage of their
# own gives one set of handles per stream, created once and never moved.
struct StreamPair
    parsec::CuStream
    julia::CuStream
    ready::CuEvent       # PaRSEC's transfers for the task are done
    done::CuEvent        # the body's kernels are done
    storage::IdDict{Any, Any}
end

const STREAMS = Dict{Ptr{Cvoid}, StreamPair}()
const STREAMS_LOCK = Threads.SpinLock()

# run `f` with `storage` as the current task's task-local storage
function with_storage(f, storage)
    task = current_task()
    saved = task.storage
    task.storage = storage
    try
        return f()
    finally
        task.storage = saved
    end
end

function paired_streams(handle::Ptr{Cvoid}, ctx::CuContext)
    lock(STREAMS_LOCK)
    try
        return get!(STREAMS, handle) do
            storage = IdDict{Any, Any}()
            with_storage(storage) do
                CUDA.context!(ctx)     # the pair's CUDA.jl state starts on its device, and stays
                StreamPair(unsafe_wrap(CuStream, convert(StreamHandle, handle)), CuStream(),
                           CuEvent(CUDA.EVENT_DISABLE_TIMING), CuEvent(CUDA.EVENT_DISABLE_TIMING),
                           storage)
            end
        end
    finally
        unlock(STREAMS_LOCK)
    end
end

function run_gpu_task(thunk, ptrs::Tuple, gpu_device::Ptr{Cvoid}, gpu_stream::Ptr{Cvoid})
    dev = CuDevice(PaRSEC.cuda_device_index(gpu_device))
    ctx = CUDA.context(dev)
    pair = paired_streams(PaRSEC.cuda_stream_handle(gpu_stream), ctx)
    # PaRSEC also runs tasks on the thread that waits for the taskpool; that task gets its
    # own storage, and with it its CUDA.jl state, back afterwards.
    with_storage(pair.storage) do
        CUDA.context!(ctx) do
            CUDA.record(pair.ready, pair.parsec)   # PaRSEC's host→device copies ...
            CUDA.wait(pair.ready, pair.julia)      # ... finish before the body's kernels
            CUDA.stream!(pair.julia) do
                thunk(CUDADevice(ctx), ptrs)
            end
            CUDA.record(pair.done, pair.julia)     # the body's kernels ...
            CUDA.wait(pair.done, pair.parsec)      # ... finish before PaRSEC's completion event
        end
    end
    return nothing
end

# PaRSEC destroys its streams at finalize; forget the pairs so a stale handle is never used
PaRSEC._gpu_finalize_hooks[] = () -> (lock(STREAMS_LOCK); try empty!(STREAMS) finally unlock(STREAMS_LOCK) end)

function pin(ptr::Ptr{Cvoid}, nbytes::Integer)
    try
        # portable: page-locked for every CUDA context, hence for every GPU
        return CUDA.register(CUDA.HostMemory, ptr, nbytes, CUDA.MEMHOSTREGISTER_PORTABLE)
    catch err
        # already registered (by the application, or a page shared with another array),
        # or not allowed: the copies stay synchronous
        err isa CuError || rethrow()
        return false
    end
end

function unpin(mem)
    try
        CUDA.unregister(mem)
    catch err
        err isa CuError || rethrow()
    end
    return nothing
end

function __init__()
    PaRSEC._gpu_backend[] = run_gpu_task
    PaRSEC._gpu_pin[] = pin
    PaRSEC._gpu_unpin[] = unpin
    return nothing
end

end # module
