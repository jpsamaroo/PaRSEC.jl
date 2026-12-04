# Lightweight task profiling: time spent in task bodies, per task name and per thread.

const _profiling = Threads.Atomic{Bool}(false)
const _profile_lock = Threads.SpinLock()
const _profile_tasks = Dict{String, Tuple{Int, UInt64}}()      # name => (count, ns)
const _profile_threads = Dict{Int, Tuple{Int, UInt64}}()       # Julia thread id => (count, ns)

"""
    PaRSEC.profile!(on::Bool = true)

Turn task profiling on or off. While it is on, the time each task body takes is added up
per task name and per thread; read it with [`PaRSEC.profile_summary`](@ref). The cost is
two clock readings and one short lock per task.

For GPU tasks the time is that of the body call, which launches work on the device and
returns; it is not the time the device spends computing.
"""
profile!(on::Bool = true) = (_profiling[] = on; nothing)

"""
    PaRSEC.reset_profile!()

Discard the profiling data collected so far.
"""
function reset_profile!()
    lock(_profile_lock)
    try
        empty!(_profile_tasks)
        empty!(_profile_threads)
    finally
        unlock(_profile_lock)
    end
    return nothing
end

@inline function _profile_record(name::String, ns::UInt64)
    tid = Threads.threadid()
    lock(_profile_lock)
    try
        c, t = get(_profile_tasks, name, (0, UInt64(0)))
        _profile_tasks[name] = (c + 1, t + ns)
        c, t = get(_profile_threads, tid, (0, UInt64(0)))
        _profile_threads[tid] = (c + 1, t + ns)
    finally
        unlock(_profile_lock)
    end
    return nothing
end

"""
    PaRSEC.profile_summary() -> (tasks, threads)

`tasks` is a vector of `(name, count, seconds)` sorted by time, one entry per task name.
`threads` is a vector of `(thread, count, seconds)`, one entry per thread that ran a task
body. Dividing the summed seconds by `nthreads × wall time` gives the fraction of the
run the workers spent inside task bodies.
"""
function profile_summary()
    lock(_profile_lock)
    try
        tasks = [(name = k, count = v[1], seconds = v[2] / 1e9) for (k, v) in _profile_tasks]
        threads = [(thread = k, count = v[1], seconds = v[2] / 1e9) for (k, v) in _profile_threads]
        sort!(tasks; by = x -> -x.seconds)
        sort!(threads; by = x -> x.thread)
        return (tasks = tasks, threads = threads)
    finally
        unlock(_profile_lock)
    end
end
