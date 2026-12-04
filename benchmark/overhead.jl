# Cost of a task that does nothing: insertion and execution, per task.
#   julia --project benchmark/overhead.jl <threads>
using PaRSEC, Printf
nth = parse(Int, ARGS[1]); N = 400_000
nop0() = nothing; nop1(a) = nothing; nop3(a, b, c) = nothing
x = [zeros(1) for _ in 1:64]
PaRSEC.init(nthreads = nth, gpus = 0) do ctx
    run(f) = (tins = 0.0; tw = @elapsed PaRSEC.taskpool(ctx) do tp; tins = @elapsed f(tp); end; (tw, tins))
    cases = [
        ("no tracked argument", tp -> for i in 1:N; PaRSEC.@spawn tp nop0(); end),
        ("1 INOUT (64 chains)", tp -> for i in 1:N; PaRSEC.@spawn tp nop1(INOUT(x[i % 64 + 1])); end),
        ("1 INOUT + 2 IN", tp -> for i in 1:N; PaRSEC.@spawn tp nop3(INOUT(x[i % 64 + 1]), IN(x[(i + 21) % 64 + 1]), IN(x[(i + 42) % 64 + 1])); end),
    ]
    for (name, f) in cases
        PaRSEC.taskpool(ctx) do tp; PaRSEC.@spawn tp nop0(); PaRSEC.@spawn tp nop1(INOUT(x[1])); PaRSEC.@spawn tp nop3(INOUT(x[1]), IN(x[2]), IN(x[3])); end
        GC.gc()
        tw, tins = run(f)
        @printf("RESULT overhead julia threads=%d %-22s total=%.2f us/task  insert=%.2f us/task\n", nth, name, 1e6 * tw / N, 1e6 * tins / N)
    end
    tp = PaRSEC.Taskpool(ctx); PaRSEC.@spawn tp nop1(INOUT(x[1])); wait(tp)
    a = @allocated PaRSEC.@spawn tp nop1(INOUT(x[1]))
    b = @allocated PaRSEC.@spawn tp nop3(INOUT(x[1]), IN(x[2]), IN(x[3]))
    close(tp)
    @printf("RESULT overhead julia allocations per spawn: 1 INOUT = %d bytes, 1 INOUT + 2 IN = %d bytes\n", a, b)
end
