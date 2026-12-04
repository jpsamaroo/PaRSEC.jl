# PaRSEC.jl

Julia interface to [PaRSEC](https://github.com/ICLDisco/parsec), the task-based runtime
for distributed heterogeneous computing.

You write ordinary Julia functions, insert them as tasks, and declare how each task uses
its array arguments. PaRSEC derives the dependencies, runs independent tasks in parallel
on its worker threads, and can run task bodies on CUDA GPUs, moving the data to and from
the device for you.

```julia
using PaRSEC, LinearAlgebra

PaRSEC.init(nthreads = 8) do ctx
    A = rand(1000, 1000); B = rand(1000, 1000); C = zeros(1000, 1000)

    PaRSEC.taskpool(ctx) do tp
        PaRSEC.@spawn tp mul!(OUT(C), IN(A), IN(B))            # C = A*B
        PaRSEC.@spawn tp rmul!(INOUT(C), 0.5)                  # runs after the product
        PaRSEC.@spawn tp rmul!(INOUT(A), 2.0)                  # waits for the product to read A
    end                                                        # all tasks are done here
end
```

## Status

Version 0.1, built on PaRSEC's Dynamic Task Discovery (DTD) interface.

| | |
|---|---|
| PaRSEC versions | 4.0.2411 (release) and 4.1 (`master` at `3bc02c28f`, the commit `PaRSEC_jll` 4.1.0 is built from); one set of generated bindings per version, selected from the library that is loaded |
| CPU tasks, shared memory | tested with 1–64 PaRSEC threads, Julia 1.10 and 1.12 |
| CUDA GPU tasks (CUDA.jl ≥ 6.5) | tested on NVIDIA A100; one GPU by default, see [GPUs](#gpus) |
| MPI | arrays local to each rank, and tiles distributed over ranks ([`TileCollection`](#mpi)); tested with MPICH 4 and Open MPI 5, 1–4 ranks |
| Installation | **needs `PaRSEC_jll`, which is not registered yet** ([Yggdrasil#13642](https://github.com/JuliaPackaging/Yggdrasil/pull/13642)) |

## Tasks and data

```julia
PaRSEC.@spawn tp [name] [device = :cpu] [priority = 0] f(args...)
```

Wrap the arguments PaRSEC must track:

| Wrapper | Meaning |
|---|---|
| `IN(x)` | the task reads `x`; readers of the same data may run at the same time |
| `OUT(x)` | the task overwrites `x` without reading it |
| `INOUT(x)` | the task reads and modifies `x` |
| none, or `VAL(x)` | passed to the task as is, not tracked |

Tracked data is an `Array` (or a `Ref`) with an `isbits` element type. Tasks run in an order
that gives the same result as running them one by one in insertion order. The return value
of `f` is discarded: results go into `OUT`/`INOUT` arguments.

Things to know:

- Dependencies are per array object (by memory address). Two views into one array are not
  seen as overlapping, and a `SubArray` cannot be tracked; split a matrix into tile arrays.
- One array may appear once among the tracked arguments of a task, and a task has at most
  16 tracked arguments.
- Task bodies run on PaRSEC's threads. They may print, sleep, lock, spawn Julia tasks, and
  allocate; they may not insert PaRSEC tasks.
- All PaRSEC calls (`init`, `taskpool`, `@spawn`, `wait`, `finalize`) must come from the
  Julia thread that called `init`.
- If a task throws, the tasks that have not started are skipped and `wait`/`close`/
  `taskpool` throw a `PaRSEC.TaskFailedError` carrying the original exception.
- PaRSEC can be initialized once per process (the C library crashes on a second
  `parsec_init`; see the table of PaRSEC issues below).

`PaRSEC.taskpool(ctx) do tp ... end` waits and releases the pool. For finer control use
`tp = PaRSEC.Taskpool(ctx)`, `wait(tp)` (results are in the arrays, more tasks may follow)
and `close(tp)`.

### Many cores

On a node with several NUMA domains, where an array's memory lives matters once PaRSEC
uses more than one socket's worth of cores. Linux places a page on the NUMA domain of the
thread that first writes it, so tiles filled by Julia threads sit next to those threads,
not next to the PaRSEC workers that use them.

- **Write tiles first from PaRSEC tasks.** A large `Array{T}(undef, ...)` is not written
  until it is used, so create the tiles that way and initialize them in tasks: each tile
  then sits next to a PaRSEC worker. `PaRSEC.copy_tiles(ctx, A)` and
  `PaRSEC.zeros_tiles(ctx, T, (nb, nb), nt, nt)` do this (one task per tile), or spawn
  your own `fill!(OUT(t), x)` or `copyto!(OUT(t), IN(s))` tasks. Only tiles above about
  128 KB get pages of their own.
- **Julia's thread count matters little.** With tiles written by PaRSEC's workers,
  Julia started with one thread or with 16 ran at about the same speed. Code that fills
  tiles from Julia should use several Julia threads: with one, every tile it writes lands
  on that thread's NUMA domain.

Tiled Cholesky (n = 16,384, tiles of 512, MKL) on 2 × EPYC 7742 (8 NUMA domains), GFlop/s
(`benchmark/compare/run_final4.sh`, medians of runs 2 and 3):

| tiles written by | 64 cores | 128 cores |
|---|---|---|
| 16 Julia threads | 1,045 | 797 |
| 1 Julia thread | 931 | 628 |
| PaRSEC's workers, 16 Julia threads | 1,232 | 1,263 |
| PaRSEC's workers, 1 Julia thread | 1,201 | 1,261 |
| DPLASMA, for reference | 1,230 | 1,252 |

The difference grows with smaller tiles, where each task does less work per byte it reads.
On 64 cores with one Julia thread, tiles of 256 went from 667 to 1,481 GFlop/s when PaRSEC's
workers wrote them, and tiles of 128 from 410 to 871 (DPLASMA's DTD version: 1,428 and 951).

## GPUs

Load CUDA.jl and pass `device = :cuda`. The body receives `CuArray`s that wrap PaRSEC's
device copies, with the shape and element type of the host arrays:

```julia
using PaRSEC, CUDA, LinearAlgebra

gemm!(C, A, B) = (mul!(C, A, B, 1.0, 1.0); nothing)      # CUBLAS on the device

PaRSEC.taskpool(ctx) do tp
    for i in 1:nt, j in 1:nt, k in 1:nt
        PaRSEC.@spawn tp device = :cuda gemm!(INOUT(C[i, j]), IN(A[i, k]), IN(B[k, j]))
    end
end        # host arrays C[i, j] hold the result here
```

- PaRSEC uploads inputs, keeps results on the device between GPU tasks, and the package
  copies them back when a CPU task needs them and before `wait` returns. CPU and GPU tasks
  can be mixed freely on the same arrays.
- PaRSEC reserves most of the free device memory for its own pool. CUDA.jl needs room too
  for temporaries: set, for example, `mca = ("device_cuda_memory_use" => 50,)` (percent).
- The first GPU task of each kind compiles its kernels inside the task.
- **Host memory.** PaRSEC copies tiles from pageable memory by default; each GPU's driving
  thread makes its own copies. `PaRSEC.pin(ctx, arrays)` page-locks arrays for the life of
  the context, which makes the copies asynchronous: do it once, before the work, for arrays
  that are used in many taskpools. Registering memory holds up every GPU while it runs and
  costs more with each GPU (on A100s, 3.3 ms per 32 MB tile with one GPU, 14.5 ms with
  eight), so registering inside the task graph (`PaRSEC.init(pin = true)`, which page-locks
  each array on first GPU use for the life of its taskpool) is slower end to end than
  leaving memory pageable.
- **Placement.** Without advice PaRSEC runs a GPU task where the data it writes already is,
  or on the least loaded GPU. `PaRSEC.prefer_gpu!(tp, x, gpu)` pins the tasks that write `x`
  to one GPU; a 2D-cyclic map of the tiles of a matrix over the GPUs, as DPLASMA uses, keeps
  the load even and each tile in one place.
- **Priorities.** `PaRSEC.@spawn tp priority = p f(...)` orders ready tasks. Raising the
  tasks on the critical path (the next panel of a factorization) keeps several GPUs busy;
  `benchmark/compare/parsecjl.jl` uses DPLASMA's Cholesky priorities.
- **Kernels.** CUDA.jl's cuBLAS wrappers upload the scalar arguments (α, β) on every call,
  and `CUSOLVER.potrf!` reads its status word back, which blocks the thread that drives the
  GPU. `benchmark/compare/gpu_kernels.jl` shows calls without either.
- **One GPU is used by default.** `PaRSEC.init(gpus = :all)` enables all of them, and is
  correct when every array is always used on the same device (independent chains of
  tasks are distributed evenly). With arbitrary graphs PaRSEC (4.0.2411 and master) can give
  a task stale data, see [PaRSEC issues](#parsec-issues-this-package-knows-about).

## MPI

`PaRSEC.init` initializes MPI if needed. There are two kinds of tracked data under `mpiexec`:

**Plain arrays are local to the rank that creates them.** Every rank runs its own tasks on
its own arrays; use MPI.jl between taskpools to exchange results.

**Tiles of a `TileCollection` have one owner rank and PaRSEC moves them.**

```julia
c = PaRSEC.TileCollection{Float64}(ctx, (nb, nb), ntiles)   # tile i belongs to rank (i-1) % nranks
                                                            # or pass owner = i -> rank
PaRSEC.taskpool(ctx) do tp
    for i in 1:ntiles
        PaRSEC.@spawn tp fill!(OUT(c[i]), i)                    # runs on the owner of tile i
    end
    for i in 2:ntiles
        PaRSEC.@spawn tp axpy!(INOUT(c[i]), IN(c[i - 1]), 1.0)  # tile i-1 is sent if needed
    end
end
for i in 1:ntiles
    PaRSEC.islocal(c[i]) && @show i, sum(PaRSEC.localdata(c[i]))
end
close(c)
```

- A task runs on the rank that owns the first tile it writes (the first it reads if it
  writes none). The body receives ordinary `Array`s.
- **Every rank must insert the same tasks in the same order.** That is how the ranks agree
  on the task graph; untracked arguments are whatever each rank passed.
- `wait`/`close` return every tile to its owner. `PaRSEC.localdata(c[i])` is the owner's
  array, for use outside of tasks.
- With several ranks a task tracks either tiles or plain arrays, not both. GPU tasks on
  tiles are not supported yet.
- With Open MPI built on UCX, export `UCX_ERROR_SIGNALS=SIGILL,SIGBUS,SIGFPE` before
  starting Julia if the process dies with `Caught signal 11` inside `libucs`: UCX
  otherwise treats the signal Julia uses for garbage collection as a crash.

## Profiling

```julia
PaRSEC.profile!(true)
PaRSEC.taskpool(ctx) do tp ... end
prof = PaRSEC.profile_summary()     # prof.tasks: (name, count, seconds) per task name
                                    # prof.threads: (thread, count, seconds) per worker
```

`sum(seconds) / (nthreads × wall time)` is the share of the run the workers spent inside
task bodies. `mca = ("device_show_statistics" => 1,)` makes PaRSEC print, at `finalize`,
how much data each device received and sent.

## Options

```julia
ctx = PaRSEC.init(nthreads = 16,              # default: all cores of the process
                  gpus = 1,                   # 0, an integer, or :all
                  mca = ("device_cuda_memory_use" => 50,))   # any PaRSEC MCA parameter
PaRSEC.nranks(ctx); PaRSEC.myrank(ctx); PaRSEC.ngpus(ctx); PaRSEC.version()
```

PaRSEC binds its threads, including the calling thread, to cores.

## Low-level API

`PaRSEC.LibPaRSEC` contains Clang.jl-generated bindings for PaRSEC's C API, one file per
PaRSEC major.minor in `src/bindings/` (`gen/README.md` explains how to generate one for a
new version, and `gen/check_layout.jl` compares the struct layouts with the C compiler's).
MPI handle types come from MPI.jl, so the same file serves MPICH- and Open MPI-style ABIs.

## PaRSEC issues this package knows about

Found while testing; reproducers are in [`docs/parsec-issues/`](docs/parsec-issues/README.md).

| Issue | v4.0.2411 | `master` (4.1) | In this package |
|---|---|---|---|
| DTD lets a writer run before an earlier-inserted reader | yes (`min5.c`) | fixed | writers wait for earlier readers |
| Crash in `parsec_taskpool_wait` when the last task finishes as the wait starts | yes (`min5.c`) | fixed (ICLDisco/parsec#830) | that function is not used |
| `parsec_init` after `parsec_fini` crashes | yes (`reinit.c`) | yes; fix proposed in QingleiCao/parsec#1 | a second `init` is an error |
| With 2 GPUs a reader gets a stale copy of data the other GPU wrote | yes (`min4gpu.c`) | yes; reported as [ICLDisco/parsec#878](https://github.com/ICLDisco/parsec/issues/878) | one GPU by default |
| A DTD taskpool overflows at its 25th task class | yes | checked | classes are shared past 16 names, error at the limit |

## Tests

```
julia --project -e 'using Pkg; Pkg.test()'
```

The suite has three parts: CPU (`test/cpu.jl`), MPI (`mpi_rank.jl`, `mpi_dist.jl`, each run
under `mpiexec` with 1–4 ranks) and GPU (`test/cuda.jl`). `PARSEC_TEST_THREADS` sets the
PaRSEC thread count. `PARSEC_TEST_MPI=false` and
`PARSEC_TEST_CUDA=false` skip the multi-rank and GPU parts. The GPU part also skips itself,
printing `GPU TESTS SKIPPED`, when CUDA.jl or a GPU is missing; `PARSEC_TEST_CUDA=true`
turns that into a failure. `PARSEC_TEST_GPUS=all` runs the GPU tests on all devices.

## Benchmarks

`benchmark/` holds scripts for tiled Cholesky with the profiler (`cholesky_cpu.jl`), the
cost of an empty task against the same task inserted from C (`overhead.jl`,
`dtd_overhead.c`), GEMM chains on 1–8 GPUs (`gemm_gpu.jl`) and a tile chain across ranks
(`dist_chain.jl`). `benchmark/compare/` compares PaRSEC.jl with DPLASMA and Dagger.jl on
tiled Cholesky and GEMM on CPUs and 1–8 GPUs (`parsecjl.jl`, `dagger.jl` and the `run_*.sh`
drivers), and runs Cholesky over MPI ranks with a `TileCollection` (`dist_cholesky.jl`,
`run_dist.sh`); on three 16-core nodes it ran at the speed of DPLASMA's own Cholesky.

Single runs with PaRSEC 4.0.2411 on 2 × EPYC 7742 and 8 × A100-80GB, for orientation:

| | |
|---|---|
| Tiled Cholesky, n = 16,384, 32 × 32 tiles | 34.5 s on 1 thread, 2.66 s on 16, 1.75 s on 32 |
| Share of worker time inside task bodies | 99.9% (1 thread), 96% (16), 94% (32) |
| Empty task with one `INOUT` argument | 1.8 µs from Julia, 0.33 µs from C DTD |
| GEMM chains, 4096² tiles | 14.9 TFlop/s on 1 GPU (bare CUBLAS: 16–17.5), 56.7 on 8 |
| Tile chain across 2 ranks, shared memory | 0.09 ms per hop for 8 KiB tiles, about 2 GB/s for 64 MiB |
