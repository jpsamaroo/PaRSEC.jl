"""Design part of the report (independent of the measurements)."""
from pdfkit import *

def design_section():
    s = []
    s.append(P("2  Design", h1))
    s.append(P(
        "PaRSEC.jl lets a Julia program insert ordinary Julia functions as PaRSEC tasks. The program "
        "declares how each task uses its array arguments (<font face='Courier'>IN</font>, "
        "<font face='Courier'>OUT</font>, <font face='Courier'>INOUT</font>); PaRSEC's Dynamic Task "
        "Discovery (DTD) interface derives the dependencies from those declarations, runs independent "
        "tasks in parallel on its worker threads, moves data to GPUs and between MPI ranks, and returns "
        "results to the arrays. The package is about 2,200 lines of Julia on top of 6,800–7,700 lines of "
        "generated C bindings."))
    s.append(figure("fig_architecture.png",
        "<b>Figure 1.</b> Layers of PaRSEC.jl. User code talks only to the high-level layer (blue). The CUDA "
        "extension (orange) is loaded when CUDA.jl is. The generated bindings (green) cover PaRSEC's C API; "
        "the high-level layer uses a few dozen of their functions and struct offsets."))
    s.append(P("2.1  Life of a task", h2))
    s.append(P(
        "A task is inserted in six steps (Figure 2). The central decision is in step 4: the task body does "
        "not receive the Julia array that was passed to <font face='Courier'>@spawn</font> but a view of "
        "<i>PaRSEC's</i> copy of it, wherever PaRSEC has put that copy: host memory for a CPU task, device "
        "memory (as a <font face='Courier'>CuArray</font>) for a GPU task, a buffer received from another "
        "rank for a distributed tile. This is what lets the same insertion code run on CPUs, on GPUs and across "
        "ranks, and it is the main change from the original prototype, which passed the captured Julia "
        "objects and therefore could not use PaRSEC's data movement."))
    s.append(figure("fig_task_life.png",
        "<b>Figure 2.</b> Life of a task. Steps 1–3 run on the Julia thread that inserts; PaRSEC orders the "
        "task by its data accesses; steps 4–5 run on a PaRSEC worker thread (CPU tasks) or the thread that "
        "drives a GPU (GPU tasks); step 6 is <font face='Courier'>wait</font> or <font face='Courier'>close</font>."))
    s.append(P("2.2  Design decisions", h2))
    rows = [["Decision", "Why", "Cost"],
        ["Task bodies get views of PaRSEC's data copies",
         "GPU and distributed execution need the body to work on the copy PaRSEC moved",
         "a wrapper object per tracked argument per task"],
        ["The C task carries only an 8-byte id; the closure stays in a Julia table",
         "arbitrary Julia functions and arguments, no serialization; one generated C hook per number of tracked arguments",
         "one slot of a lock-free ring per task: a compare-and-swap to insert, an atomic store when it runs"],
        ["One task class per (name, access modes, device)",
         "PaRSEC fixes the access mode of each flow per class and uses it for GPU transfers",
         "DTD allows 23 classes per taskpool; later names share classes"],
        ["The inserting thread never blocks inside PaRSEC: <font face='Courier'>wait</font> polls and yields",
         "task bodies run on PaRSEC's threads; Julia I/O, timers and CUDA.jl's kernel compiler need Julia's "
         "event loop, which only runs on Julia's own threads",
         "a polling loop on one core while waiting"],
        ["Exceptions are stored, never thrown into C",
         "an exception crossing PaRSEC's C frames corrupts the runtime",
         "after a failure the remaining tasks are skipped; the first error is rethrown by wait"],
        ["GPU: one CUDA.jl stream paired with each PaRSEC stream, ordered by two events reused by every task",
         "CUDA.jl does not let its arrays run on streams it does not own; pairing keeps PaRSEC's concurrency",
         "an event record and wait on each side of a GPU task"],
        ["GPU: CUDA.jl's task-local state (context, stream, cuBLAS and cuSOLVER handles) kept per PaRSEC stream",
         "with state per worker thread, every (worker, GPU) pair would create its own library handles during the run",
         "one set of handles per PaRSEC stream, made on first use"],
        ["GPU: host memory stays pageable unless the program calls <font face='Courier'>PaRSEC.pin</font>",
         "registering memory stalls every GPU and costs more per GPU (section 5.3); each GPU's thread makes its "
         "own pageable copies",
         "copies are synchronous for the GPU's driving thread; <font face='Courier'>PaRSEC.pin</font> makes them "
         "asynchronous for arrays page-locked once"],
        ["GPU placement and order are the application's: <font face='Courier'>PaRSEC.prefer_gpu!</font>, "
         "<font face='Courier'>priority</font>",
         "PaRSEC's default places a task where its data is, or on the least loaded GPU, and runs ready tasks in "
         "insertion order",
         "two calls in the application; DPLASMA's map and priorities are a few lines"],
        ["GPU: <font face='Courier'>INOUT(x; writeback = true)</font> copies a result back to the host right after "
         "the task",
         "otherwise all copies back start when the taskpool waits, as one burst; DPLASMA writes each tile back after "
         "its last write",
         "the application marks the last write of each array"],
        ["<font face='Courier'>PaRSEC.copy_tiles</font>, <font face='Courier'>zeros_tiles</font>: arrays first "
         "written by PaRSEC's workers, one task each",
         "Linux places a page on the NUMA domain of the thread that first writes it; tiles written by Julia sit on "
         "few domains (section 5.1)",
         "one extra taskpool; only arrays above about 128 KB benefit"],
        ["Bindings generated per PaRSEC version, MPI types from MPI.jl",
         "struct layouts change between PaRSEC releases; MPI handles differ between MPI ABIs",
         "one 7k-line file per supported PaRSEC minor version"],
    ]
    s.append(table(rows, widths=[1.95 * inch, 2.75 * inch, 1.8 * inch],
                   caption="<b>Table 2.</b> Design decisions of the high-level layer."))
    s.append(P("2.3  What the user writes", h2))
    s.append(P("The Cholesky factorization used throughout section 4 is, apart from the kernels, the following "
               "Julia code. The same code runs on a GPU by adding <font face='Courier'>device = :cuda</font> and "
               "giving the kernels <font face='Courier'>CuArray</font> methods (cuSOLVER and cuBLAS calls).", body))
    s.append(Paragraph(
        "PaRSEC.taskpool(ctx) do tp<br/>"
        "&nbsp;&nbsp;for k in 1:nt<br/>"
        "&nbsp;&nbsp;&nbsp;&nbsp;PaRSEC.@spawn tp potrf!(INOUT(L[k, k]))<br/>"
        "&nbsp;&nbsp;&nbsp;&nbsp;for m in k+1:nt; PaRSEC.@spawn tp trsm!(INOUT(L[m, k]), IN(L[k, k])); end<br/>"
        "&nbsp;&nbsp;&nbsp;&nbsp;for j in k+1:nt<br/>"
        "&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;PaRSEC.@spawn tp syrk!(INOUT(L[j, j]), IN(L[j, k]))<br/>"
        "&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;for m in j+1:nt; PaRSEC.@spawn tp gemm!(INOUT(L[m, j]), IN(L[m, k]), IN(L[j, k])); end<br/>"
        "&nbsp;&nbsp;&nbsp;&nbsp;end<br/>&nbsp;&nbsp;end<br/>end&nbsp;&nbsp;&nbsp;# all tasks done, results in L", code))
    s.append(P("Dagger.jl's version is the same loop inside <font face='Courier'>Dagger.spawn_datadeps()</font> "
               "with <font face='Courier'>Dagger.@spawn</font>; DPLASMA's DTD version is the same loop in C with "
               "<font face='Courier'>parsec_dtd_insert_task</font>; DPLASMA's PTG version is a compiled "
               "parameterized task graph, which needs no insertion at run time.", body))
    return s
