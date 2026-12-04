"""Experimental setup and method sections (no measurements)."""
from pdfkit import *

def setup_section(dist=False):
    s = [P("3  Experimental setup", h1)]
    s.append(P(("All measurements except the distributed runs of section 4.5" if dist else "All measurements") +
               " were made on one node, <b>guyot</b>, reserved exclusively for the runs "
               "(Slurm <font face='Courier'>--exclusive</font>), with every system using the same BLAS, the "
               "same CUDA libraries and, for the three PaRSEC-based systems, the same PaRSEC library." +
               (" The distributed runs used up to three CPU nodes of another partition, described in section 4.5."
                if dist else "")))
    rows = [["", ""],
        ["CPU", "2 × AMD EPYC 7742 (2 × 64 cores, 2 hardware threads per core, 2.25 GHz base)"],
        ["GPUs", "8 × NVIDIA A100-SXM4-80GB (FP64 peak 9.7 TFlop/s, 19.5 with tensor cores), driver 580.65"],
        ["Memory", "2 TB DDR4"],
        ["BLAS / LAPACK (CPU)", "Intel oneMKL 2024.2.2, sequential, for all four systems (Julia forwards its BLAS calls to "
                                "the same libmkl_rt through libblastrampoline)"],
        ["GPU libraries", "CUDA 12.6.2: cuBLAS 12.6.3, cuSOLVER 11.7.1 for all systems (CUDA.jl is set to the local toolkit)"],
        ["PaRSEC", "master at 5c9d02e (2026-12-01), RelWithDebInfo; used by PaRSEC.jl and both DPLASMA variants. "
                   "PaRSEC.jl's runs on this node use the same commit plus the fix for ICLDisco/parsec#878 "
                   "(QingleiCao/parsec#36), which matters only on several GPUs"],
        ["DPLASMA", "master at 5b2137e (2026-11-12), Release, double precision, CUDA for sm_80"],
        ["Julia", "1.12.7; PaRSEC.jl at commit 240d655 (this work), CUDA.jl 6.5.1; Dagger.jl 0.18.17, DaggerGPU.jl 0.2.1, "
                  "CUDA.jl 5.11.3"],
        ["MPI", "MPICH 5.0.3 (MPICH_jll); one process on this node, one per node in section 4.5"],
    ]
    s.append(table(rows, widths=[1.45 * inch, 5.05 * inch], header=False,
                   caption="<b>Table 3.</b> Hardware and software."))
    s.append(P("3.1  Systems compared", h2))
    rows = [["System", "How the Cholesky factorization is expressed", "What it measures"],
        ["<b>PaRSEC.jl</b>", "Julia loop with <font face='Courier'>PaRSEC.@spawn</font> (section 2.3); Julia kernels "
         "calling MKL or cuBLAS/cuSOLVER", "this package: PaRSEC DTD driven from Julia"],
        ["<b>DPLASMA (DTD)</b>", "the same loop in C (<font face='Courier'>testing_dpotrf_dtd</font>), CPU only in this comparison",
         "the same runtime interface without Julia: the cost of the Julia layer"],
        ["<b>DPLASMA (PTG)</b>", "compiled parameterized task graph (<font face='Courier'>testing_dpotrf</font>, "
         "<font face='Courier'>testing_dgemm</font>), CPU and CUDA kernels", "the reference: PaRSEC's best interface"],
        ["<b>Dagger.jl</b>", "the same Julia loop in <font face='Courier'>Dagger.spawn_datadeps()</font>, the same Julia kernels; "
         "default (round-robin) task placement", "another Julia task runtime"],
    ]
    s.append(table(rows, widths=[1.15 * inch, 3.25 * inch, 2.1 * inch],
                   caption="<b>Table 4.</b> The four systems. All run the right-looking tiled Cholesky "
                           "(potrf, trsm, syrk, gemm on tiles) on the same SPD matrix; the GEMM benchmark is "
                           "C += A·B on tiles."))
    s.append(P("3.2  Method", h2))
    s.extend(bullets([
        "Each configuration runs 3 times in one process after an untimed warm-up on a small problem (2 times at "
        "1 thread). Figures and tables give the median of runs 2 and 3, with error bars from the fastest to the "
        "slowest run; the first run is dropped because it can pay one-time costs (memory pools, compilation of "
        "rarely used paths).",
        "GPU kernels: the Julia systems call cuBLAS and cuSOLVER. PaRSEC.jl's benchmark calls cuBLAS in host "
        "pointer mode and cuSOLVER's potrf without reading its status back (\"lean\" kernels): CUDA.jl's wrappers "
        "copy α and β to the GPU on every call and make potrf wait for its status, which stalls the thread that "
        "drives the GPU. Dagger.jl's runs use CUDA.jl's wrappers with α and β kept in GPU memory.",
        "GPU task placement and order: PaRSEC.jl's benchmark gives DPLASMA's 2D-cyclic tile-to-GPU map through "
        "<font face='Courier'>PaRSEC.prefer_gpu!</font>, DPLASMA's Cholesky priorities through "
        "<font face='Courier'>@spawn priority = …</font>, and writes each tile back after its last write "
        "(<font face='Courier'>INOUT(x; writeback = true)</font>); its GEMM starts each GPU's updates at a different "
        "step (section 5.3).",
        "PaRSEC.jl and Dagger.jl time the whole task graph: from the first insertion until all tasks are done and "
        "the results are in the host arrays. DPLASMA (PTG) is reported with its <i>factorization</i> time "
        "(taskpool progress, which includes all host–GPU transfers) and, where it differs, with its whole lifetime "
        "(taskpool creation + progress + destruction); on GPUs the creation re-reserves GPU memory and pins the "
        "matrix (section 4.3).",
        "GFlop/s use n<super>3</super>/3 flops for Cholesky and 2n<super>3</super> for GEMM.",
        "Correctness: the first run of every Julia configuration solves A x = b with the computed factor and "
        "checks ||Ax − b|| / (||A||||x|| + ||b||); DPLASMA's own check (<font face='Courier'>-x</font>) was run on one "
        "configuration of each kind. All checks passed unless marked otherwise.",
        "Threads are pinned: PaRSEC binds its workers to cores; Dagger.jl's Julia threads are pinned with "
        "<font face='Courier'>JULIA_EXCLUSIVE=1</font>. GPU runs use 32 CPU threads and up to 80% of each GPU's "
        "memory for PaRSEC's pool.",
    ]))
    return s

def reproduce_section():
    s = [P("9  Reproducing", h1)]
    s.append(P("Everything is in <font face='Courier'>benchmark/compare/</font> of the repository:"))
    s.append(KeepTogether(Paragraph(
        "parsecjl.jl, parsecjl_numa.jl, dagger.jl, common.jl, gpu_kernels.jl&nbsp;&nbsp;# drivers<br/>"
        "insert_profile.jl, insert_jlprof.jl&nbsp;&nbsp;# cost per task<br/>"
        "dist_cholesky.jl, mpi_pingpong.jl&nbsp;&nbsp;# several nodes<br/>"
        "run_campaign.sh cpu finegrain gpu multigpu gemm profile&nbsp;&nbsp;# DPLASMA and Dagger.jl<br/>"
        "run_final4.sh&nbsp;&nbsp;# PaRSEC.jl: tests, every measurement and trace of this report<br/>"
        "PREFIX=final4dist run_dist.sh pingpong check scaling&nbsp;&nbsp;# several nodes, all three systems<br/>"
        "parse_results.py → results/results.csv<br/>"
        "report/: nsys_extract.py, gpu_bins.py, mgpu_stats.py, reg_costs.py (traces); diagrams.py, figures.py, "
        "profile_figs.py, build_report.py", code)))
    s.append(P("The scripts expect a local PaRSEC and DPLASMA build (PaRSEC_jll is not registered yet) and run "
               "under Slurm on exclusive nodes; the paths at the top of each script select them."))
    return s
