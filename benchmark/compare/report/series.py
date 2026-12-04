"""Which measurements make up each PaRSEC.jl series of the report, shared by figures.py,
profile_figs.py and results_text.py. Every PaRSEC.jl number comes from one job on the final
code (run_final4.sh, sections final4*); DPLASMA and Dagger.jl come from the campaign
(run_campaign.sh), on the same node with the same libraries.

  pageable  end to end with host memory left pageable (the default): lean kernels,
            DPLASMA's tile placement on several GPUs and its priorities, each tile written
            back after its last write; GEMM in a staggered order
  pinned    the same with the matrix page-locked by PaRSEC.pin before the timer, as
            DPLASMA's factorization time assumes"""
import os

FIN = os.environ.get("REPORT_FINAL", "final4")      # section prefix of the final job
SERIES = {
    "pageable": {
        "gpu1": [(FIN + "chol", "prio+wb+nopin+lean"), (FIN + "chol", "place+prio+wb+nopin+lean")],
        "mg": [(FIN + "chol", "place+prio+wb+nopin+lean")],
        "gemm": [(FIN + "gemm", "place+wb+stagger+nopin+lean")],
    },
    "pinned": {
        "gpu1": [(FIN + "chol", "prepin+prio+wb+lean"), (FIN + "chol", "place+prepin+prio+wb+lean")],
        "mg": [(FIN + "chol", "place+prepin+prio+wb+lean")],
        "gemm": [(FIN + "gemm", "place+prepin+wb+stagger+lean")],
    },
}
LABEL = {"pageable": "PaRSEC.jl, pageable memory (default)", "pinned": "PaRSEC.jl, pinned with PaRSEC.pin"}


def pick(df, series, kind, **kw):
    """Rows of the first candidate of `series`/`kind` measured for the configuration `kw`."""
    for section, variant in SERIES[series][kind]:
        d = df[(df.section == section) & (df.system == "PaRSEC.jl") & (df.variant == variant)]
        for k, v in kw.items():
            d = d[d[k] == v]
        if len(d):
            return d
    return df.iloc[0:0]


def assemble(df, series, kind, configs):
    """Concatenate pick() over `configs` (a list of dicts), labelled with the series name."""
    import pandas as pd
    parts = [pick(df, series, kind, **c) for c in configs]
    out = pd.concat(parts) if parts else df.iloc[0:0]
    return out.assign(system=LABEL[series])


def latest(name, nsys_dir=None):
    """Stem of the trace of the final job: <FIN>_<name>."""
    return f"{FIN}_{name}"
