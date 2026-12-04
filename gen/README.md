# Generating the low-level bindings

`src/bindings/LibPaRSEC_<major>.<minor>.jl` is generated with
[Clang.jl](https://github.com/JuliaInterop/Clang.jl) from the headers of an installed PaRSEC.
Do not edit these files by hand. There is one file per PaRSEC major.minor, because struct
layouts change between them; `src/PaRSEC.jl` includes the one that matches the library
`PaRSEC_jll` provides. To support a new PaRSEC version, run the generator against its
headers and commit the new file.

| file | purpose |
| --- | --- |
| `generator.jl` | runs Clang.jl and writes the bindings file |
| `generator.toml` | Clang.jl options, and names that are not emitted |
| `prologue.jl` | copied to the top of the module: the MPI, hwloc and CUDA types |
| `headers.jl` | finds the include directories (used by both scripts) |
| `check_layout.jl` | compares generated struct layouts with the C compiler's |

## Running

The environment in this directory needs `PaRSEC_jll`. Until it is registered, add it by
path (`Pkg.develop(path = "...")`) before `Pkg.instantiate()`.

```sh
julia --project=gen -e 'using Pkg; Pkg.instantiate()'
CUDA_HOME=/path/to/cuda julia --project=gen gen/generator.jl
julia --project=gen gen/check_layout.jl
```

Generate from a PaRSEC install built **with CUDA support**. Its public headers are those
of a CPU-only install plus `parsec/mca/device/cuda/`, which declares
`parsec_cuda_exec_stream_t` and `parsec_device_cuda_module_t`; `src/hooks.jl` reads the
CUDA stream and the device index through these two structs. The resulting bindings also
serve a CPU-only library: the CUDA functions are simply absent from it, and a `ccall` to
one fails when it is called, not when the package is loaded.

Header locations come from the loaded packages. Each can be overridden:

| headers | default | override |
| --- | --- | --- |
| PaRSEC | `PaRSEC_jll.artifact_dir/include` | `PARSEC_INCLUDE_DIR` |
| MPI | `include` next to `MPI.API.libmpi` | `MPI_INCLUDE_DIR` |
| hwloc | `Hwloc_jll.artifact_dir/include` | `HWLOC_INCLUDE_DIR` |
| CUDA toolkit | `CUDA_INCLUDE_DIR`, else `$CUDA_HOME/include` (also `CUDA_PATH`, `CUDA_ROOT`), else next to `nvcc` on `PATH` | |

The CUDA toolkit headers are needed only when the PaRSEC install has the CUDA device
headers; the generator stops with an error if it then finds no `cuda.h`.
`PARSEC_BINDINGS_OUTPUT=file.jl` writes the bindings to another file.

## What is emitted

Only declarations from PaRSEC's own headers. The MPI, hwloc, CUDA and libc include
directories are passed as `-isystem`, which Clang.jl treats as system directories: it
parses them, and emits one of their declarations only if a PaRSEC declaration depends on
it.

- **libc**: the few types PaRSEC structs embed by value are emitted (`pthread_mutex_t`,
  `pthread_cond_t`, `pthread_t`, `struct timespec`, `off_t`), because the struct layouts
  need them.
- **MPI, hwloc, CUDA**: nothing is emitted. `prologue.jl` defines the names PaRSEC's
  declarations use. MPI types are aliases of MPI.jl's (`MPI.API.MPI_Datatype`, ...), which
  follow the MPI ABI that MPI.jl is configured for. `hwloc_cpuset_t`, `cudaStream_t` and
  `cudaEvent_t` are `Ptr{Cvoid}`.
- `parsec_datatype_int_t`, `PARSEC_DATATYPE_NULL` and the other MPI datatype macros are
  `Ref{MPI_Datatype}` (MPI.jl fills them when it is loaded): read the handle with `[]`.
- Not emitted (`generator.toml`): `parsec_datatype_long_double_t`, and the macros of
  `parsec_config.h` that describe the build machine (`CMAKE_PARSEC_C_*`,
  `PARSEC_INSTALL_PREFIX`, `PARSEC_COMPILE_DATE`, `PARSEC_GIT_DIRTY`).

The generator stops with an error when

- a header does not compile (Clang.jl would otherwise carry on with `int` for every
  unknown type; this is why each header is parsed after a small prelude of PaRSEC headers),
- the generated code uses an MPI, hwloc or CUDA name that `prologue.jl` does not define,
- the generated module does not load.

## What depends on the build

The bindings are generated for one platform and one PaRSEC configuration:

- **Platform**: `x86_64-linux-gnu`. Sizes of libc types (`pthread_mutex_t` is 40 bytes)
  and all literal offsets are those of this platform.
- **PaRSEC configuration**: struct members and functions under `#if` follow the
  `parsec_config.h` of the install used (MPI and hwloc enabled, no `PARSEC_PROF_TRACE`,
  no `PARSEC_DEBUG_PARANOID`, ...). A library configured differently can have other
  layouts; `check_layout.jl` against its headers tells.
- **MPI ABI**: plain structs get their layout from Julia, with MPI.jl's handle type, so
  they follow the ABI. For unions, structs with unions or bit fields, and nested anonymous
  structs, Clang.jl writes sizes and offsets as literals. The generator lists the ones
  that hold an MPI handle by value (currently `parsec_cst_or_fct_datatype_u`,
  `parsec_comm_desc_s`, `dep_cmd_u`, `dep_cmd_item_s` and two members of `dep_cmd_u`).
  On x86_64 their layout is the same for `int` handles (MPICH) and pointer-size handles
  (Open MPI, MPItrampoline), because each handle is followed by an 8-byte aligned member.
  To check this again, generate against the headers of another MPI and compare:

  ```sh
  MPI_INCLUDE_DIR=/path/to/openmpi/include PARSEC_BINDINGS_OUTPUT=/tmp/other.jl \
      julia --project=gen gen/generator.jl
  diff <(sed 's/##Ctag#[0-9]*/#/g' src/bindings/LibPaRSEC_4.0.jl) <(sed 's/##Ctag#[0-9]*/#/g' /tmp/other.jl)
  ```

  (The `sed` removes the numbers Clang.jl gives to anonymous types.)

## Layout check

`check_layout.jl` compiles a small C program with `gcc` (or `$CC`) against the same
headers and compares `sizeof` and `offsetof` with the generated Julia layouts, for the
structs the high-level layer reads directly and for structs that hold an MPI handle. It
prints a table and exits with status 1 on any mismatch. Run it after each generation,
and in an environment whose MPI.jl is configured for another MPI to confirm the bindings
for that ABI. With a PaRSEC install without CUDA headers the CUDA structs are reported
as skipped.
