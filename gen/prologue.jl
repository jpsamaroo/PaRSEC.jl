# ─── Types of the libraries PaRSEC is built on ───────────────────────────────
#
# The generator does not emit declarations of MPI, hwloc or CUDA (gen/generator.jl treats
# their headers as system headers). The names PaRSEC's own declarations refer to are
# defined here; the generator stops with an error if one is missing.

# MPI. The size and representation of an MPI handle depend on the MPI ABI: an `int` with
# MPICH, a pointer with Open MPI, an integer of pointer size with MPItrampoline. MPI.jl
# defines the types for the ABI it is configured for (MPIPreferences), which must be the
# ABI libparsec was built against.
using MPI: MPI

const MPI_Comm = MPI.API.MPI_Comm
const MPI_Datatype = MPI.API.MPI_Datatype
const MPI_Errhandler = MPI.API.MPI_Errhandler
const MPI_File = MPI.API.MPI_File
const MPI_Group = MPI.API.MPI_Group
const MPI_Info = MPI.API.MPI_Info
const MPI_Message = MPI.API.MPI_Message
const MPI_Op = MPI.API.MPI_Op
const MPI_Request = MPI.API.MPI_Request
const MPI_Win = MPI.API.MPI_Win
const MPI_Status = MPI.API.MPI_Status
const MPI_Aint = MPI.API.MPI_Aint
const MPI_Count = MPI.API.MPI_Count
const MPI_Offset = MPI.API.MPI_Offset
const MPI_Fint = MPI.API.MPI_Fint

# Predefined MPI datatypes, which the `parsec_datatype_*_t` and `PARSEC_DATATYPE_*`
# macros expand to. With some MPI libraries these are addresses of symbols rather than
# compile-time constants, so each one is a `Ref{MPI_Datatype}` that MPI.jl fills when it
# is loaded: read the handle with `parsec_datatype_double_t[]`.
# (`MPI_LONG_DOUBLE` is absent: MPI.jl does not define it for every ABI.)
const MPI_DATATYPE_NULL = MPI.API.MPI_DATATYPE_NULL
const MPI_PACKED = MPI.API.MPI_PACKED
const MPI_INT = MPI.API.MPI_INT
const MPI_INT8_T = MPI.API.MPI_INT8_T
const MPI_INT16_T = MPI.API.MPI_INT16_T
const MPI_INT32_T = MPI.API.MPI_INT32_T
const MPI_INT64_T = MPI.API.MPI_INT64_T
const MPI_UINT8_T = MPI.API.MPI_UINT8_T
const MPI_UINT16_T = MPI.API.MPI_UINT16_T
const MPI_UINT32_T = MPI.API.MPI_UINT32_T
const MPI_UINT64_T = MPI.API.MPI_UINT64_T
const MPI_FLOAT = MPI.API.MPI_FLOAT
const MPI_DOUBLE = MPI.API.MPI_DOUBLE
const MPI_C_COMPLEX = MPI.API.MPI_C_COMPLEX
const MPI_C_DOUBLE_COMPLEX = MPI.API.MPI_C_DOUBLE_COMPLEX

# hwloc: PaRSEC only passes CPU sets around, as pointers to an opaque bitmap.
const hwloc_bitmap_t = Ptr{Cvoid}
const hwloc_cpuset_t = hwloc_bitmap_t

# CUDA: `cudaStream_t` and `cudaEvent_t` are pointers to opaque driver objects.
const cudaStream_t = Ptr{Cvoid}
const cudaEvent_t = Ptr{Cvoid}

# ─── C names that the translated macros use ──────────────────────────────────

# C type aliases used in macro constant definitions
# These are needed because Clang.jl macros emit C type names as-is
const uint8_t = UInt8
const uint16_t = UInt16
const uint32_t = UInt32
const uint64_t = UInt64
const int8_t = Int8
const int16_t = Int16
const int32_t = Int32
const int64_t = Int64
const uintptr_t = UInt == UInt64 ? UInt64 : UInt32
const intptr_t = Int == Int64 ? Int64 : Int32

# C standard limit macros from <limits.h> and <stdint.h>
const INT_MAX = typemax(Int32)
const INT_MIN = typemin(Int32)
const UINT_MAX = typemax(UInt32)
const LONG_MAX = typemax(Clong)
const LONG_MIN = typemin(Clong)
const ULONG_MAX = typemax(Culong)
const INT8_MAX = typemax(Int8)
const INT16_MAX = typemax(Int16)
const INT32_MAX = typemax(Int32)
const INT64_MAX = typemax(Int64)
const UINT8_MAX = typemax(UInt8)
const UINT16_MAX = typemax(UInt16)
const UINT32_MAX = typemax(UInt32)
const UINT64_MAX = typemax(UInt64)
const SIZE_MAX = typemax(Csize_t)
