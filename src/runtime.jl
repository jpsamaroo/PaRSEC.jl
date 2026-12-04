# Low-level plumbing shared by the high-level layer: library handles, constants,
# GC-safe regions and the invocation table.

const L = LibPaRSEC

"Maximum number of tracked (`IN`/`OUT`/`INOUT`) arguments of one task."
const MAX_FLOWS = 16

# PaRSEC DTD stores task classes of a taskpool in a fixed array of 25 entries and does not
# check for overflow in release builds. One entry is the built-in flush class.
const DTD_MAX_TASK_CLASSES = 25
const MAX_NAMED_CLASSES = 16

const _unpack_args_ptr = Ref{Ptr{Cvoid}}(C_NULL)
const _insert_task_ptr = Ref{Ptr{Cvoid}}(C_NULL)
const _nb_devices_ptr  = Ref{Ptr{UInt32}}(C_NULL)
const _dtd_threshold_ptr = Ref{Ptr{Cint}}(C_NULL)

const OP_INPUT    = Cint(L.PARSEC_INPUT)
const OP_OUTPUT   = Cint(L.PARSEC_OUTPUT)
const OP_INOUT    = Cint(L.PARSEC_INOUT)
const OP_VALUE    = Cint(L.PARSEC_VALUE)
const OP_AFFINITY = Cint(L.PARSEC_AFFINITY)
const OP_PUSHOUT  = Cint(L.PARSEC_PUSHOUT)
const ARG_END     = Cint(L.PARSEC_DTD_ARG_END)
const BY_REF      = Clong(L.PASSED_BY_REF)
const DEV_CPU     = Cint(L.PARSEC_DEV_CPU)
const DEV_CUDA    = Cint(L.PARSEC_DEV_CUDA)
const HOOK_DONE   = Cint(L.PARSEC_HOOK_RETURN_DONE)
const HOOK_AGAIN  = Cint(L.PARSEC_HOOK_RETURN_AGAIN)

function _init_runtime!()
    handle = Libdl.dlopen(PaRSEC_jll.libparsec_path)
    _unpack_args_ptr[] = Libdl.dlsym(handle, :parsec_dtd_unpack_args)
    _insert_task_ptr[] = Libdl.dlsym(handle, :parsec_dtd_insert_task_with_task_class)
    _nb_devices_ptr[]  = Ptr{UInt32}(Libdl.dlsym(handle, :parsec_nb_devices))
    _dtd_threshold_ptr[] = Ptr{Cint}(Libdl.dlsym(handle, :parsec_dtd_threshold_size))
    return nothing
end

"""
    PaRSEC.version() -> VersionNumber

Version of the PaRSEC library that is loaded.
"""
function version()
    major = Ref{Cint}(0); minor = Ref{Cint}(0); release = Ref{Cint}(0)
    L.parsec_version(major, minor, release)
    return VersionNumber(major[], minor[], release[])
end

"Version of PaRSEC the bindings in `LibPaRSEC` were generated from."
const BINDINGS_VERSION = VersionNumber(L.PARSEC_VERSION_MAJOR, L.PARSEC_VERSION_MINOR,
                                       L.PARSEC_VERSION_RELEASE)

# ─── GC-safe regions ─────────────────────────────────────────────────────────
#
# PaRSEC worker threads run Julia task bodies and may trigger a collection. The
# collector then needs every Julia thread at a safepoint. A thread that sits in a
# blocking C call (waiting for a taskpool, inserting into a full window) never
# reaches one unless it has declared itself GC-safe first, so every such call is
# bracketed with these two functions.

@inline _gc_safe_enter() = ccall(:jl_gc_safe_enter, Int8, ())
@inline _gc_safe_leave(state::Int8) = ccall(:jl_gc_safe_leave, Cvoid, (Int8,), state)

# ─── C struct layouts ────────────────────────────────────────────────────────
#
# Byte offset of field `name` in the C struct `T` of the generated bindings.
# Clang.jl emits a struct either with real Julia fields or, when it contains a
# union, a bitfield or an over-aligned member, as a byte blob with a `getproperty`
# on `Ptr{T}`. Which form a struct gets can change between PaRSEC versions, so
# both are handled here and nothing else in the package looks at layouts directly.
function _offsetof(::Type{T}, name::Symbol) where {T}
    hasfield(T, name) && return Int(fieldoffset(T, Base.fieldindex(T, name)))
    return Int(UInt(getproperty(Ptr{T}(C_NULL), name)))
end

