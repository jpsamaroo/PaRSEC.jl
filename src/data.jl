# Data tracked by PaRSEC: access-mode wrappers, registration of Julia memory as
# PaRSEC data, and the data collection that backs a taskpool.

const MODE_IN    = 0x01
const MODE_OUT   = 0x02
const MODE_INOUT = 0x03

"""
    PaRSEC.Access

A task argument tagged with an access mode. Build one with [`IN`](@ref), [`OUT`](@ref) or
[`INOUT`](@ref).
"""
struct Access{T}
    mode::UInt8
    val::T
    extra::Cint          # flags added to this argument on GPU tasks (OP_PUSHOUT)
end

"""
    IN(x)

Declare that a task reads `x`. `x` must be trackable data: an `Array` or a `Ref` whose
element type is `isbits`. Tasks that only read the same data may run concurrently.
"""
IN(x) = Access(MODE_IN, _trackable(x), Cint(0))

"""
    OUT(x; writeback = false)

Declare that a task overwrites `x` without reading its previous content. On a GPU the old
content is not transferred to the device. For `writeback`, see [`INOUT`](@ref).
"""
OUT(x; writeback::Bool = false) = Access(MODE_OUT, _trackable(x), writeback ? OP_PUSHOUT : Cint(0))

"""
    INOUT(x; writeback = false)

Declare that a task reads and modifies `x`. The task runs after every task inserted
earlier that accesses `x`, and before every later one.

On a GPU the result stays in device memory, where later GPU tasks find it, and is copied
back to the host array when a CPU task needs it or when the taskpool waits. With
`writeback = true` it is copied back as soon as this task is done instead. Use it on the
last write of each array: the copies back then overlap with the rest of the work rather
than all happening at the end (DPLASMA's factorizations do the same). On a CPU task it
has no effect.
"""
INOUT(x; writeback::Bool = false) = Access(MODE_INOUT, _trackable(x), writeback ? OP_PUSHOUT : Cint(0))

"""
    VAL(x)

Pass `x` to the task as an ordinary value, with no dependency tracking. Arguments that
are not wrapped at all are treated the same way, so `VAL` is optional; it documents intent.
The task receives the same object, so do not mutate a mutable `x` after inserting the task.
"""
VAL(x) = x

# ─── Trackable host memory ───────────────────────────────────────────────────

_trackable(x) = throw(ArgumentError(
    "IN/OUT/INOUT need an Array or a Ref with isbits elements, got $(typeof(x)). " *
    "Pass other arguments unwrapped (or with VAL)."))

function _trackable(a::Array{T}) where {T}
    isbitstype(T) ||
        throw(ArgumentError("tracked arrays need an isbits element type, got $T"))
    isempty(a) && throw(ArgumentError("an empty array cannot be tracked as PaRSEC data"))
    return a
end

function _trackable(r::Base.RefValue{T}) where {T}
    isbitstype(T) || throw(ArgumentError("tracked Refs need an isbits type, got $T"))
    sizeof(T) > 0 || throw(ArgumentError("a Ref to a zero-size type cannot be tracked"))
    return r
end

_host_pointer(a::Array) = Ptr{Cvoid}(pointer(a))
_host_pointer(r::Base.RefValue{T}) where {T} = Ptr{Cvoid}(Base.unsafe_convert(Ptr{T}, r))
_host_nbytes(a::Array) = Csize_t(sizeof(a))
_host_nbytes(::Base.RefValue{T}) where {T} = Csize_t(sizeof(T))

# The object a CPU task body receives for tracked data whose current copy is at `ptr`.
# PaRSEC hands back the registered host memory for data that never left this process,
# in which case the original Julia object is returned as is.
@inline function _host_view(a::Array{T, N}, ptr::Ptr{Cvoid}) where {T, N}
    ptr == Ptr{Cvoid}(pointer(a)) && return a
    return unsafe_wrap(Array, Ptr{T}(ptr), size(a))::Array{T, N}
end

@inline function _host_view(r::Base.RefValue{T}, ptr::Ptr{Cvoid}) where {T}
    ptr == _host_pointer(r) ||
        error("PaRSEC moved a tracked Ref to a different copy; use a 1-element Array instead")
    return r
end

# ─── Registered data ─────────────────────────────────────────────────────────

mutable struct Datum
    key::UInt64
    object::Any                    # keeps the Julia memory alive
    ptr::Ptr{Cvoid}
    nbytes::Csize_t
    data::Ptr{L.parsec_data_t}
    tile::Ptr{Cvoid}               # DTD tile, C_NULL until first use and after a flush
    gpu_dirty::Bool                # newest version may live on a GPU only
    gpu_used::Bool                 # a GPU task has used it since the last wait
    readers::Threads.Atomic{Int}   # readers inserted since the last writer, not yet finished
    dc::Ptr{Cvoid}                 # PaRSEC data collection the datum belongs to
    flags::Cint                    # flags of every flow on this datum (DTD arena id)
    owner::Int                     # rank that owns the data
    pinned::Any                    # GPU back end's handle of the page-locked host memory,
                                   # `false` if pinning failed, `nothing` if not tried
    preferred::Int                 # PaRSEC device index of the preferred GPU, -1 for none
end

# ─── Data collection ─────────────────────────────────────────────────────────
#
# Each taskpool owns one `parsec_data_collection_t`. Its entries are the Julia
# arrays used by the tasks of that pool; all of them belong to the local rank.
# The C struct is followed by one pointer back to the Julia `Taskpool`.

const _DC = L.parsec_data_collection_t

_dc_field_offset(name::Symbol) = _offsetof(_DC, name)

# Julia object behind a data collection: a `Taskpool` (arrays local to this rank) or a
# `TileCollection` (tiles spread over the ranks).
@inline _dc_object(dc::Ptr{Cvoid}) =
    unsafe_pointer_to_objref(unsafe_load(Ptr{Ptr{Cvoid}}(dc + sizeof(_DC))))

function _dc_rank_of_key(dc::Ptr{Cvoid}, key::UInt64)::UInt32
    obj = _dc_object(dc)
    obj isa TileCollection && return _collection_owner(obj, key)
    return unsafe_load(Ptr{UInt32}(dc + _dc_field_offset(:myrank)))
end

_dc_vpid_of_key(::Ptr{Cvoid}, ::UInt64)::Int32 = Int32(0)

function _dc_data_of_key(dc::Ptr{Cvoid}, key::UInt64)::Ptr{Cvoid}
    obj = _dc_object(dc)
    obj isa TileCollection && return _collection_data!(obj, key)
    tp = obj::Taskpool
    (1 <= key <= length(tp.bykey)) || return C_NULL
    return Ptr{Cvoid}(tp.bykey[key].data)
end

function _dc_key_to_string(::Ptr{Cvoid}, key::UInt64, buffer::Ptr{UInt8}, size::UInt32)::Cint
    (buffer == C_NULL || size == 0) && return Cint(0)
    digits = string(key)
    n = min(ncodeunits(digits), Int(size) - 1)
    for i in 1:n
        unsafe_store!(buffer, codeunit(digits, i), i)
    end
    unsafe_store!(buffer, 0x00, n + 1)
    return Cint(n)
end

const _dc_cfunctions = Ref{NTuple{4, Ptr{Cvoid}}}((C_NULL, C_NULL, C_NULL, C_NULL))

# @cfunction pointers are only valid in the process that creates them, so they are
# built in __init__ rather than stored in the precompiled image.
function _init_dc_callbacks!()
    _dc_cfunctions[] = (
        @cfunction(_dc_rank_of_key, UInt32, (Ptr{Cvoid}, UInt64)),
        @cfunction(_dc_data_of_key, Ptr{Cvoid}, (Ptr{Cvoid}, UInt64)),
        @cfunction(_dc_vpid_of_key, Int32, (Ptr{Cvoid}, UInt64)),
        @cfunction(_dc_key_to_string, Cint, (Ptr{Cvoid}, UInt64, Ptr{UInt8}, UInt32)),
    )
    return nothing
end

function _dc_create(nodes::Integer, rank::Integer)
    dc = Libc.calloc(1, sizeof(_DC) + sizeof(Ptr{Cvoid}))
    dc == C_NULL && throw(OutOfMemoryError())
    L.parsec_data_collection_init(Ptr{_DC}(dc), Cint(nodes), Cint(rank))
    rank_of_key, data_of_key, vpid_of_key, key_to_string = _dc_cfunctions[]
    unsafe_store!(Ptr{Ptr{Cvoid}}(dc + _dc_field_offset(:rank_of_key)), rank_of_key)
    unsafe_store!(Ptr{Ptr{Cvoid}}(dc + _dc_field_offset(:data_of_key)), data_of_key)
    unsafe_store!(Ptr{Ptr{Cvoid}}(dc + _dc_field_offset(:vpid_of_key)), vpid_of_key)
    unsafe_store!(Ptr{Ptr{Cvoid}}(dc + _dc_field_offset(:key_to_string)), key_to_string)
    L.parsec_dtd_data_collection_init(Ptr{_DC}(dc))
    return dc
end

function _dc_destroy(dc::Ptr{Cvoid})
    L.parsec_dtd_data_collection_fini(Ptr{_DC}(dc))
    L.parsec_data_collection_destroy(Ptr{_DC}(dc))
    Libc.free(dc)
    return nothing
end
