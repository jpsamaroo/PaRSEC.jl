module LibPaRSEC

using PaRSEC_jll
export PaRSEC_jll

using CEnum: CEnum, @cenum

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


const __off_t = Clong

const __time_t = Clong

const off_t = __off_t

struct timespec
    tv_sec::__time_t
    tv_nsec::Clong
end

const pthread_t = Culong

struct __pthread_internal_list
    __prev::Ptr{__pthread_internal_list}
    __next::Ptr{__pthread_internal_list}
end

const __pthread_list_t = __pthread_internal_list

struct pthread_mutex_t
    data::NTuple{40, UInt8}
end

function Base.getproperty(x::Ptr{pthread_mutex_t}, f::Symbol)
    f === :__data && return Ptr{__pthread_mutex_s}(x + 0)
    f === :__size && return Ptr{NTuple{40, Cchar}}(x + 0)
    f === :__align && return Ptr{Clong}(x + 0)
    return getfield(x, f)
end

function Base.getproperty(x::pthread_mutex_t, f::Symbol)
    r = Ref{pthread_mutex_t}(x)
    ptr = Base.unsafe_convert(Ptr{pthread_mutex_t}, r)
    fptr = getproperty(ptr, f)
    GC.@preserve r unsafe_load(fptr)
end

function Base.setproperty!(x::Ptr{pthread_mutex_t}, f::Symbol, v)
    unsafe_store!(getproperty(x, f), v)
end

function Base.propertynames(x::pthread_mutex_t, private::Bool = false)
    (:__data, :__size, :__align, if private
            fieldnames(typeof(x))
        else
            ()
        end...)
end

struct pthread_cond_t
    data::NTuple{48, UInt8}
end

function Base.getproperty(x::Ptr{pthread_cond_t}, f::Symbol)
    f === :__data && return Ptr{var"##Ctag#597"}(x + 0)
    f === :__size && return Ptr{NTuple{48, Cchar}}(x + 0)
    f === :__align && return Ptr{Clonglong}(x + 0)
    return getfield(x, f)
end

function Base.getproperty(x::pthread_cond_t, f::Symbol)
    r = Ref{pthread_cond_t}(x)
    ptr = Base.unsafe_convert(Ptr{pthread_cond_t}, r)
    fptr = getproperty(ptr, f)
    GC.@preserve r unsafe_load(fptr)
end

function Base.setproperty!(x::Ptr{pthread_cond_t}, f::Symbol, v)
    unsafe_store!(getproperty(x, f), v)
end

function Base.propertynames(x::pthread_cond_t, private::Bool = false)
    (:__data, :__size, :__align, if private
            fieldnames(typeof(x))
        else
            ()
        end...)
end

# typedef void ( * parsec_construct_t ) ( parsec_object_t * )
const parsec_construct_t = Ptr{Cvoid}

# typedef void ( * parsec_destruct_t ) ( parsec_object_t * )
const parsec_destruct_t = Ptr{Cvoid}

struct parsec_class_t
    cls_name::Ptr{Cchar}
    cls_parent::Ptr{parsec_class_t}
    cls_construct::parsec_construct_t
    cls_destruct::parsec_destruct_t
    cls_initialized::Cint
    cls_depth::Cint
    cls_construct_array::Ptr{parsec_construct_t}
    cls_destruct_array::Ptr{parsec_destruct_t}
    cls_sizeof::Csize_t
end

# typedef void * ( * parsec_obj_alloc_fn_t ) ( parsec_obj_allocator_t * allocator , parsec_class_t * cls )
const parsec_obj_alloc_fn_t = Ptr{Cvoid}

# typedef void ( * parsec_obj_release_fn_t ) ( parsec_obj_allocator_t * allocator , parsec_object_t * object )
const parsec_obj_release_fn_t = Ptr{Cvoid}

struct parsec_obj_allocator_s
    obj_alloc::parsec_obj_alloc_fn_t
    obj_release::parsec_obj_release_fn_t
end

const parsec_obj_allocator_t = parsec_obj_allocator_s

struct parsec_object_t
    obj_class::Ptr{parsec_class_t}
    obj_reference_count::Int32
    obj_allocator::Ptr{parsec_obj_allocator_t}
end

function parsec_obj_new_wallocator(cls, allocator)
    ccall((:parsec_obj_new_wallocator, libparsec), Ptr{parsec_object_t}, (Ptr{parsec_class_t}, Ptr{parsec_obj_allocator_t}), cls, allocator)
end

function parsec_obj_new(cls)
    ccall((:parsec_obj_new, libparsec), Ptr{parsec_object_t}, (Ptr{parsec_class_t},), cls)
end

function parsec_obj_update_not_inline(object, inc)
    ccall((:parsec_obj_update_not_inline, libparsec), Cint, (Ptr{parsec_object_t}, Cint), object, inc)
end

function parsec_obj_release_internal(object)
    ccall((:parsec_obj_release_internal, libparsec), Cvoid, (Ptr{parsec_object_t},), object)
end

function parsec_obj_construct(object, cls, allocator)
    ccall((:parsec_obj_construct, libparsec), Cvoid, (Ptr{parsec_object_t}, Ptr{parsec_class_t}, Ptr{parsec_obj_allocator_t}), object, cls, allocator)
end

function parsec_obj_run_destructors(object)
    ccall((:parsec_obj_run_destructors, libparsec), Cvoid, (Ptr{parsec_object_t},), object)
end

struct parsec_list_item_s
    super::parsec_object_t
    list_next::Ptr{parsec_list_item_s}
    list_prev::Ptr{parsec_list_item_s}
    aba_key::Int32
end

const parsec_list_item_t = parsec_list_item_s

function parsec_list_item_singleton(item)
    ccall((:parsec_list_item_singleton, libparsec), Ptr{parsec_list_item_t}, (Ptr{parsec_list_item_t},), item)
end

const parsec_atomic_lock_t = Cint

struct parsec_list_t
    super::parsec_object_t
    ghost_element::parsec_list_item_t
    atomic_lock::parsec_atomic_lock_t
end

function parsec_list_lock(list)
    ccall((:parsec_list_lock, libparsec), Cvoid, (Ptr{parsec_list_t},), list)
end

function parsec_list_unlock(list)
    ccall((:parsec_list_unlock, libparsec), Cvoid, (Ptr{parsec_list_t},), list)
end

function parsec_list_nolock_add_before(list, position, newel)
    ccall((:parsec_list_nolock_add_before, libparsec), Cvoid, (Ptr{parsec_list_t}, Ptr{parsec_list_item_t}, Ptr{parsec_list_item_t}), list, position, newel)
end

function parsec_list_push_front(list, item)
    ccall((:parsec_list_push_front, libparsec), Cvoid, (Ptr{parsec_list_t}, Ptr{parsec_list_item_t}), list, item)
end

function parsec_list_push_back(list, item)
    ccall((:parsec_list_push_back, libparsec), Cvoid, (Ptr{parsec_list_t}, Ptr{parsec_list_item_t}), list, item)
end

const parsec_data_coherency_t = UInt8

const parsec_data_status_t = UInt8

const parsec_data_flag_t = UInt8

struct parsec_key_fn_s
    key_equal::Ptr{Cvoid}
    key_print::Ptr{Cvoid}
    key_hash::Ptr{Cvoid}
end

const parsec_key_fn_t = parsec_key_fn_s

mutable struct parsec_hash_table_bucket_s end

const parsec_hash_table_bucket_t = parsec_hash_table_bucket_s

struct parsec_hash_table_head_s
    next::Ptr{parsec_hash_table_head_s}
    next_to_free::Ptr{parsec_hash_table_head_s}
    nb_bits::UInt32
    used_buckets::Int32
    buckets::Ptr{parsec_hash_table_bucket_t}
end

const parsec_hash_table_head_t = parsec_hash_table_head_s

struct parsec_hash_table_s
    super::parsec_object_t
    resizing::Int32
    nb_readers::Int32
    readers::Ptr{Cvoid}
    readers_alloc::Ptr{Cvoid}
    elt_hashitem_offset::Int64
    key_functions::parsec_key_fn_t
    hash_data::Ptr{Cvoid}
    max_collisions_hint::Cint
    max_table_nb_bits::Cint
    warning_issued::Cint
    rw_hash::Ptr{parsec_hash_table_head_t}
end

const parsec_hash_table_t = parsec_hash_table_s

const parsec_key_t = Csize_t

function parsec_hash_table_unlock_bucket_impl(ht, key, file, line)
    ccall((:parsec_hash_table_unlock_bucket_impl, libparsec), Cvoid, (Ptr{parsec_hash_table_t}, parsec_key_t, Ptr{Cchar}, Cint), ht, key, file, line)
end

struct parsec_key_handle_s
    hash64::UInt64
    hash::UInt64
    key::parsec_key_t
end

const parsec_key_handle_t = parsec_key_handle_s

function parsec_hash_table_unlock_bucket_handle_impl(ht, handle, file, line)
    ccall((:parsec_hash_table_unlock_bucket_handle_impl, libparsec), Cvoid, (Ptr{parsec_hash_table_t}, Ptr{parsec_key_handle_t}, Ptr{Cchar}, Cint), ht, handle, file, line)
end

struct parsec_hash_table_item_s
    next_item::Ptr{Cvoid} # next_item::Ptr{parsec_hash_table_item_t}
    hash64::UInt64
    key::parsec_key_t
end

function Base.getproperty(x::parsec_hash_table_item_s, f::Symbol)
    f === :next_item && return Ptr{parsec_hash_table_item_t}(getfield(x, f))
    return getfield(x, f)
end

const parsec_hash_table_item_t = parsec_hash_table_item_s

function parsec_hash_table_insert_impl(ht, item, file, line)
    ccall((:parsec_hash_table_insert_impl, libparsec), Cvoid, (Ptr{parsec_hash_table_t}, Ptr{parsec_hash_table_item_t}, Ptr{Cchar}, Cint), ht, item, file, line)
end

const parsec_memory_registration_status_t = UInt8

function parsec_output_get_verbosity(output_id)
    ccall((:parsec_output_get_verbosity, libparsec), Cint, (Cint,), output_id)
end

const parsec_dc_key_t = UInt64

# typedef int ( * parsec_memory_region_management_f ) ( parsec_data_collection_t * , struct parsec_device_module_s * )
const parsec_memory_region_management_f = Ptr{Cvoid}

const parsec_datatype_t = MPI_Datatype

struct parsec_data_collection_s
    dc_id::parsec_dc_key_t
    ht_item::parsec_hash_table_item_t
    myrank::UInt32
    nodes::UInt32
    tile_h_table::Ptr{parsec_hash_table_t}
    data_key::Ptr{Cvoid}
    rank_of::Ptr{Cvoid}
    rank_of_key::Ptr{Cvoid}
    data_of::Ptr{Cvoid}
    data_of_key::Ptr{Cvoid}
    vpid_of::Ptr{Cvoid}
    vpid_of_key::Ptr{Cvoid}
    register_memory::parsec_memory_region_management_f
    unregister_memory::parsec_memory_region_management_f
    memory_registration_status::parsec_memory_registration_status_t
    key_base::Ptr{Cchar}
    key_to_string::Ptr{Cvoid}
    key_dim::Ptr{Cchar}
    key::Ptr{Cchar}
    default_dtt::parsec_datatype_t
end

const parsec_data_collection_t = parsec_data_collection_s

const parsec_data_key_t = UInt64

struct parsec_mempool_s
    nb_thread_mempools::Cuint
    elt_size::Csize_t
    pool_owner_offset::Csize_t
    nb_max_elt::UInt32
    obj_class::Ptr{parsec_class_t}
    thread_mempools::Ptr{Cvoid} # thread_mempools::Ptr{parsec_thread_mempool_t}
end

function Base.getproperty(x::parsec_mempool_s, f::Symbol)
    f === :thread_mempools && return Ptr{parsec_thread_mempool_t}(getfield(x, f))
    return getfield(x, f)
end

const parsec_mempool_t = parsec_mempool_s

struct parsec_lifo_opaque_s
    data::NTuple{48, UInt8}
end

function Base.getproperty(x::Ptr{parsec_lifo_opaque_s}, f::Symbol)
    f === :super && return Ptr{parsec_object_t}(x + 0)
    f === :alignment && return Ptr{UInt8}(x + 24)
    f === :int128_private && return Ptr{Int128}(x + 32)
    f === :lifo_private && return Ptr{NTuple{16, Cchar}}(x + 32)
    return getfield(x, f)
end

function Base.getproperty(x::parsec_lifo_opaque_s, f::Symbol)
    r = Ref{parsec_lifo_opaque_s}(x)
    ptr = Base.unsafe_convert(Ptr{parsec_lifo_opaque_s}, r)
    fptr = getproperty(ptr, f)
    GC.@preserve r unsafe_load(fptr)
end

function Base.setproperty!(x::Ptr{parsec_lifo_opaque_s}, f::Symbol, v)
    unsafe_store!(getproperty(x, f), v)
end

function Base.propertynames(x::parsec_lifo_opaque_s, private::Bool = false)
    (:super, :alignment, :int128_private, :lifo_private, if private
            fieldnames(typeof(x))
        else
            ()
        end...)
end

const parsec_lifo_t = parsec_lifo_opaque_s

struct parsec_thread_mempool_s
    data::NTuple{80, UInt8}
end

function Base.getproperty(x::Ptr{parsec_thread_mempool_s}, f::Symbol)
    f === :super && return Ptr{parsec_obj_allocator_t}(x + 0)
    f === :parent && return Ptr{Ptr{parsec_mempool_t}}(x + 16)
    f === :nb_elt && return Ptr{UInt32}(x + 24)
    f === :mempool && return Ptr{parsec_lifo_t}(x + 32)
    return getfield(x, f)
end

function Base.getproperty(x::parsec_thread_mempool_s, f::Symbol)
    r = Ref{parsec_thread_mempool_s}(x)
    ptr = Base.unsafe_convert(Ptr{parsec_thread_mempool_s}, r)
    fptr = getproperty(ptr, f)
    GC.@preserve r unsafe_load(fptr)
end

function Base.setproperty!(x::Ptr{parsec_thread_mempool_s}, f::Symbol, v)
    unsafe_store!(getproperty(x, f), v)
end

function Base.propertynames(x::parsec_thread_mempool_s, private::Bool = false)
    (:super, :parent, :nb_elt, :mempool, if private
            fieldnames(typeof(x))
        else
            ()
        end...)
end

const parsec_thread_mempool_t = parsec_thread_mempool_s

mutable struct parsec_data_s end

const parsec_data_t = parsec_data_s

# typedef void * ( * parsec_data_allocate_t ) ( size_t matrix_size )
const parsec_data_allocate_t = Ptr{Cvoid}

# typedef void ( * parsec_data_free_t ) ( void * data )
const parsec_data_free_t = Ptr{Cvoid}

struct parsec_arena_s
    data::NTuple{128, UInt8}
end

function Base.getproperty(x::Ptr{parsec_arena_s}, f::Symbol)
    f === :super && return Ptr{parsec_object_t}(x + 0)
    f === :area_lifo && return Ptr{parsec_lifo_t}(x + 32)
    f === :alignment && return Ptr{Csize_t}(x + 80)
    f === :elem_size && return Ptr{Csize_t}(x + 88)
    f === :used && return Ptr{Int32}(x + 96)
    f === :max_used && return Ptr{Int32}(x + 100)
    f === :released && return Ptr{Int32}(x + 104)
    f === :max_released && return Ptr{Int32}(x + 108)
    f === :data_malloc && return Ptr{parsec_data_allocate_t}(x + 112)
    f === :data_free && return Ptr{parsec_data_free_t}(x + 120)
    return getfield(x, f)
end

function Base.getproperty(x::parsec_arena_s, f::Symbol)
    r = Ref{parsec_arena_s}(x)
    ptr = Base.unsafe_convert(Ptr{parsec_arena_s}, r)
    fptr = getproperty(ptr, f)
    GC.@preserve r unsafe_load(fptr)
end

function Base.setproperty!(x::Ptr{parsec_arena_s}, f::Symbol, v)
    unsafe_store!(getproperty(x, f), v)
end

function Base.propertynames(x::parsec_arena_s, private::Bool = false)
    (:super, :area_lifo, :alignment, :elem_size, :used, :max_used, :released, :max_released, :data_malloc, :data_free, if private
            fieldnames(typeof(x))
        else
            ()
        end...)
end

const parsec_arena_t = parsec_arena_s

struct parsec_arena_chunk_s
    item::parsec_list_item_t
    count::UInt32
    origin::Ptr{parsec_arena_t}
    data::Ptr{Cvoid}
end

# typedef void ( parsec_data_copy_alloc_cb ) ( parsec_data_copy_t * , int device )
const parsec_data_copy_alloc_cb = Cvoid

# typedef void ( parsec_data_copy_release_cb ) ( parsec_data_copy_t * , int device )
const parsec_data_copy_release_cb = Cvoid

struct parsec_data_copy_s
    super::parsec_list_item_t
    device_index::Int8
    flags::parsec_data_flag_t
    coherency_state::parsec_data_coherency_t
    readers::Int32
    version::UInt32
    older::Ptr{parsec_data_copy_s}
    original::Ptr{parsec_data_t}
    arena_chunk::Ptr{parsec_arena_chunk_s}
    device_private::Ptr{Cvoid}
    data_transfer_status::parsec_data_status_t
    dtt::parsec_datatype_t
    alloc_cb::Ptr{parsec_data_copy_alloc_cb}
    release_cb::Ptr{parsec_data_copy_release_cb}
    writers::Int32
end

const parsec_data_copy_t = parsec_data_copy_s

struct parsec_barrier_t
    data::NTuple{104, UInt8}
end

function Base.getproperty(x::Ptr{parsec_barrier_t}, f::Symbol)
    f === :count && return Ptr{Cint}(x + 0)
    f === :curcount && return Ptr{Cint}(x + 4)
    f === :generation && return Ptr{Cint}(x + 8)
    f === :mutex && return Ptr{pthread_mutex_t}(x + 16)
    f === :cond && return Ptr{pthread_cond_t}(x + 56)
    return getfield(x, f)
end

function Base.getproperty(x::parsec_barrier_t, f::Symbol)
    r = Ref{parsec_barrier_t}(x)
    ptr = Base.unsafe_convert(Ptr{parsec_barrier_t}, r)
    fptr = getproperty(ptr, f)
    GC.@preserve r unsafe_load(fptr)
end

function Base.setproperty!(x::Ptr{parsec_barrier_t}, f::Symbol, v)
    unsafe_store!(getproperty(x, f), v)
end

function Base.propertynames(x::parsec_barrier_t, private::Bool = false)
    (:count, :curcount, :generation, :mutex, :cond, if private
            fieldnames(typeof(x))
        else
            ()
        end...)
end

struct parsec_execution_stream_s
    th_id::Int32
    core_id::Cint
    socket_id::Cint
    pthread_id::pthread_t
    rand_seed::Cuint
    scheduler_object::Ptr{Cvoid}
    next_task::Ptr{Cvoid} # next_task::Ptr{parsec_task_s}
    virtual_process::Ptr{Cvoid} # virtual_process::Ptr{parsec_vp_s}
    context_mempool::Ptr{parsec_thread_mempool_t}
    datarepo_mempools::NTuple{21, Ptr{parsec_thread_mempool_t}}
    dependencies_mempool::Ptr{parsec_thread_mempool_t}
end

function Base.getproperty(x::parsec_execution_stream_s, f::Symbol)
    f === :next_task && return Ptr{parsec_task_s}(getfield(x, f))
    f === :virtual_process && return Ptr{parsec_vp_s}(getfield(x, f))
    return getfield(x, f)
end

const parsec_execution_stream_t = parsec_execution_stream_s

struct parsec_vp_s
    parsec_context::Ptr{Cvoid} # parsec_context::Ptr{parsec_context_t}
    vp_id::Int32
    nb_cores::Int32
    context_mempool::parsec_mempool_t
    datarepo_mempools::NTuple{21, parsec_mempool_t}
    dependencies_mempool::parsec_mempool_t
    execution_streams::NTuple{1, Ptr{parsec_execution_stream_t}}
end

function Base.getproperty(x::parsec_vp_s, f::Symbol)
    f === :parsec_context && return Ptr{parsec_context_t}(getfield(x, f))
    return getfield(x, f)
end

struct parsec_context_s
    data::NTuple{320, UInt8}
end

function Base.getproperty(x::Ptr{parsec_context_s}, f::Symbol)
    f === :__parsec_internal_finalization_in_progress && return Ptr{Int32}(x + 0)
    f === :__parsec_internal_finalization_counter && return Ptr{Int32}(x + 4)
    f === :active_taskpools && return Ptr{Int32}(x + 8)
    f === :flags && return Ptr{Int32}(x + 12)
    f === :comm_ctx && return Ptr{Cptrdiff_t}(x + 16)
    f === :nb_nodes && return Ptr{Int32}(x + 24)
    f === :my_rank && return Ptr{Int32}(x + 28)
    f === :barrier && return Ptr{parsec_barrier_t}(x + 32)
    f === :remote_dep_fw_mask_sizeof && return Ptr{Csize_t}(x + 136)
    f === :pthreads && return Ptr{Ptr{pthread_t}}(x + 144)
    f === :nb_vp && return Ptr{Int32}(x + 152)
    f === :taskpool_list && return Ptr{Ptr{parsec_list_t}}(x + 160)
    f === :dtd_arena_datatypes_hash_table && return Ptr{parsec_hash_table_t}(x + 168)
    f === :dtd_arena_datatypes_next_id && return Ptr{Cint}(x + 280)
    f === :comm_th_core && return Ptr{Cint}(x + 284)
    f === :cpuset_allowed_mask && return Ptr{hwloc_cpuset_t}(x + 288)
    f === :cpuset_used_mask && return Ptr{hwloc_cpuset_t}(x + 296)
    f === :cpuset_free_mask && return Ptr{hwloc_cpuset_t}(x + 304)
    f === :virtual_processes && return Ptr{NTuple{1, Ptr{parsec_vp_s}}}(x + 312)
    return getfield(x, f)
end

function Base.getproperty(x::parsec_context_s, f::Symbol)
    r = Ref{parsec_context_s}(x)
    ptr = Base.unsafe_convert(Ptr{parsec_context_s}, r)
    fptr = getproperty(ptr, f)
    GC.@preserve r unsafe_load(fptr)
end

function Base.setproperty!(x::Ptr{parsec_context_s}, f::Symbol, v)
    unsafe_store!(getproperty(x, f), v)
end

function Base.propertynames(x::parsec_context_s, private::Bool = false)
    (:__parsec_internal_finalization_in_progress, :__parsec_internal_finalization_counter, :active_taskpools, :flags, :comm_ctx, :nb_nodes, :my_rank, :barrier, :remote_dep_fw_mask_sizeof, :pthreads, :nb_vp, :taskpool_list, :dtd_arena_datatypes_hash_table, :dtd_arena_datatypes_next_id, :comm_th_core, :cpuset_allowed_mask, :cpuset_used_mask, :cpuset_free_mask, :virtual_processes, if private
            fieldnames(typeof(x))
        else
            ()
        end...)
end

const parsec_context_t = parsec_context_s

# typedef void ( * parsec_termdet_monitor_taskpool_fn_t ) ( parsec_taskpool_t * tp , parsec_termdet_termination_detected_function_t cb )
const parsec_termdet_monitor_taskpool_fn_t = Ptr{Cvoid}

# typedef void ( * parsec_termdet_unmonitor_taskpool_fn_t ) ( parsec_taskpool_t * tp )
const parsec_termdet_unmonitor_taskpool_fn_t = Ptr{Cvoid}

# typedef parsec_termdet_taskpool_state_t ( * parsec_termdet_taskpool_state_fn_t ) ( parsec_taskpool_t * tp )
const parsec_termdet_taskpool_state_fn_t = Ptr{Cvoid}

# typedef int ( * parsec_termdet_taskpool_ready_fn_t ) ( parsec_taskpool_t * tp )
const parsec_termdet_taskpool_ready_fn_t = Ptr{Cvoid}

# typedef int ( * parsec_termdet_taskpool_load_fn_t ) ( parsec_taskpool_t * tp , int v )
const parsec_termdet_taskpool_load_fn_t = Ptr{Cvoid}

# typedef int ( * parsec_termdet_outgoing_message_start_fn_t ) ( parsec_taskpool_t * tp , int dst_rank , parsec_remote_deps_t * remote_deps )
const parsec_termdet_outgoing_message_start_fn_t = Ptr{Cvoid}

# typedef int ( * parsec_termdet_outgoing_message_pack_fn_t ) ( parsec_taskpool_t * tp , int dst_rank , char * packed_buffer , int * position , int buffer_size )
const parsec_termdet_outgoing_message_pack_fn_t = Ptr{Cvoid}

# typedef int ( * parsec_termdet_incoming_message_start_fn_t ) ( parsec_taskpool_t * tp , int src_rank , char * packed_buffer , int * position , int buffer_size , const parsec_remote_deps_t * msg )
const parsec_termdet_incoming_message_start_fn_t = Ptr{Cvoid}

# typedef int ( * parsec_termdet_incoming_message_end_fn_t ) ( parsec_taskpool_t * tp , const parsec_remote_deps_t * msg )
const parsec_termdet_incoming_message_end_fn_t = Ptr{Cvoid}

# typedef int ( * parsec_termdet_write_stats_fn_t ) ( parsec_taskpool_t * tp , FILE * fp )
const parsec_termdet_write_stats_fn_t = Ptr{Cvoid}

struct parsec_termdet_base_module_1_0_0_t
    monitor_taskpool::parsec_termdet_monitor_taskpool_fn_t
    unmonitor_taskpool::parsec_termdet_unmonitor_taskpool_fn_t
    taskpool_state::parsec_termdet_taskpool_state_fn_t
    taskpool_ready::parsec_termdet_taskpool_ready_fn_t
    taskpool_addto_nb_tasks::parsec_termdet_taskpool_load_fn_t
    taskpool_addto_runtime_actions::parsec_termdet_taskpool_load_fn_t
    taskpool_set_nb_tasks::parsec_termdet_taskpool_load_fn_t
    taskpool_set_runtime_actions::parsec_termdet_taskpool_load_fn_t
    outgoing_message_piggyback_size::Csize_t
    outgoing_message_start::parsec_termdet_outgoing_message_start_fn_t
    outgoing_message_pack::parsec_termdet_outgoing_message_pack_fn_t
    incoming_message_start::parsec_termdet_incoming_message_start_fn_t
    incoming_message_end::parsec_termdet_incoming_message_end_fn_t
    write_stats::parsec_termdet_write_stats_fn_t
end

const parsec_termdet_base_module_t = parsec_termdet_base_module_1_0_0_t

# typedef void ( * parsec_termdet_termination_detected_function_t ) ( parsec_taskpool_t * tp )
const parsec_termdet_termination_detected_function_t = Ptr{Cvoid}

struct parsec_termdet_monitor_s
    _module::Ptr{parsec_termdet_base_module_t}
    callback::parsec_termdet_termination_detected_function_t
    monitor::Ptr{Cvoid}
end

const parsec_termdet_monitor_t = parsec_termdet_monitor_s

# typedef void ( * parsec_startup_fn_t ) ( parsec_context_t * context , parsec_taskpool_t * tp , parsec_task_t * * startup_list )
const parsec_startup_fn_t = Ptr{Cvoid}

const parsec_dependency_t = Int32

struct var"##Ctag#599"
    data::NTuple{24, UInt8}
end

function Base.getproperty(x::Ptr{var"##Ctag#599"}, f::Symbol)
    f === :range && return Ptr{Cvoid}(x + 0)
    f === :v_func && return Ptr{Cvoid}(x + 0)
    return getfield(x, f)
end

function Base.getproperty(x::var"##Ctag#599", f::Symbol)
    r = Ref{var"##Ctag#599"}(x)
    ptr = Base.unsafe_convert(Ptr{var"##Ctag#599"}, r)
    fptr = getproperty(ptr, f)
    GC.@preserve r unsafe_load(fptr)
end

function Base.setproperty!(x::Ptr{var"##Ctag#599"}, f::Symbol, v)
    unsafe_store!(getproperty(x, f), v)
end

function Base.propertynames(x::var"##Ctag#599", private::Bool = false)
    (:range, :v_func, if private
            fieldnames(typeof(x))
        else
            ()
        end...)
end

struct parsec_expr_s
    data::NTuple{32, UInt8}
end

function Base.getproperty(x::Ptr{parsec_expr_s}, f::Symbol)
    f === :u_expr && return Ptr{var"##Ctag#599"}(x + 0)
    f === :op && return Ptr{Cuchar}(x + 24)
    return getfield(x, f)
end

function Base.getproperty(x::parsec_expr_s, f::Symbol)
    r = Ref{parsec_expr_s}(x)
    ptr = Base.unsafe_convert(Ptr{parsec_expr_s}, r)
    fptr = getproperty(ptr, f)
    GC.@preserve r unsafe_load(fptr)
end

function Base.setproperty!(x::Ptr{parsec_expr_s}, f::Symbol, v)
    unsafe_store!(getproperty(x, f), v)
end

function Base.propertynames(x::parsec_expr_s, private::Bool = false)
    (:u_expr, :op, if private
            fieldnames(typeof(x))
        else
            ()
        end...)
end

const parsec_expr_t = parsec_expr_s

struct parsec_symbol_s
    flags::UInt32
    name::Ptr{Cchar}
    context_index::Cint
    min::Ptr{parsec_expr_t}
    max::Ptr{parsec_expr_t}
    expr_inc::Ptr{parsec_expr_t}
    cst_inc::Cint
end

const parsec_symbol_t = parsec_symbol_s

# typedef parsec_data_t * ( * parsec_data_lookup_func_t ) ( const struct parsec_taskpool_s * tp , const parsec_assignment_t * assignments )
const parsec_data_lookup_func_t = Ptr{Cvoid}

struct parsec_dep_s
    cond::Ptr{parsec_expr_t}
    ctl_gather_nb::Ptr{parsec_expr_t}
    task_class_id::UInt8
    dep_index::UInt8
    dep_datatype_index::UInt8
    flow::Ptr{Cvoid} # flow::Ptr{parsec_flow_t}
    belongs_to::Ptr{Cvoid} # belongs_to::Ptr{parsec_flow_t}
    direct_data::parsec_data_lookup_func_t
end

function Base.getproperty(x::parsec_dep_s, f::Symbol)
    f === :flow && return Ptr{parsec_flow_t}(getfield(x, f))
    f === :belongs_to && return Ptr{parsec_flow_t}(getfield(x, f))
    return getfield(x, f)
end

const parsec_dep_t = parsec_dep_s

struct parsec_flow_s
    name::Ptr{Cchar}
    sym_type::UInt8
    flow_flags::UInt8
    flow_index::UInt8
    flow_datatype_mask::parsec_dependency_t
    dep_in::NTuple{10, Ptr{parsec_dep_t}}
    dep_out::NTuple{10, Ptr{parsec_dep_t}}
end

const parsec_flow_t = parsec_flow_s

struct parsec_property_s
    name::Ptr{Cchar}
    expr::Ptr{parsec_expr_t}
end

const parsec_property_t = parsec_property_s

# typedef int ( parsec_data_ref_fn_t ) ( const parsec_task_t * task , parsec_data_ref_t * ref )
const parsec_data_ref_fn_t = Cvoid

# typedef parsec_key_t ( parsec_functionkey_fn_t ) ( const parsec_taskpool_t * tp , const parsec_assignment_t * assignments )
const parsec_functionkey_fn_t = Cvoid

# typedef char * ( parsec_printtask_fn_t ) ( char * buffer , size_t buffer_size , const parsec_task_t * task )
const parsec_printtask_fn_t = Cvoid

# typedef int64_t ( parsec_time_estimate_fct_t ) ( const parsec_task_t * this_task , parsec_device_module_t * dev )
const parsec_time_estimate_fct_t = Cvoid

# typedef int ( parsec_datatype_lookup_t ) ( struct parsec_execution_stream_s * es , const parsec_task_t * this_task , const parsec_task_t * parent_task , uint32_t * flow_mask , parsec_dep_data_description_t * data )
const parsec_datatype_lookup_t = Cvoid

# typedef parsec_hook_return_t ( parsec_hook_t ) ( struct parsec_execution_stream_s * , parsec_task_t * )
const parsec_hook_t = Cvoid

# typedef parsec_hook_return_t ( parsec_evaluate_function_t ) ( const parsec_task_t * task )
const parsec_evaluate_function_t = Cvoid

struct __parsec_internal_incarnation_s
    type::Int32
    evaluate::Ptr{parsec_evaluate_function_t}
    hook::Ptr{parsec_hook_t}
    dyld::Ptr{Cchar}
    dyld_fn::Ptr{parsec_hook_t}
end

const __parsec_chore_t = __parsec_internal_incarnation_s

# typedef parsec_dependency_t * ( parsec_find_dependency_fn_t ) ( const parsec_taskpool_t * tp , parsec_execution_stream_t * es , const parsec_task_t * task )
const parsec_find_dependency_fn_t = Cvoid

# typedef int ( parsec_update_dependency_fn_t ) ( parsec_taskpool_t * tp , const parsec_task_t * PARSEC_RESTRICT task , parsec_dependency_t * deps , const parsec_task_t * PARSEC_RESTRICT origin , const parsec_flow_t * PARSEC_RESTRICT origin_flow , const parsec_flow_t * PARSEC_RESTRICT dest_flow )
const parsec_update_dependency_fn_t = Cvoid

# typedef void ( parsec_traverse_function_t ) ( struct parsec_execution_stream_s * , const parsec_task_t * , uint32_t , parsec_ontask_function_t * , void * )
const parsec_traverse_function_t = Cvoid

# typedef int ( parsec_release_deps_t ) ( struct parsec_execution_stream_s * , parsec_task_t * , uint32_t , parsec_remote_deps_t * )
const parsec_release_deps_t = Cvoid

# typedef int ( parsec_new_task_function_t ) ( const parsec_task_t * * task )
const parsec_new_task_function_t = Cvoid

struct parsec_task_class_s
    name::Ptr{Cchar}
    flags::UInt16
    task_class_id::UInt8
    nb_flows::UInt8
    nb_parameters::UInt8
    nb_locals::UInt8
    task_class_type::UInt8
    dependencies_goal::parsec_dependency_t
    params::NTuple{20, Ptr{parsec_symbol_t}}
    locals::NTuple{20, Ptr{parsec_symbol_t}}
    in::NTuple{20, Ptr{parsec_flow_t}}
    out::NTuple{20, Ptr{parsec_flow_t}}
    priority::Ptr{parsec_expr_t}
    properties::Ptr{parsec_property_t}
    initial_data::Ptr{parsec_data_ref_fn_t}
    final_data::Ptr{parsec_data_ref_fn_t}
    data_affinity::Ptr{parsec_data_ref_fn_t}
    key_functions::Ptr{parsec_key_fn_t}
    make_key::Ptr{parsec_functionkey_fn_t}
    task_snprintf::Ptr{parsec_printtask_fn_t}
    time_estimate::Ptr{parsec_time_estimate_fct_t}
    get_datatype::Ptr{parsec_datatype_lookup_t}
    prepare_input::Ptr{parsec_hook_t}
    incarnations::Ptr{__parsec_chore_t}
    prepare_output::Ptr{parsec_hook_t}
    find_deps::Ptr{parsec_find_dependency_fn_t}
    update_deps::Ptr{parsec_update_dependency_fn_t}
    iterate_successors::Ptr{parsec_traverse_function_t}
    iterate_predecessors::Ptr{parsec_traverse_function_t}
    release_deps::Ptr{parsec_release_deps_t}
    complete_execution::Ptr{parsec_hook_t}
    new_task::Ptr{parsec_new_task_function_t}
    release_task::Ptr{parsec_hook_t}
    fini::Ptr{parsec_hook_t}
end

const parsec_task_class_t = parsec_task_class_s

# typedef int ( * parsec_event_cb_t ) ( parsec_taskpool_t * parsec_tp , void * )
const parsec_event_cb_t = Ptr{Cvoid}

# typedef int ( * parsec_update_ref_t ) ( parsec_taskpool_t * parsec_tp , int32_t )
const parsec_update_ref_t = Ptr{Cvoid}

struct data_repo_s
    table::parsec_hash_table_t
    nbdata::Cuint
end

const data_repo_t = data_repo_s

struct parsec_taskpool_s
    super::parsec_list_item_t
    taskpool_id::UInt32
    taskpool_name::Ptr{Cchar}
    nb_tasks::Int32
    taskpool_type::Int16
    devices_index_mask::UInt16
    bcast_topology::Int16
    nb_task_classes::UInt32
    priority::Int32
    nb_pending_actions::Int32
    context::Ptr{parsec_context_t}
    tdm::parsec_termdet_monitor_t
    startup_hook::parsec_startup_fn_t
    task_classes_array::Ptr{Ptr{parsec_task_class_t}}
    on_enqueue::parsec_event_cb_t
    on_enqueue_data::Ptr{Cvoid}
    on_complete::parsec_event_cb_t
    on_complete_data::Ptr{Cvoid}
    on_enter_wait::parsec_event_cb_t
    on_enter_wait_data::Ptr{Cvoid}
    on_leave_wait::parsec_event_cb_t
    on_leave_wait_data::Ptr{Cvoid}
    update_nb_runtime_task::parsec_update_ref_t
    dependencies_array::Ptr{Ptr{Cvoid}}
    repo_array::Ptr{Ptr{data_repo_t}}
end

const parsec_taskpool_t = parsec_taskpool_s

# typedef int ( * mca_base_open_component_1_0_0_fn_t ) ( void )
const mca_base_open_component_1_0_0_fn_t = Ptr{Cvoid}

# typedef int ( * mca_base_close_component_1_0_0_fn_t ) ( void )
const mca_base_close_component_1_0_0_fn_t = Ptr{Cvoid}

# typedef int ( * mca_base_query_component_2_0_0_fn_t ) ( mca_base_module_2_0_0_t * * module , int * priority )
const mca_base_query_component_2_0_0_fn_t = Ptr{Cvoid}

# typedef int ( * mca_base_register_component_params_2_0_0_fn_t ) ( void )
const mca_base_register_component_params_2_0_0_fn_t = Ptr{Cvoid}

struct mca_base_component_2_0_0_t
    mca_major_version::Cint
    mca_minor_version::Cint
    mca_release_version::Cint
    mca_type_name::NTuple{32, Cchar}
    mca_type_major_version::Cint
    mca_type_minor_version::Cint
    mca_type_release_version::Cint
    mca_component_name::NTuple{64, Cchar}
    mca_options_name::NTuple{64, Cchar}
    mca_component_major_version::Cint
    mca_component_minor_version::Cint
    mca_open_component::mca_base_open_component_1_0_0_fn_t
    mca_close_component::mca_base_close_component_1_0_0_fn_t
    mca_query_component::mca_base_query_component_2_0_0_fn_t
    mca_register_component_params::mca_base_register_component_params_2_0_0_fn_t
    reserved::NTuple{32, Cchar}
end

struct mca_base_component_data_2_0_0_t
    param_field::UInt32
    reserved::NTuple{32, Cchar}
end

struct parsec_device_base_component_2_0_0
    base_version::mca_base_component_2_0_0_t
    base_data::mca_base_component_data_2_0_0_t
    modules::Ptr{Ptr{Cvoid}} # modules::Ptr{Ptr{parsec_device_base_module_t}}
end

function Base.getproperty(x::parsec_device_base_component_2_0_0, f::Symbol)
    f === :modules && return Ptr{Ptr{parsec_device_base_module_t}}(getfield(x, f))
    return getfield(x, f)
end

const parsec_device_base_component_t = parsec_device_base_component_2_0_0

# typedef int ( * parsec_device_attach_f ) ( parsec_device_module_t * , parsec_context_t * )
const parsec_device_attach_f = Ptr{Cvoid}

# typedef int ( * parsec_device_detach_f ) ( parsec_device_module_t * , parsec_context_t * )
const parsec_device_detach_f = Ptr{Cvoid}

# typedef int ( * parsec_device_taskpool_register_f ) ( parsec_device_module_t * , parsec_taskpool_t * )
const parsec_device_taskpool_register_f = Ptr{Cvoid}

# typedef int ( * parsec_device_taskpool_unregister_f ) ( parsec_device_module_t * , parsec_taskpool_t * )
const parsec_device_taskpool_unregister_f = Ptr{Cvoid}

# typedef int ( * parsec_device_memory_register_f ) ( parsec_device_module_t * , parsec_data_collection_t * , void * , size_t )
const parsec_device_memory_register_f = Ptr{Cvoid}

# typedef int ( * parsec_device_memory_unregister_f ) ( parsec_device_module_t * , parsec_data_collection_t * , void * )
const parsec_device_memory_unregister_f = Ptr{Cvoid}

# typedef int ( * parsec_device_memory_release_f ) ( parsec_device_module_t * )
const parsec_device_memory_release_f = Ptr{Cvoid}

# typedef int ( * parsec_device_data_advise_f ) ( parsec_device_module_t * , parsec_data_t * , int )
const parsec_device_data_advise_f = Ptr{Cvoid}

# typedef void * ( * parsec_device_find_function_f ) ( parsec_device_module_t * , char * )
const parsec_device_find_function_f = Ptr{Cvoid}

# typedef parsec_hook_return_t ( * parsec_device_kernel_scheduler_function_t ) ( parsec_device_module_t * module , parsec_execution_stream_t * es , void * task )
const parsec_device_kernel_scheduler_function_t = Ptr{Cvoid}

# typedef int ( * parsec_device_all_devices_attached_f ) ( parsec_device_module_t * module )
const parsec_device_all_devices_attached_f = Ptr{Cvoid}

struct parsec_atomic_rwlock_s
    rin::Int32
    rout::Int32
    win::Int32
    wout::Int32
end

const parsec_atomic_rwlock_t = parsec_atomic_rwlock_s

struct parsec_info_s
    info_list::parsec_list_t
    ioa_list::parsec_list_t
    max_id::Cint
end

const parsec_info_t = parsec_info_s

struct parsec_info_object_array_s
    list_item::parsec_list_item_t
    rw_lock::parsec_atomic_rwlock_t
    known_infos::Cint
    infos::Ptr{parsec_info_t}
    info_objects::Ptr{Ptr{Cvoid}}
    cons_obj::Ptr{Cvoid}
end

const parsec_info_object_array_t = parsec_info_object_array_s

struct parsec_device_module_s
    super::parsec_object_t
    component::Ptr{parsec_device_base_component_t}
    attach::parsec_device_attach_f
    detach::parsec_device_detach_f
    taskpool_register::parsec_device_taskpool_register_f
    taskpool_unregister::parsec_device_taskpool_unregister_f
    memory_register::parsec_device_memory_register_f
    memory_unregister::parsec_device_memory_unregister_f
    memory_release::parsec_device_memory_release_f
    data_advise::parsec_device_data_advise_f
    find_function::parsec_device_find_function_f
    kernel_scheduler::parsec_device_kernel_scheduler_function_t
    all_devices_attached::parsec_device_all_devices_attached_f
    infos::parsec_info_object_array_t
    context::Ptr{parsec_context_s}
    name::Ptr{Cchar}
    data_in_from_device::Ptr{UInt64}
    data_out_to_host::UInt64
    required_data_in::UInt64
    required_data_out::UInt64
    executed_tasks::UInt64
    nb_data_faults::UInt64
    nb_evictions::UInt64
    nb_rejected_tasks::UInt64
    gflops_fp16::Int64
    gflops_fp32::Int64
    gflops_fp64::Int64
    gflops_tf32::Int64
    time_estimate_default::Int64
    device_load::Int64
    gflops_guess::UInt8
    data_in_array_size::UInt8
    device_index::UInt8
    type::UInt8
end

const parsec_device_module_t = parsec_device_module_s

struct data_repo_entry_s
    data_repo_next_item::parsec_list_item_t
    data_repo_mempool_owner::Ptr{parsec_thread_mempool_t}
    generator::Ptr{Cvoid}
    ht_item::parsec_hash_table_item_t
    usagecnt::Int32
    usagelmt::Int32
    retained::Int32
    data::NTuple{1, Ptr{parsec_data_copy_s}}
end

struct parsec_assignment_s
    value::Cint
end

const parsec_assignment_t = parsec_assignment_s

struct parsec_data_pair_s
    data_in::Ptr{parsec_data_copy_s}
    data_out::Ptr{parsec_data_copy_s}
    source_repo_entry::Ptr{data_repo_entry_s}
    source_repo::Ptr{data_repo_t}
    fulfill::Cint
end

const parsec_data_pair_t = parsec_data_pair_s

struct parsec_task_s
    super::parsec_list_item_t
    mempool_owner::Ptr{parsec_thread_mempool_t}
    taskpool::Ptr{parsec_taskpool_t}
    task_class::Ptr{parsec_task_class_t}
    priority::Int32
    status::UInt8
    chore_mask::UInt8
    selected_chore::Int16
    pinned_input_mask::UInt32
    selected_device::Ptr{parsec_device_module_t}
    load::UInt64
    repo_entry::Ptr{data_repo_entry_s}
    locals::NTuple{20, parsec_assignment_t}
    data::NTuple{20, parsec_data_pair_t}
end

const parsec_task_t = parsec_task_s

struct parsec_dtd_task_atomic_write_s
    run::Int32
    flow::Int32
end

const parsec_dtd_task_atomic_write_t = parsec_dtd_task_atomic_write_s

struct parsec_dtd_task_s
    super::parsec_task_t
    ht_item::parsec_hash_table_item_t
    mempool_owner::Ptr{parsec_thread_mempool_t}
    rank::Int32
    flow_count::Int32
    atomic_write::parsec_dtd_task_atomic_write_t
    orig_task::Ptr{parsec_task_t}
end

const parsec_dtd_task_t = parsec_dtd_task_s

struct parsec_dtd_tile_user_s
    atomic_lock::parsec_atomic_lock_t
    op_type::Int32
    alive::Int32
    task::Ptr{parsec_dtd_task_t}
    flow_index::UInt8
end

const parsec_dtd_tile_user_t = parsec_dtd_tile_user_s

struct parsec_dtd_tile_atomic_write_s
    last_access::Int32
    rank::Int32
    gpu::Int32
    run::Int32
    latch::Int64
end

const parsec_dtd_tile_atomic_write_t = parsec_dtd_tile_atomic_write_s

struct parsec_dtd_tile_s
    super::parsec_list_item_t
    ht_item::parsec_hash_table_item_t
    mempool_owner::Ptr{parsec_thread_mempool_t}
    arena_index::Int16
    flushed::Int16
    rank::Int32
    key::UInt64
    data_copy::Ptr{parsec_data_copy_t}
    dc::Ptr{parsec_data_collection_t}
    last_user::parsec_dtd_tile_user_t
    last_writer::parsec_dtd_tile_user_t
    atomic_write::parsec_dtd_tile_atomic_write_t
end

const parsec_dtd_tile_t = parsec_dtd_tile_s

function parsec_dtd_tile_of(dc, key)
    ccall((:parsec_dtd_tile_of, libparsec), Ptr{parsec_dtd_tile_t}, (Ptr{parsec_data_collection_t}, parsec_data_key_t), dc, key)
end

# typedef int ( * parsec_future_is_ready_t ) ( parsec_base_future_t * )
const parsec_future_is_ready_t = Ptr{Cvoid}

# typedef void ( * parsec_future_set_t ) ( parsec_base_future_t * , void * )
const parsec_future_set_t = Ptr{Cvoid}

# typedef void * ( * parsec_future_get_or_trigger_t ) ( parsec_base_future_t * , ... )
const parsec_future_get_or_trigger_t = Ptr{Cvoid}

# typedef void * ( * parsec_future_get_t ) ( parsec_base_future_t * )
const parsec_future_get_t = Ptr{Cvoid}

# typedef void ( * parsec_future_init_t ) ( parsec_base_future_t * , parsec_future_cb_fulfill , ... )
const parsec_future_init_t = Ptr{Cvoid}

struct parsec_future_fn_t
    is_ready::parsec_future_is_ready_t
    set::parsec_future_set_t
    get_or_trigger::parsec_future_get_or_trigger_t
    get::parsec_future_get_t
    future_init::parsec_future_init_t
end

# typedef void ( * parsec_future_cb_fulfill ) ( parsec_base_future_t * , ... )
const parsec_future_cb_fulfill = Ptr{Cvoid}

struct parsec_base_future_t
    item::parsec_list_item_t
    future_class::Ptr{parsec_future_fn_t}
    status::UInt8
    tracked_data::Ptr{Cvoid}
    cb_fulfill::parsec_future_cb_fulfill
    future_lock::parsec_atomic_lock_t
end

function __parsec_data_copy_release(copy)
    ccall((:__parsec_data_copy_release, libparsec), Cvoid, (Ptr{Ptr{parsec_data_copy_t}},), copy)
end

function __parsec_data_copy_retain(copy)
    ccall((:__parsec_data_copy_retain, libparsec), Cvoid, (Ptr{parsec_data_copy_t},), copy)
end

mutable struct parsec_profiling_stream_s end

const parsec_profiling_stream_t = parsec_profiling_stream_s

function parsec_profiling_trace_flags(context, key, event_id, taskpool_id, info, flags)
    ccall((:parsec_profiling_trace_flags, libparsec), Cint, (Ptr{parsec_profiling_stream_t}, Cint, UInt64, UInt32, Ptr{Cvoid}, UInt16), context, key, event_id, taskpool_id, info, flags)
end

# typedef void * ( parsec_profiling_info_fn_t ) ( void * dst , const void * data , size_t size )
const parsec_profiling_info_fn_t = Cvoid

function parsec_profiling_trace_flags_info_fn(context, key, event_id, taskpool_id, info_fn, info_data, flags)
    ccall((:parsec_profiling_trace_flags_info_fn, libparsec), Cint, (Ptr{parsec_profiling_stream_t}, Cint, UInt64, UInt32, Ptr{parsec_profiling_info_fn_t}, Ptr{Cvoid}, UInt16), context, key, event_id, taskpool_id, info_fn, info_data, flags)
end

function parsec_mempool_construct(mempool, obj_class, elt_size, pool_offset, nbthreads)
    ccall((:parsec_mempool_construct, libparsec), Cvoid, (Ptr{parsec_mempool_t}, Ptr{parsec_class_t}, Csize_t, Csize_t, Cuint), mempool, obj_class, elt_size, pool_offset, nbthreads)
end

const data_repo_entry_t = data_repo_entry_s

function __data_repo_lookup_entry_and_create(es, repo, key)
    ccall((:__data_repo_lookup_entry_and_create, libparsec), Ptr{data_repo_entry_t}, (Ptr{parsec_execution_stream_t}, Ptr{data_repo_t}, parsec_key_t), es, repo, key)
end

function __data_repo_entry_used_once(repo, key)
    ccall((:__data_repo_entry_used_once, libparsec), Cvoid, (Ptr{data_repo_t}, parsec_key_t), repo, key)
end

function __data_repo_entry_addto_usage_limit(repo, key, usagelmt)
    ccall((:__data_repo_entry_addto_usage_limit, libparsec), Cvoid, (Ptr{data_repo_t}, parsec_key_t, UInt32), repo, key, usagelmt)
end

const parsec_info_id_t = Cint

struct parsec_arena_datatype_s
    super::parsec_object_t
    arena::Ptr{parsec_arena_t}
    opaque_dtt::parsec_datatype_t
    ht_item::parsec_hash_table_item_t
end

const parsec_arena_datatype_t = parsec_arena_datatype_s

@cenum parsec_matrix_uplo_e::UInt32 begin
    PARSEC_MATRIX_UPPER = 121
    PARSEC_MATRIX_LOWER = 122
    PARSEC_MATRIX_FULL = 123
end

const parsec_matrix_uplo_t = parsec_matrix_uplo_e

function parsec_matrix_arena_datatype_define_type(adt, oldtype, uplo, diag, m, n, ld, alignment, resized)
    ccall((:parsec_matrix_arena_datatype_define_type, libparsec), Cint, (Ptr{parsec_arena_datatype_t}, parsec_datatype_t, parsec_matrix_uplo_t, Cint, Cuint, Cuint, Cuint, Csize_t, Cint), adt, oldtype, uplo, diag, m, n, ld, alignment, resized)
end

function parsec_matrix_arena_datatype_destruct_free_type(adt)
    ccall((:parsec_matrix_arena_datatype_destruct_free_type, libparsec), Cint, (Ptr{parsec_arena_datatype_t},), adt)
end

function parsec_matrix_add2arena(adt, oldtype, uplo, diag, m, n, ld, alignment, resized)
    ccall((:parsec_matrix_add2arena, libparsec), Cint, (Ptr{parsec_arena_datatype_t}, parsec_datatype_t, parsec_matrix_uplo_t, Cint, Cuint, Cuint, Cuint, Csize_t, Cint), adt, oldtype, uplo, diag, m, n, ld, alignment, resized)
end

function parsec_add2arena(adt, oldtype, uplo, diag, m, n, ld, alignment, resized)
    ccall((:parsec_add2arena, libparsec), Cint, (Ptr{parsec_arena_datatype_t}, parsec_datatype_t, parsec_matrix_uplo_t, Cint, Cuint, Cuint, Cuint, Csize_t, Cint), adt, oldtype, uplo, diag, m, n, ld, alignment, resized)
end

function parsec_obj_destruct(object)
    ccall((:parsec_obj_destruct, libparsec), Cvoid, (Ptr{parsec_object_t},), object)
end

function parsec_class_initialize(cls)
    ccall((:parsec_class_initialize, libparsec), Cvoid, (Ptr{parsec_class_t},), cls)
end

function parsec_class_finalize()
    ccall((:parsec_class_finalize, libparsec), Cvoid, ())
end

function parsec_obj_run_constructors(object)
    ccall((:parsec_obj_run_constructors, libparsec), Cvoid, (Ptr{parsec_object_t},), object)
end

function parsec_obj_init(object, cls, allocator)
    ccall((:parsec_obj_init, libparsec), Ptr{parsec_object_t}, (Ptr{parsec_object_t}, Ptr{parsec_class_t}, Ptr{parsec_obj_allocator_t}), object, cls, allocator)
end

function parsec_list_item_from_storage(storage)
    ccall((:parsec_list_item_from_storage, libparsec), Ptr{parsec_list_item_t}, (Ptr{Cvoid},), storage)
end

function parsec_list_item_ring(first, last)
    ccall((:parsec_list_item_ring, libparsec), Ptr{parsec_list_item_t}, (Ptr{parsec_list_item_t}, Ptr{parsec_list_item_t}), first, last)
end

function parsec_list_item_ring_push(ring, item)
    ccall((:parsec_list_item_ring_push, libparsec), Ptr{parsec_list_item_t}, (Ptr{parsec_list_item_t}, Ptr{parsec_list_item_t}), ring, item)
end

function parsec_list_item_ring_merge(ring1, ring2)
    ccall((:parsec_list_item_ring_merge, libparsec), Ptr{parsec_list_item_t}, (Ptr{parsec_list_item_t}, Ptr{parsec_list_item_t}), ring1, ring2)
end

function parsec_list_item_ring_chop(item)
    ccall((:parsec_list_item_ring_chop, libparsec), Ptr{parsec_list_item_t}, (Ptr{parsec_list_item_t},), item)
end

function parsec_list_item_ring_push_sorted(ring, item, off)
    ccall((:parsec_list_item_ring_push_sorted, libparsec), Ptr{parsec_list_item_t}, (Ptr{parsec_list_item_t}, Ptr{parsec_list_item_t}, Csize_t), ring, item, off)
end

function parsec_mfence()
    ccall((:parsec_mfence, libparsec), Cvoid, ())
end

function parsec_atomic_wmb()
    ccall((:parsec_atomic_wmb, libparsec), Cvoid, ())
end

function parsec_atomic_rmb()
    ccall((:parsec_atomic_rmb, libparsec), Cvoid, ())
end

function parsec_atomic_cas_int32(location, old_value, new_value)
    ccall((:parsec_atomic_cas_int32, libparsec), Cint, (Ptr{Int32}, Int32, Int32), location, old_value, new_value)
end

function parsec_atomic_cas_int64(location, old_value, new_value)
    ccall((:parsec_atomic_cas_int64, libparsec), Cint, (Ptr{Int64}, Int64, Int64), location, old_value, new_value)
end

function parsec_atomic_cas_int128(location, old_value, new_value)
    ccall((:parsec_atomic_cas_int128, libparsec), Cint, (Ptr{Int128}, Int128, Int128), location, old_value, new_value)
end

function parsec_atomic_cas_ptr(location, old_value, new_value)
    ccall((:parsec_atomic_cas_ptr, libparsec), Cint, (Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid}), location, old_value, new_value)
end

function parsec_atomic_fetch_or_int32(arg1, arg2)
    ccall((:parsec_atomic_fetch_or_int32, libparsec), Int32, (Ptr{Int32}, Int32), arg1, arg2)
end

function parsec_atomic_fetch_or_int64(arg1, arg2)
    ccall((:parsec_atomic_fetch_or_int64, libparsec), Int64, (Ptr{Int64}, Int64), arg1, arg2)
end

function parsec_atomic_fetch_and_int32(arg1, arg2)
    ccall((:parsec_atomic_fetch_and_int32, libparsec), Int32, (Ptr{Int32}, Int32), arg1, arg2)
end

function parsec_atomic_fetch_and_int64(arg1, arg2)
    ccall((:parsec_atomic_fetch_and_int64, libparsec), Int64, (Ptr{Int64}, Int64), arg1, arg2)
end

function parsec_atomic_fetch_or_int128(arg1, arg2)
    ccall((:parsec_atomic_fetch_or_int128, libparsec), Int128, (Ptr{Int128}, Int128), arg1, arg2)
end

function parsec_atomic_fetch_and_int128(arg1, arg2)
    ccall((:parsec_atomic_fetch_and_int128, libparsec), Int128, (Ptr{Int128}, Int128), arg1, arg2)
end

function parsec_atomic_fetch_add_int32(arg1, arg2)
    ccall((:parsec_atomic_fetch_add_int32, libparsec), Int32, (Ptr{Int32}, Int32), arg1, arg2)
end

function parsec_atomic_fetch_inc_int32(arg1)
    ccall((:parsec_atomic_fetch_inc_int32, libparsec), Int32, (Ptr{Int32},), arg1)
end

function parsec_atomic_fetch_sub_int32(arg1, arg2)
    ccall((:parsec_atomic_fetch_sub_int32, libparsec), Int32, (Ptr{Int32}, Int32), arg1, arg2)
end

function parsec_atomic_fetch_dec_int32(arg1)
    ccall((:parsec_atomic_fetch_dec_int32, libparsec), Int32, (Ptr{Int32},), arg1)
end

function parsec_atomic_fetch_add_int64(arg1, arg2)
    ccall((:parsec_atomic_fetch_add_int64, libparsec), Int64, (Ptr{Int64}, Int64), arg1, arg2)
end

function parsec_atomic_fetch_inc_int64(arg1)
    ccall((:parsec_atomic_fetch_inc_int64, libparsec), Int64, (Ptr{Int64},), arg1)
end

function parsec_atomic_fetch_sub_int64(arg1, arg2)
    ccall((:parsec_atomic_fetch_sub_int64, libparsec), Int64, (Ptr{Int64}, Int64), arg1, arg2)
end

function parsec_atomic_fetch_dec_int64(arg1)
    ccall((:parsec_atomic_fetch_dec_int64, libparsec), Int64, (Ptr{Int64},), arg1)
end

function parsec_atomic_fetch_add_int128(arg1, arg2)
    ccall((:parsec_atomic_fetch_add_int128, libparsec), Int128, (Ptr{Int128}, Int128), arg1, arg2)
end

function parsec_atomic_fetch_inc_int128(arg1)
    ccall((:parsec_atomic_fetch_inc_int128, libparsec), Int128, (Ptr{Int128},), arg1)
end

function parsec_atomic_fetch_sub_int128(arg1, arg2)
    ccall((:parsec_atomic_fetch_sub_int128, libparsec), Int128, (Ptr{Int128}, Int128), arg1, arg2)
end

function parsec_atomic_fetch_dec_int128(arg1)
    ccall((:parsec_atomic_fetch_dec_int128, libparsec), Int128, (Ptr{Int128},), arg1)
end

function parsec_atomic_lock_init(atomic_lock)
    ccall((:parsec_atomic_lock_init, libparsec), Cvoid, (Ptr{parsec_atomic_lock_t},), atomic_lock)
end

function parsec_atomic_lock(atomic_lock)
    ccall((:parsec_atomic_lock, libparsec), Cvoid, (Ptr{parsec_atomic_lock_t},), atomic_lock)
end

function parsec_atomic_unlock(atomic_lock)
    ccall((:parsec_atomic_unlock, libparsec), Cvoid, (Ptr{parsec_atomic_lock_t},), atomic_lock)
end

function parsec_atomic_trylock(atomic_lock)
    ccall((:parsec_atomic_trylock, libparsec), Cint, (Ptr{parsec_atomic_lock_t},), atomic_lock)
end

function parsec_list_is_empty(list)
    ccall((:parsec_list_is_empty, libparsec), Cint, (Ptr{parsec_list_t},), list)
end

function parsec_list_nolock_is_empty(list)
    ccall((:parsec_list_nolock_is_empty, libparsec), Cint, (Ptr{parsec_list_t},), list)
end

function parsec_list_nolock_contains(list, item)
    ccall((:parsec_list_nolock_contains, libparsec), Cint, (Ptr{parsec_list_t}, Ptr{parsec_list_item_t}), list, item)
end

function parsec_list_nolock_add_after(list, position, item)
    ccall((:parsec_list_nolock_add_after, libparsec), Cvoid, (Ptr{parsec_list_t}, Ptr{parsec_list_item_t}, Ptr{parsec_list_item_t}), list, position, item)
end

function parsec_list_add_after(list, position, item)
    ccall((:parsec_list_add_after, libparsec), Cvoid, (Ptr{parsec_list_t}, Ptr{parsec_list_item_t}, Ptr{parsec_list_item_t}), list, position, item)
end

function parsec_list_nolock_remove(list, item)
    ccall((:parsec_list_nolock_remove, libparsec), Ptr{parsec_list_item_t}, (Ptr{parsec_list_t}, Ptr{parsec_list_item_t}), list, item)
end

function parsec_list_push_sorted(list, item, offset)
    ccall((:parsec_list_push_sorted, libparsec), Cvoid, (Ptr{parsec_list_t}, Ptr{parsec_list_item_t}, Csize_t), list, item, offset)
end

function parsec_list_nolock_push_sorted(list, item, offset)
    ccall((:parsec_list_nolock_push_sorted, libparsec), Cvoid, (Ptr{parsec_list_t}, Ptr{parsec_list_item_t}, Csize_t), list, item, offset)
end

function parsec_list_chain_sorted(list, items, offset)
    ccall((:parsec_list_chain_sorted, libparsec), Cvoid, (Ptr{parsec_list_t}, Ptr{parsec_list_item_t}, Csize_t), list, items, offset)
end

function parsec_list_nolock_chain_sorted(list, items, offset)
    ccall((:parsec_list_nolock_chain_sorted, libparsec), Cvoid, (Ptr{parsec_list_t}, Ptr{parsec_list_item_t}, Csize_t), list, items, offset)
end

function parsec_list_sort(list, offset)
    ccall((:parsec_list_sort, libparsec), Cvoid, (Ptr{parsec_list_t}, Csize_t), list, offset)
end

function parsec_list_nolock_sort(list, offset)
    ccall((:parsec_list_nolock_sort, libparsec), Cvoid, (Ptr{parsec_list_t}, Csize_t), list, offset)
end

function parsec_list_pop_front(list)
    ccall((:parsec_list_pop_front, libparsec), Ptr{parsec_list_item_t}, (Ptr{parsec_list_t},), list)
end

function parsec_list_pop_back(list)
    ccall((:parsec_list_pop_back, libparsec), Ptr{parsec_list_item_t}, (Ptr{parsec_list_t},), list)
end

function parsec_list_try_pop_front(list)
    ccall((:parsec_list_try_pop_front, libparsec), Ptr{parsec_list_item_t}, (Ptr{parsec_list_t},), list)
end

function parsec_list_try_pop_back(list)
    ccall((:parsec_list_try_pop_back, libparsec), Ptr{parsec_list_item_t}, (Ptr{parsec_list_t},), list)
end

function parsec_list_chain_front(list, items)
    ccall((:parsec_list_chain_front, libparsec), Cvoid, (Ptr{parsec_list_t}, Ptr{parsec_list_item_t}), list, items)
end

function parsec_list_chain_back(list, items)
    ccall((:parsec_list_chain_back, libparsec), Cvoid, (Ptr{parsec_list_t}, Ptr{parsec_list_item_t}), list, items)
end

function parsec_list_unchain(list)
    ccall((:parsec_list_unchain, libparsec), Ptr{parsec_list_item_t}, (Ptr{parsec_list_t},), list)
end

function parsec_list_nolock_pop_front(list)
    ccall((:parsec_list_nolock_pop_front, libparsec), Ptr{parsec_list_item_t}, (Ptr{parsec_list_t},), list)
end

function parsec_list_nolock_pop_back(list)
    ccall((:parsec_list_nolock_pop_back, libparsec), Ptr{parsec_list_item_t}, (Ptr{parsec_list_t},), list)
end

function parsec_list_nolock_push_front(list, item)
    ccall((:parsec_list_nolock_push_front, libparsec), Cvoid, (Ptr{parsec_list_t}, Ptr{parsec_list_item_t}), list, item)
end

function parsec_list_nolock_push_back(list, item)
    ccall((:parsec_list_nolock_push_back, libparsec), Cvoid, (Ptr{parsec_list_t}, Ptr{parsec_list_item_t}), list, item)
end

function parsec_list_nolock_chain_front(list, items)
    ccall((:parsec_list_nolock_chain_front, libparsec), Cvoid, (Ptr{parsec_list_t}, Ptr{parsec_list_item_t}), list, items)
end

function parsec_list_nolock_chain_back(list, items)
    ccall((:parsec_list_nolock_chain_back, libparsec), Cvoid, (Ptr{parsec_list_t}, Ptr{parsec_list_item_t}), list, items)
end

function parsec_list_nolock_unchain(list)
    ccall((:parsec_list_nolock_unchain, libparsec), Ptr{parsec_list_item_t}, (Ptr{parsec_list_t},), list)
end

function parsec_list_nolock_chain_sort_mergesort(list, off)
    ccall((:parsec_list_nolock_chain_sort_mergesort, libparsec), Cvoid, (Ptr{parsec_list_t}, Csize_t), list, off)
end

# typedef void ( * parsec_external_fini_cb_t ) ( void * )
const parsec_external_fini_cb_t = Ptr{Cvoid}

struct parsec_external_fini_s
    cb::parsec_external_fini_cb_t
    data::Ptr{Cvoid}
end

const parsec_external_fini_t = parsec_external_fini_s

const remote_dep_datakey_t = Culong

struct remote_dep_wire_activate_s
    deps::remote_dep_datakey_t
    output_mask::remote_dep_datakey_t
    taskpool_id::UInt32
    task_class_id::UInt16
    length::UInt16
    root::UInt32
    bcast_mask::UInt32
    locals::NTuple{20, parsec_assignment_t}
end

const remote_dep_wire_activate_t = remote_dep_wire_activate_s

struct parsec_dep_type_description_s
    arena::Ptr{parsec_arena_s}
    src_datatype::parsec_datatype_t
    src_count::UInt64
    src_displ::Int64
    dst_datatype::parsec_datatype_t
    dst_count::UInt64
    dst_displ::Int64
end

# typedef int ( * parsec_future_cb_match ) ( parsec_base_future_t * , ... )
const parsec_future_cb_match = Ptr{Cvoid}

# typedef void ( * parsec_future_cb_cleanup ) ( parsec_base_future_t * , ... )
const parsec_future_cb_cleanup = Ptr{Cvoid}

struct parsec_datacopy_future_t
    super::parsec_base_future_t
    cb_fulfill_data_in::Ptr{Cvoid}
    cb_match::parsec_future_cb_match
    cb_match_data_in::Ptr{Cvoid}
    cb_cleanup::parsec_future_cb_cleanup
    nested_futures::Ptr{parsec_list_t}
    nested_enable::Cint
end

struct parsec_dep_data_description_s
    data::Ptr{parsec_data_copy_s}
    _local::parsec_dep_type_description_s
    remote::parsec_dep_type_description_s
    data_future::Ptr{parsec_datacopy_future_t}
    preferred_device::Int32
end

struct remote_dep_output_param_s
    super::parsec_list_item_t
    parent::Ptr{Cvoid} # parent::Ptr{parsec_remote_deps_t}
    data::parsec_dep_data_description_s
    deps_mask::UInt32
    priority::Int32
    count_bits::UInt32
    rank_bits::Ptr{UInt32}
end

function Base.getproperty(x::remote_dep_output_param_s, f::Symbol)
    f === :parent && return Ptr{parsec_remote_deps_t}(getfield(x, f))
    return getfield(x, f)
end

struct parsec_remote_deps_s
    super::parsec_list_item_t
    origin::Ptr{parsec_lifo_t}
    taskpool::Ptr{parsec_taskpool_s}
    pending_ack::Int32
    from::Int32
    root::Int32
    incoming_mask::UInt32
    outgoing_mask::UInt32
    pinned_mask::UInt32
    dtd_reader_mask::UInt32
    msg::remote_dep_wire_activate_t
    eager_msg::Ptr{Cvoid}
    max_priority::Int32
    priority::Int32
    remote_dep_fw_mask::Ptr{UInt32}
    repo_entry::Ptr{data_repo_entry_s}
    output::NTuple{1, remote_dep_output_param_s}
end

const parsec_remote_deps_t = parsec_remote_deps_s

const parsec_dc_t = parsec_data_collection_t

const parsec_dep_data_description_t = parsec_dep_data_description_s

const parsec_dep_type_description_t = parsec_dep_type_description_s

struct parsec_reshape_promise_description_s
    data::Ptr{parsec_data_copy_s}
    _local::Ptr{parsec_dep_type_description_s}
    remote_recv_guard::UInt32
end

const parsec_reshape_promise_description_t = parsec_reshape_promise_description_s

@cenum parsec_hook_return_e::Int32 begin
    PARSEC_HOOK_RETURN_DONE = 0
    PARSEC_HOOK_RETURN_AGAIN = -1
    PARSEC_HOOK_RETURN_NEXT = -2
    PARSEC_HOOK_RETURN_DISABLE = -3
    PARSEC_HOOK_RETURN_ASYNC = -4
    PARSEC_HOOK_RETURN_ERROR = -5
end

const parsec_hook_return_t = parsec_hook_return_e

function parsec_init(nb_cores, pargc, pargv)
    ccall((:parsec_init, libparsec), Ptr{parsec_context_t}, (Cint, Ptr{Cint}, Ptr{Ptr{Ptr{Cchar}}}), nb_cores, pargc, pargv)
end

function parsec_version(version_major, version_minor, version_release)
    ccall((:parsec_version, libparsec), Cint, (Ptr{Cint}, Ptr{Cint}, Ptr{Cint}), version_major, version_minor, version_release)
end

function parsec_version_ex(len, version_string)
    ccall((:parsec_version_ex, libparsec), Cint, (Csize_t, Ptr{Cchar}), len, version_string)
end

function parsec_remote_dep_set_ctx(context, opaque_comm_ctx)
    ccall((:parsec_remote_dep_set_ctx, libparsec), Cint, (Ptr{parsec_context_t}, Cptrdiff_t), context, opaque_comm_ctx)
end

function parsec_abort(pcontext, status)
    ccall((:parsec_abort, libparsec), Cvoid, (Ptr{parsec_context_t}, Cint), pcontext, status)
end

function parsec_fini(pcontext)
    ccall((:parsec_fini, libparsec), Cint, (Ptr{Ptr{parsec_context_t}},), pcontext)
end

function parsec_context_at_fini(cb, data)
    ccall((:parsec_context_at_fini, libparsec), Cvoid, (parsec_external_fini_cb_t, Ptr{Cvoid}), cb, data)
end

function parsec_context_add_taskpool(context, tp)
    ccall((:parsec_context_add_taskpool, libparsec), Cint, (Ptr{parsec_context_t}, Ptr{parsec_taskpool_t}), context, tp)
end

function parsec_context_remove_taskpool(tp)
    ccall((:parsec_context_remove_taskpool, libparsec), Cint, (Ptr{parsec_taskpool_t},), tp)
end

@cenum parsec_context_query_cmd_e::UInt32 begin
    PARSEC_CONTEXT_QUERY_NODES = 0
    PARSEC_CONTEXT_QUERY_RANK = 1
    PARSEC_CONTEXT_QUERY_DEVICES = 2
    PARSEC_CONTEXT_QUERY_DEVICES_FULL_PEER_ACCESS = 3
    PARSEC_CONTEXT_QUERY_CORES = 4
    PARSEC_CONTEXT_QUERY_ACTIVE_TASKPOOLS = 5
end

const parsec_context_query_cmd_t = parsec_context_query_cmd_e

function parsec_context_start(context)
    ccall((:parsec_context_start, libparsec), Cint, (Ptr{parsec_context_t},), context)
end

function parsec_context_test(context)
    ccall((:parsec_context_test, libparsec), Cint, (Ptr{parsec_context_t},), context)
end

function parsec_context_wait(context)
    ccall((:parsec_context_wait, libparsec), Cint, (Ptr{parsec_context_t},), context)
end

function parsec_taskpool_wait(tp)
    ccall((:parsec_taskpool_wait, libparsec), Cint, (Ptr{parsec_taskpool_t},), tp)
end

function parsec_taskpool_test(tp)
    ccall((:parsec_taskpool_test, libparsec), Cint, (Ptr{parsec_taskpool_t},), tp)
end

function parsec_taskpool_set_complete_callback(parsec_tp, complete_cb, complete_data)
    ccall((:parsec_taskpool_set_complete_callback, libparsec), Cint, (Ptr{parsec_taskpool_t}, parsec_event_cb_t, Ptr{Cvoid}), parsec_tp, complete_cb, complete_data)
end

function parsec_taskpool_get_complete_callback(parsec_tp, complete_cb, complete_data)
    ccall((:parsec_taskpool_get_complete_callback, libparsec), Cint, (Ptr{parsec_taskpool_t}, Ptr{parsec_event_cb_t}, Ptr{Ptr{Cvoid}}), parsec_tp, complete_cb, complete_data)
end

function parsec_taskpool_set_enqueue_callback(parsec_tp, enqueue_cb, enqueue_data)
    ccall((:parsec_taskpool_set_enqueue_callback, libparsec), Cint, (Ptr{parsec_taskpool_t}, parsec_event_cb_t, Ptr{Cvoid}), parsec_tp, enqueue_cb, enqueue_data)
end

function parsec_taskpool_get_enqueue_callback(parsec_tp, enqueue_cb, enqueue_data)
    ccall((:parsec_taskpool_get_enqueue_callback, libparsec), Cint, (Ptr{parsec_taskpool_t}, Ptr{parsec_event_cb_t}, Ptr{Ptr{Cvoid}}), parsec_tp, enqueue_cb, enqueue_data)
end

function parsec_taskpool_lookup(taskpool_id)
    ccall((:parsec_taskpool_lookup, libparsec), Ptr{parsec_taskpool_t}, (UInt32,), taskpool_id)
end

function parsec_taskpool_reserve_id(tp)
    ccall((:parsec_taskpool_reserve_id, libparsec), Cint, (Ptr{parsec_taskpool_t},), tp)
end

function parsec_taskpool_register(tp)
    ccall((:parsec_taskpool_register, libparsec), Cint, (Ptr{parsec_taskpool_t},), tp)
end

function parsec_taskpool_unregister(tp)
    ccall((:parsec_taskpool_unregister, libparsec), Cvoid, (Ptr{parsec_taskpool_t},), tp)
end

function parsec_taskpool_sync_ids_context(comm)
    ccall((:parsec_taskpool_sync_ids_context, libparsec), Cvoid, (Cptrdiff_t,), comm)
end

function parsec_taskpool_sync_ids()
    ccall((:parsec_taskpool_sync_ids, libparsec), Cvoid, ())
end

function parsec_my_execution_stream()
    ccall((:parsec_my_execution_stream, libparsec), Ptr{parsec_execution_stream_t}, ())
end

function parsec_compose(start, next)
    ccall((:parsec_compose, libparsec), Ptr{parsec_taskpool_t}, (Ptr{parsec_taskpool_t}, Ptr{parsec_taskpool_t}), start, next)
end

function parsec_taskpool_free(tp)
    ccall((:parsec_taskpool_free, libparsec), Cvoid, (Ptr{parsec_taskpool_t},), tp)
end

function parsec_taskpool_trim_chores(tp, spec)
    ccall((:parsec_taskpool_trim_chores, libparsec), Cint, (Ptr{parsec_taskpool_t}, Ptr{Cchar}), tp, spec)
end

function parsec_taskpool_enable(tp, startup_queue, local_task, es, distributed)
    ccall((:parsec_taskpool_enable, libparsec), Cint, (Ptr{parsec_taskpool_t}, Ptr{Ptr{parsec_task_t}}, Ptr{parsec_task_t}, Ptr{parsec_execution_stream_t}, Cint), tp, startup_queue, local_task, es, distributed)
end

function parsec_usage()
    ccall((:parsec_usage, libparsec), Cvoid, ())
end

function parsec_taskpool_set_priority(taskpool, new_priority)
    ccall((:parsec_taskpool_set_priority, libparsec), Int32, (Ptr{parsec_taskpool_t}, Int32), taskpool, new_priority)
end

function parsec_task_snprintf(str, size, task)
    ccall((:parsec_task_snprintf, libparsec), Ptr{Cchar}, (Ptr{Cchar}, Csize_t, Ptr{parsec_task_t}), str, size, task)
end

function parsec_snprintf_assignments(str, size, _function, locals)
    ccall((:parsec_snprintf_assignments, libparsec), Ptr{Cchar}, (Ptr{Cchar}, Csize_t, Ptr{parsec_task_class_s}, Ptr{parsec_assignment_s}), str, size, _function, locals)
end

function parsec_enqueue(context, tp)
    ccall((:parsec_enqueue, libparsec), Cint, (Ptr{parsec_context_t}, Ptr{parsec_taskpool_t}), context, tp)
end

@cenum var"##Ctag#277"::Int32 begin
    PARSEC_SUCCESS = 0
    PARSEC_ERROR = -1
    PARSEC_ERR_OUT_OF_RESOURCE = -2
    PARSEC_ERR_NOT_FOUND = -3
    PARSEC_ERR_BAD_PARAM = -4
    PARSEC_ERR_EXISTS = -5
    PARSEC_ERR_NOT_IMPLEMENTED = -6
    PARSEC_ERR_NOT_SUPPORTED = -7
    PARSEC_ERR_VALUE_OUT_OF_BOUNDS = -8
    PARSEC_ERR_TRUNCATE = -9
    PARSEC_ERR_DEVICE = -10
end

function parsec_type_size(type, size)
    ccall((:parsec_type_size, libparsec), Cint, (parsec_datatype_t, Ptr{Cint}), type, size)
end

function parsec_type_extent(type, lb, extent)
    ccall((:parsec_type_extent, libparsec), Cint, (parsec_datatype_t, Ptr{Cptrdiff_t}, Ptr{Cptrdiff_t}), type, lb, extent)
end

function parsec_type_free(type)
    ccall((:parsec_type_free, libparsec), Cint, (Ptr{parsec_datatype_t},), type)
end

function parsec_type_create_contiguous(count, oldtype, newtype)
    ccall((:parsec_type_create_contiguous, libparsec), Cint, (Cint, parsec_datatype_t, Ptr{parsec_datatype_t}), count, oldtype, newtype)
end

function parsec_type_create_vector(count, blocklength, stride, oldtype, newtype)
    ccall((:parsec_type_create_vector, libparsec), Cint, (Cint, Cint, Cint, parsec_datatype_t, Ptr{parsec_datatype_t}), count, blocklength, stride, oldtype, newtype)
end

function parsec_type_create_hvector(count, blocklength, stride, oldtype, newtype)
    ccall((:parsec_type_create_hvector, libparsec), Cint, (Cint, Cint, Cptrdiff_t, parsec_datatype_t, Ptr{parsec_datatype_t}), count, blocklength, stride, oldtype, newtype)
end

function parsec_type_create_indexed(count, array_of_blocklengths, array_of_displacements, oldtype, newtype)
    ccall((:parsec_type_create_indexed, libparsec), Cint, (Cint, Ptr{Cint}, Ptr{Cint}, parsec_datatype_t, Ptr{parsec_datatype_t}), count, array_of_blocklengths, array_of_displacements, oldtype, newtype)
end

function parsec_type_create_indexed_block(count, blocklength, array_of_displacements, oldtype, newtype)
    ccall((:parsec_type_create_indexed_block, libparsec), Cint, (Cint, Cint, Ptr{Cint}, parsec_datatype_t, Ptr{parsec_datatype_t}), count, blocklength, array_of_displacements, oldtype, newtype)
end

function parsec_type_create_struct(count, array_of_blocklengths, array_of_displacements, array_of_types, newtype)
    ccall((:parsec_type_create_struct, libparsec), Cint, (Cint, Ptr{Cint}, Ptr{Cptrdiff_t}, Ptr{parsec_datatype_t}, Ptr{parsec_datatype_t}), count, array_of_blocklengths, array_of_displacements, array_of_types, newtype)
end

function parsec_type_create_resized(oldtype, lb, extent, newtype)
    ccall((:parsec_type_create_resized, libparsec), Cint, (parsec_datatype_t, Cptrdiff_t, Cptrdiff_t, Ptr{parsec_datatype_t}), oldtype, lb, extent, newtype)
end

function parsec_type_match(dtt1, dtt2)
    ccall((:parsec_type_match, libparsec), Cint, (parsec_datatype_t, parsec_datatype_t), dtt1, dtt2)
end

function parsec_type_contiguous(dtt)
    ccall((:parsec_type_contiguous, libparsec), Cint, (parsec_datatype_t,), dtt)
end

function parsec_type_contiguous_in_order(dtt)
    ccall((:parsec_type_contiguous_in_order, libparsec), Cint, (parsec_datatype_t,), dtt)
end

function parsec_data_init(context)
    ccall((:parsec_data_init, libparsec), Cint, (Ptr{parsec_context_s},), context)
end

function parsec_data_fini(context)
    ccall((:parsec_data_fini, libparsec), Cint, (Ptr{parsec_context_s},), context)
end

function parsec_data_get_copy(data, device)
    ccall((:parsec_data_get_copy, libparsec), Ptr{parsec_data_copy_t}, (Ptr{parsec_data_t}, UInt32), data, device)
end

function parsec_data_copy_new(data, device, dtt, flags)
    ccall((:parsec_data_copy_new, libparsec), Ptr{parsec_data_copy_t}, (Ptr{parsec_data_t}, UInt8, parsec_datatype_t, parsec_data_flag_t), data, device, dtt, flags)
end

function parsec_data_copy_release(copy)
    ccall((:parsec_data_copy_release, libparsec), Cvoid, (Ptr{parsec_data_copy_t},), copy)
end

function parsec_data_copy_get_ptr(data)
    ccall((:parsec_data_copy_get_ptr, libparsec), Ptr{Cvoid}, (Ptr{parsec_data_copy_t},), data)
end

function parsec_data_get_ptr(data, device)
    ccall((:parsec_data_get_ptr, libparsec), Ptr{Cvoid}, (Ptr{parsec_data_t}, UInt32), data, device)
end

function parsec_data_new()
    ccall((:parsec_data_new, libparsec), Ptr{parsec_data_t}, ())
end

function parsec_data_delete(data)
    ccall((:parsec_data_delete, libparsec), Cvoid, (Ptr{parsec_data_t},), data)
end

function parsec_data_copy_attach(data, copy, device)
    ccall((:parsec_data_copy_attach, libparsec), Cint, (Ptr{parsec_data_t}, Ptr{parsec_data_copy_t}, UInt8), data, copy, device)
end

function parsec_data_copy_detach(data, copy, device)
    ccall((:parsec_data_copy_detach, libparsec), Cint, (Ptr{parsec_data_t}, Ptr{parsec_data_copy_t}, UInt8), data, copy, device)
end

function parsec_data_transfer_ownership_to_copy(map, device, access_mode)
    ccall((:parsec_data_transfer_ownership_to_copy, libparsec), Cint, (Ptr{parsec_data_t}, UInt8, UInt8), map, device, access_mode)
end

function parsec_data_start_transfer_ownership_to_copy(data, device, access_mode)
    ccall((:parsec_data_start_transfer_ownership_to_copy, libparsec), Cint, (Ptr{parsec_data_t}, UInt8, UInt8), data, device, access_mode)
end

function parsec_data_end_transfer_ownership_to_copy(data, device, access_mode)
    ccall((:parsec_data_end_transfer_ownership_to_copy, libparsec), Cvoid, (Ptr{parsec_data_t}, UInt8, UInt8), data, device, access_mode)
end

function parsec_data_copy_dump(copy)
    ccall((:parsec_data_copy_dump, libparsec), Cvoid, (Ptr{parsec_data_copy_t},), copy)
end

function parsec_data_dump(copy)
    ccall((:parsec_data_dump, libparsec), Cvoid, (Ptr{parsec_data_t},), copy)
end

function parsec_data_create(holder, desc, key, ptr, size, flags)
    ccall((:parsec_data_create, libparsec), Ptr{parsec_data_t}, (Ptr{Ptr{parsec_data_t}}, Ptr{parsec_data_collection_t}, parsec_data_key_t, Ptr{Cvoid}, Csize_t, parsec_data_flag_t), holder, desc, key, ptr, size, flags)
end

function parsec_data_create_with_type(desc, key, ptr, size, dtt)
    ccall((:parsec_data_create_with_type, libparsec), Ptr{parsec_data_t}, (Ptr{parsec_data_collection_t}, parsec_data_key_t, Ptr{Cvoid}, Csize_t, parsec_datatype_t), desc, key, ptr, size, dtt)
end

function parsec_data_destroy(holder)
    ccall((:parsec_data_destroy, libparsec), Cvoid, (Ptr{parsec_data_t},), holder)
end

function parsec_arena_datatype_set_type(adt, elem_size, alignment, opaque_dtt)
    ccall((:parsec_arena_datatype_set_type, libparsec), Cint, (Ptr{parsec_arena_datatype_t}, Csize_t, Csize_t, parsec_datatype_t), adt, elem_size, alignment, opaque_dtt)
end

function parsec_arena_datatype_new()
    ccall((:parsec_arena_datatype_new, libparsec), Ptr{parsec_arena_datatype_t}, ())
end

function parsec_arena_datatype_release(adt)
    ccall((:parsec_arena_datatype_release, libparsec), Cvoid, (Ptr{Ptr{parsec_arena_datatype_t}},), adt)
end

function parsec_atomic_rwlock_init(L)
    ccall((:parsec_atomic_rwlock_init, libparsec), Cvoid, (Ptr{parsec_atomic_rwlock_t},), L)
end

function parsec_atomic_rwlock_rdlock(L)
    ccall((:parsec_atomic_rwlock_rdlock, libparsec), Cvoid, (Ptr{parsec_atomic_rwlock_t},), L)
end

function parsec_atomic_rwlock_rdunlock(L)
    ccall((:parsec_atomic_rwlock_rdunlock, libparsec), Cvoid, (Ptr{parsec_atomic_rwlock_t},), L)
end

function parsec_atomic_rwlock_wrlock(L)
    ccall((:parsec_atomic_rwlock_wrlock, libparsec), Cvoid, (Ptr{parsec_atomic_rwlock_t},), L)
end

function parsec_atomic_rwlock_wrunlock(L)
    ccall((:parsec_atomic_rwlock_wrunlock, libparsec), Cvoid, (Ptr{parsec_atomic_rwlock_t},), L)
end

function parsec_hash_tables_init()
    ccall((:parsec_hash_tables_init, libparsec), Cint, ())
end

function parsec_hash_tables_set_nb_threads(nb_threads)
    ccall((:parsec_hash_tables_set_nb_threads, libparsec), Cvoid, (Cint,), nb_threads)
end

function parsec_hash_tables_set_thread_id(thread_id)
    ccall((:parsec_hash_tables_set_thread_id, libparsec), Cvoid, (Cint,), thread_id)
end

function parsec_hash_table_init(ht, offset, nb_bits, key_functions, data)
    ccall((:parsec_hash_table_init, libparsec), Cvoid, (Ptr{parsec_hash_table_t}, Int64, Cint, parsec_key_fn_t, Ptr{Cvoid}), ht, offset, nb_bits, key_functions, data)
end

function parsec_hash_table_lock_bucket(ht, key)
    ccall((:parsec_hash_table_lock_bucket, libparsec), Cvoid, (Ptr{parsec_hash_table_t}, parsec_key_t), ht, key)
end

function parsec_hash_table_lock_bucket_handle(ht, key, handle)
    ccall((:parsec_hash_table_lock_bucket_handle, libparsec), Cvoid, (Ptr{parsec_hash_table_t}, parsec_key_t, Ptr{parsec_key_handle_t}), ht, key, handle)
end

function parsec_hash_table_fini(ht)
    ccall((:parsec_hash_table_fini, libparsec), Cvoid, (Ptr{parsec_hash_table_t},), ht)
end

function parsec_hash_table_nolock_insert(ht, item)
    ccall((:parsec_hash_table_nolock_insert, libparsec), Cvoid, (Ptr{parsec_hash_table_t}, Ptr{parsec_hash_table_item_t}), ht, item)
end

function parsec_hash_table_nolock_insert_handle(ht, handle, item)
    ccall((:parsec_hash_table_nolock_insert_handle, libparsec), Cvoid, (Ptr{parsec_hash_table_t}, Ptr{parsec_key_handle_t}, Ptr{parsec_hash_table_item_t}), ht, handle, item)
end

function parsec_hash_table_nolock_find(ht, key)
    ccall((:parsec_hash_table_nolock_find, libparsec), Ptr{Cvoid}, (Ptr{parsec_hash_table_t}, parsec_key_t), ht, key)
end

function parsec_hash_table_nolock_find_handle(ht, handle)
    ccall((:parsec_hash_table_nolock_find_handle, libparsec), Ptr{Cvoid}, (Ptr{parsec_hash_table_t}, Ptr{parsec_key_handle_t}), ht, handle)
end

function parsec_hash_table_nolock_remove(ht, key)
    ccall((:parsec_hash_table_nolock_remove, libparsec), Ptr{Cvoid}, (Ptr{parsec_hash_table_t}, parsec_key_t), ht, key)
end

function parsec_hash_table_nolock_remove_handle(ht, handle)
    ccall((:parsec_hash_table_nolock_remove_handle, libparsec), Ptr{Cvoid}, (Ptr{parsec_hash_table_t}, Ptr{parsec_key_handle_t}), ht, handle)
end

function parsec_hash_table_find(ht, key)
    ccall((:parsec_hash_table_find, libparsec), Ptr{Cvoid}, (Ptr{parsec_hash_table_t}, parsec_key_t), ht, key)
end

function parsec_hash_table_remove(ht, key)
    ccall((:parsec_hash_table_remove, libparsec), Ptr{Cvoid}, (Ptr{parsec_hash_table_t}, parsec_key_t), ht, key)
end

function parsec_hash_table_item_lookup(ht, item)
    ccall((:parsec_hash_table_item_lookup, libparsec), Ptr{Cvoid}, (Ptr{parsec_hash_table_t}, Ptr{parsec_hash_table_item_t}), ht, item)
end

# typedef void ( * parsec_hash_elem_fct_t ) ( void * item , void * cb_data )
const parsec_hash_elem_fct_t = Ptr{Cvoid}

function parsec_hash_table_for_all(ht, fct, cb_data)
    ccall((:parsec_hash_table_for_all, libparsec), Cvoid, (Ptr{parsec_hash_table_t}, parsec_hash_elem_fct_t, Ptr{Cvoid}), ht, fct, cb_data)
end

function parsec_hash_table_generic_64bits_key_print(buffer, buffer_size, k, user_data)
    ccall((:parsec_hash_table_generic_64bits_key_print, libparsec), Ptr{Cchar}, (Ptr{Cchar}, Csize_t, parsec_key_t, Ptr{Cvoid}), buffer, buffer_size, k, user_data)
end

function parsec_hash_table_generic_64bits_key_hash(k, user_data)
    ccall((:parsec_hash_table_generic_64bits_key_hash, libparsec), UInt64, (parsec_key_t, Ptr{Cvoid}), k, user_data)
end

function parsec_hash_table_stat(ht)
    ccall((:parsec_hash_table_stat, libparsec), Cvoid, (Ptr{parsec_hash_table_t},), ht)
end

function parsec_data_collection_init(d, nodes, myrank)
    ccall((:parsec_data_collection_init, libparsec), Cvoid, (Ptr{parsec_data_collection_t}, Cint, Cint), d, nodes, myrank)
end

function parsec_data_collection_destroy(d)
    ccall((:parsec_data_collection_destroy, libparsec), Cvoid, (Ptr{parsec_data_collection_t},), d)
end

function parsec_data_dist_init()
    ccall((:parsec_data_dist_init, libparsec), Cint, ())
end

function parsec_data_dist_fini()
    ccall((:parsec_data_dist_fini, libparsec), Cint, ())
end

function parsec_dc_register_id(dc, key)
    ccall((:parsec_dc_register_id, libparsec), Cint, (Ptr{parsec_dc_t}, parsec_dc_key_t), dc, key)
end

function parsec_dc_unregister_id(key)
    ccall((:parsec_dc_unregister_id, libparsec), Cint, (parsec_dc_key_t,), key)
end

function parsec_dc_lookup(key)
    ccall((:parsec_dc_lookup, libparsec), Ptr{parsec_dc_t}, (parsec_dc_key_t,), key)
end

function __parsec_schedule(arg1, arg2, distance)
    ccall((:__parsec_schedule, libparsec), Cint, (Ptr{parsec_execution_stream_t}, Ptr{parsec_task_t}, Int32), arg1, arg2, distance)
end

function __parsec_schedule_vp(arg1, arg2, distance)
    ccall((:__parsec_schedule_vp, libparsec), Cint, (Ptr{parsec_execution_stream_t}, Ptr{Ptr{parsec_task_t}}, Int32), arg1, arg2, distance)
end

function __parsec_schedule_flush_private(es)
    ccall((:__parsec_schedule_flush_private, libparsec), Cint, (Ptr{parsec_execution_stream_t},), es)
end

function __parsec_reschedule(es, task)
    ccall((:__parsec_reschedule, libparsec), Cint, (Ptr{parsec_execution_stream_t}, Ptr{parsec_task_t}), es, task)
end

function __parsec_context_wait(es)
    ccall((:__parsec_context_wait, libparsec), Cint, (Ptr{parsec_execution_stream_t},), es)
end

function __parsec_execute(arg1, arg2)
    ccall((:__parsec_execute, libparsec), Cint, (Ptr{parsec_execution_stream_t}, Ptr{parsec_task_t}), arg1, arg2)
end

function __parsec_complete_execution(es, task)
    ccall((:__parsec_complete_execution, libparsec), Cint, (Ptr{parsec_execution_stream_t}, Ptr{parsec_task_t}), es, task)
end

function parsec_taskpool_update_runtime_nbtask(tp, nb_tasks)
    ccall((:parsec_taskpool_update_runtime_nbtask, libparsec), Cint, (Ptr{parsec_taskpool_t}, Int32), tp, nb_tasks)
end

function parsec_taskpool_termination_detected(tp)
    ccall((:parsec_taskpool_termination_detected, libparsec), Cvoid, (Ptr{parsec_taskpool_t},), tp)
end

function parsec_set_scheduler(parsec)
    ccall((:parsec_set_scheduler, libparsec), Cint, (Ptr{parsec_context_t},), parsec)
end

function parsec_remove_scheduler(parsec)
    ccall((:parsec_remove_scheduler, libparsec), Cvoid, (Ptr{parsec_context_t},), parsec)
end

mutable struct parsec_sched_module_s end

struct parsec_output_stream_t
    super::parsec_object_t
    lds_verbose_level::Cint
    lds_syslog_priority::Cint
    lds_syslog_ident::Ptr{Cchar}
    lds_prefix::Ptr{Cchar}
    lds_suffix::Ptr{Cchar}
    lds_is_debugging::Bool
    lds_want_syslog::Bool
    lds_want_stdout::Bool
    lds_want_stderr::Bool
    lds_want_file::Bool
    lds_want_file_append::Bool
    lds_file_suffix::Ptr{Cchar}
end

function parsec_output_init()
    ccall((:parsec_output_init, libparsec), Bool, ())
end

function parsec_output_finalize()
    ccall((:parsec_output_finalize, libparsec), Cvoid, ())
end

function parsec_output_open(lds)
    ccall((:parsec_output_open, libparsec), Cint, (Ptr{parsec_output_stream_t},), lds)
end

function parsec_output_reopen(output_id, lds)
    ccall((:parsec_output_reopen, libparsec), Cint, (Cint, Ptr{parsec_output_stream_t}), output_id, lds)
end

function parsec_output_switch(output_id, enable)
    ccall((:parsec_output_switch, libparsec), Bool, (Cint, Bool), output_id, enable)
end

function parsec_output_reopen_all()
    ccall((:parsec_output_reopen_all, libparsec), Cvoid, ())
end

function parsec_output_close(output_id)
    ccall((:parsec_output_close, libparsec), Cvoid, (Cint,), output_id)
end

function parsec_output_set_verbosity(output_id, level)
    ccall((:parsec_output_set_verbosity, libparsec), Cvoid, (Cint, Cint), output_id, level)
end

function parsec_output_set_output_file_info(dir, prefix, olddir, oldprefix)
    ccall((:parsec_output_set_output_file_info, libparsec), Cvoid, (Ptr{Cchar}, Ptr{Cchar}, Ptr{Ptr{Cchar}}, Ptr{Ptr{Cchar}}), dir, prefix, olddir, oldprefix)
end

function parsec_debug_init()
    ccall((:parsec_debug_init, libparsec), Cvoid, ())
end

function parsec_debug_fini()
    ccall((:parsec_debug_fini, libparsec), Cvoid, ())
end

function parsec_debug_backtrace_save()
    ccall((:parsec_debug_backtrace_save, libparsec), Cvoid, ())
end

function parsec_debug_backtrace_dump()
    ccall((:parsec_debug_backtrace_dump, libparsec), Cvoid, ())
end

function parsec_release_task_to_mempool(es, this_task)
    ccall((:parsec_release_task_to_mempool, libparsec), parsec_hook_return_t, (Ptr{parsec_execution_stream_t}, Ptr{parsec_task_t}), es, this_task)
end

function parsec_release_task_to_mempool_update_nbtasks(es, this_task)
    ccall((:parsec_release_task_to_mempool_update_nbtasks, libparsec), parsec_hook_return_t, (Ptr{parsec_execution_stream_t}, Ptr{parsec_task_t}), es, this_task)
end

function parsec_release_task_to_mempool_and_count_as_runtime_tasks(es, this_task)
    ccall((:parsec_release_task_to_mempool_and_count_as_runtime_tasks, libparsec), parsec_hook_return_t, (Ptr{parsec_execution_stream_t}, Ptr{parsec_task_t}), es, this_task)
end

@cenum parsec_dtd_op_t::UInt32 begin
    PARSEC_INPUT = 1048576
    PARSEC_OUTPUT = 2097152
    PARSEC_INOUT = 3145728
    PARSEC_ATOMIC_WRITE = 6291456
    PARSEC_SCRATCH = 8388608
    PARSEC_VALUE = 9437184
    PARSEC_REF = 10485760
    PARSEC_GET_OP_TYPE = 15728640
    PARSEC_NOT_A_FLOW = 8388608
    PARSEC_AFFINITY = 65536
    PARSEC_DONT_TRACK = 131072
    PARSEC_PUSHOUT = 262144
    PARSEC_PULLIN = 524288
    PARSEC_PROFILE_INFO = 16777216
    PARSEC_GET_OTHER_FLAG_INFO = 17760256
    PARSEC_GET_REGION_INFO = 65535
end

@cenum parsec_dtd_size_t::Int32 begin
    PASSED_BY_REF = -2
    PARSEC_DTD_ARG_END = -1
    PARSEC_DTD_EMPTY_FLAG = 0
end

struct parsec_dtd_param_t
    op::parsec_dtd_op_t
    size::Clong
    profile_info::Ptr{Cchar}
end

# typedef int ( * parsec_advance_task_function_t ) ( parsec_device_gpu_module_t * gpu_device , parsec_gpu_task_t * gpu_task , parsec_gpu_exec_stream_t * gpu_stream )
const parsec_advance_task_function_t = Ptr{Cvoid}

struct parsec_dtd_task_class_s
    super::parsec_task_class_t
    ht_item::parsec_hash_table_item_t
    mempool_owner::Ptr{parsec_thread_mempool_t}
    local_task_mempool::parsec_mempool_t
    remote_task_mempool::parsec_mempool_t
    params_offset::Csize_t
    value_block_size::Csize_t
    rank_sent_to_storage_offset::Csize_t
    rank_info_words::Cint
    dep_datatype_index::Int8
    dep_out_index::Int8
    dep_in_index::Int8
    count_of_params::Int8
    ref_count::Cint
    params::Ptr{parsec_dtd_param_t}
    cpu_func_ptr::Ptr{parsec_hook_t}
    gpu_func_ptr::parsec_advance_task_function_t
    atomic_write_fence::Int8
end

const parsec_dtd_task_class_t = parsec_dtd_task_class_s

function parsec_dtd_attach_arena_datatype(ctx, adt, id)
    ccall((:parsec_dtd_attach_arena_datatype, libparsec), Cint, (Ptr{parsec_context_t}, Ptr{parsec_arena_datatype_t}, Ptr{Cint}), ctx, adt, id)
end

function parsec_dtd_detach_arena_datatype(ctx, id)
    ccall((:parsec_dtd_detach_arena_datatype, libparsec), Ptr{parsec_arena_datatype_t}, (Ptr{parsec_context_t}, Cint), ctx, id)
end

function parsec_dtd_get_arena_datatype(ctx, id)
    ccall((:parsec_dtd_get_arena_datatype, libparsec), Ptr{parsec_arena_datatype_t}, (Ptr{parsec_context_t}, Cint), ctx, id)
end

function parsec_dtd_free_arena_datatype(ctx, id)
    ccall((:parsec_dtd_free_arena_datatype, libparsec), Cint, (Ptr{parsec_context_t}, Cint), ctx, id)
end

struct hook_info
    hook::Ptr{parsec_hook_t}
end

struct parsec_dtd_taskpool_s
    super::parsec_taskpool_t
    mempool_owner::Ptr{parsec_thread_mempool_t}
    enqueue_flag::Cint
    task_id::Int32
    task_window_size::Cint
    task_threshold_size::Int32
    total_tasks_to_be_exec::Cint
    local_task_inserted::UInt32
    task_class_lock::parsec_atomic_lock_t
    task_window_lock::parsec_atomic_lock_t
    new_tile_keys::Int64
    new_tile_dc::parsec_data_collection_t
    hash_table_bucket_mempool::Ptr{parsec_mempool_t}
    task_hash_table::Ptr{parsec_hash_table_t}
    function_h_table::Ptr{parsec_hash_table_t}
    actual_hook::NTuple{25, hook_info}
end

const parsec_dtd_taskpool_t = parsec_dtd_taskpool_s

# typedef parsec_hook_return_t ( parsec_dtd_funcptr_t ) ( parsec_execution_stream_t * , parsec_task_t * )
const parsec_dtd_funcptr_t = Cvoid

function parsec_dtd_tile_new(dtd_tp, rank)
    ccall((:parsec_dtd_tile_new, libparsec), Ptr{parsec_dtd_tile_t}, (Ptr{parsec_taskpool_t}, Cint), dtd_tp, rank)
end

function parsec_dtd_get_dev_ptr(this_task, i)
    ccall((:parsec_dtd_get_dev_ptr, libparsec), Ptr{Cvoid}, (Ptr{parsec_task_t}, Cint), this_task, i)
end

function parsec_insert_dtd_task(this_task)
    ccall((:parsec_insert_dtd_task, libparsec), Cvoid, (Ptr{parsec_task_t},), this_task)
end

function parsec_dtd_data_collection_init(dc)
    ccall((:parsec_dtd_data_collection_init, libparsec), Cvoid, (Ptr{parsec_data_collection_t},), dc)
end

function parsec_dtd_data_collection_fini(dc)
    ccall((:parsec_dtd_data_collection_fini, libparsec), Cvoid, (Ptr{parsec_data_collection_t},), dc)
end

function parsec_dtd_taskpool_new()
    ccall((:parsec_dtd_taskpool_new, libparsec), Ptr{parsec_taskpool_t}, ())
end

function parsec_dtd_data_flush(tp, tile)
    ccall((:parsec_dtd_data_flush, libparsec), Cint, (Ptr{parsec_taskpool_t}, Ptr{parsec_dtd_tile_t}), tp, tile)
end

function parsec_dtd_data_flush_all(tp, dc)
    ccall((:parsec_dtd_data_flush_all, libparsec), Cint, (Ptr{parsec_taskpool_t}, Ptr{parsec_data_collection_t}), tp, dc)
end

function parsec_dtd_get_taskpool(this_task)
    ccall((:parsec_dtd_get_taskpool, libparsec), Ptr{parsec_taskpool_t}, (Ptr{parsec_task_t},), this_task)
end

function parsec_dtd_dequeue_taskpool(tp)
    ccall((:parsec_dtd_dequeue_taskpool, libparsec), Cint, (Ptr{parsec_taskpool_t},), tp)
end

function parsec_dtd_create_task_classv(name, nb_params, params)
    ccall((:parsec_dtd_create_task_classv, libparsec), Ptr{parsec_dtd_task_class_t}, (Ptr{Cchar}, Cint, Ptr{parsec_dtd_param_t}), name, nb_params, params)
end

function parsec_dtd_task_class_release(tp, tc)
    ccall((:parsec_dtd_task_class_release, libparsec), Cvoid, (Ptr{parsec_taskpool_t}, Ptr{parsec_task_class_t}), tp, tc)
end

function parsec_dtd_task_class_add_chore(tp, tc, device_type, _function)
    ccall((:parsec_dtd_task_class_add_chore, libparsec), Cint, (Ptr{parsec_taskpool_t}, Ptr{parsec_task_class_t}, Cint, Ptr{Cvoid}), tp, tc, device_type, _function)
end

function parsec_dtd_register_task_class(tp, key, value)
    ccall((:parsec_dtd_register_task_class, libparsec), Cvoid, (Ptr{parsec_taskpool_t}, UInt64, Ptr{parsec_task_class_t}), tp, key, value)
end

function parsec_lifo_is_empty(lifo)
    ccall((:parsec_lifo_is_empty, libparsec), Cint, (Ptr{parsec_lifo_t},), lifo)
end

function parsec_nolock_lifo_is_empty(lifo)
    ccall((:parsec_nolock_lifo_is_empty, libparsec), Cint, (Ptr{parsec_lifo_t},), lifo)
end

function parsec_lifo_push(lifo, item)
    ccall((:parsec_lifo_push, libparsec), Cvoid, (Ptr{parsec_lifo_t}, Ptr{parsec_list_item_t}), lifo, item)
end

function parsec_lifo_nolock_push(lifo, item)
    ccall((:parsec_lifo_nolock_push, libparsec), Cvoid, (Ptr{parsec_lifo_t}, Ptr{parsec_list_item_t}), lifo, item)
end

function parsec_lifo_chain(lifo, items)
    ccall((:parsec_lifo_chain, libparsec), Cvoid, (Ptr{parsec_lifo_t}, Ptr{parsec_list_item_t}), lifo, items)
end

function parsec_lifo_nolock_chain(lifo, items)
    ccall((:parsec_lifo_nolock_chain, libparsec), Cvoid, (Ptr{parsec_lifo_t}, Ptr{parsec_list_item_t}), lifo, items)
end

function parsec_lifo_pop(lifo)
    ccall((:parsec_lifo_pop, libparsec), Ptr{parsec_list_item_t}, (Ptr{parsec_lifo_t},), lifo)
end

function parsec_lifo_try_pop(lifo)
    ccall((:parsec_lifo_try_pop, libparsec), Ptr{parsec_list_item_t}, (Ptr{parsec_lifo_t},), lifo)
end

function parsec_lifo_nolock_pop(lifo)
    ccall((:parsec_lifo_nolock_pop, libparsec), Ptr{parsec_list_item_t}, (Ptr{parsec_lifo_t},), lifo)
end

function parsec_lifo_detach_chain(lifo)
    ccall((:parsec_lifo_detach_chain, libparsec), Ptr{parsec_list_item_t}, (Ptr{parsec_lifo_t},), lifo)
end

function parsec_lifo_nolock_detach_chain(lifo)
    ccall((:parsec_lifo_nolock_detach_chain, libparsec), Ptr{parsec_list_item_t}, (Ptr{parsec_lifo_t},), lifo)
end

function parsec_lifo_item_alloc(lifo, truesize)
    ccall((:parsec_lifo_item_alloc, libparsec), Ptr{parsec_list_item_t}, (Ptr{parsec_lifo_t}, Csize_t), lifo, truesize)
end

function parsec_lifo_item_storage_free(storage)
    ccall((:parsec_lifo_item_storage_free, libparsec), Cvoid, (Ptr{Cvoid},), storage)
end

function parsec_lifo_item_free(item)
    ccall((:parsec_lifo_item_free, libparsec), Cvoid, (Ptr{parsec_list_item_t},), item)
end

function parsec_arena_construct(arena, elem_size, alignment)
    ccall((:parsec_arena_construct, libparsec), Cint, (Ptr{parsec_arena_t}, Csize_t, Csize_t), arena, elem_size, alignment)
end

function parsec_arena_construct_ex(arena, elem_size, alignment, max_used, max_released)
    ccall((:parsec_arena_construct_ex, libparsec), Cint, (Ptr{parsec_arena_t}, Csize_t, Csize_t, Csize_t, Csize_t), arena, elem_size, alignment, max_used, max_released)
end

function parsec_arena_get_new_copy(arena, count, device, dtt)
    ccall((:parsec_arena_get_new_copy, libparsec), Ptr{parsec_data_copy_t}, (Ptr{parsec_arena_t}, Csize_t, Cint, parsec_datatype_t), arena, count, device, dtt)
end

function parsec_arena_allocate_device_private(copy, arena, count, device, dtt)
    ccall((:parsec_arena_allocate_device_private, libparsec), Cint, (Ptr{parsec_data_copy_t}, Ptr{parsec_arena_t}, Csize_t, Cint, parsec_datatype_t), copy, arena, count, device, dtt)
end

function parsec_arena_release(ptr)
    ccall((:parsec_arena_release, libparsec), Cvoid, (Ptr{parsec_data_copy_t},), ptr)
end

# typedef void ( * parsec_future_cb_nested ) ( parsec_base_future_t * * , ... )
const parsec_future_cb_nested = Ptr{Cvoid}

struct parsec_countable_future_t
    super::parsec_base_future_t
    count::Int32
end

function parsec_data_copy_is_placeholder(copy)
    ccall((:parsec_data_copy_is_placeholder, libparsec), Cint, (Ptr{parsec_data_copy_t},), copy)
end

function parsec_data_release_self_contained_data(data)
    ccall((:parsec_data_release_self_contained_data, libparsec), Cint, (Ptr{parsec_data_t},), data)
end

function parsec_data_release_self_contained_data_ext(data, extra_refs)
    ccall((:parsec_data_release_self_contained_data_ext, libparsec), Cint, (Ptr{parsec_data_t}, Int32), data, extra_refs)
end

function parsec_data_protect_cpu_mirror(data)
    ccall((:parsec_data_protect_cpu_mirror, libparsec), Cvoid, (Ptr{parsec_data_t},), data)
end

# typedef parsec_datatype_t ( * parsec_expr_op_datatype_inline_func_t ) ( const struct parsec_taskpool_s * tp , const parsec_assignment_t * assignments )
const parsec_expr_op_datatype_inline_func_t = Ptr{Cvoid}

# typedef int32_t ( * parsec_expr_op_int32_inline_func_t ) ( const struct parsec_taskpool_s * tp , const parsec_assignment_t * assignments )
const parsec_expr_op_int32_inline_func_t = Ptr{Cvoid}

# typedef int64_t ( * parsec_expr_op_int64_inline_func_t ) ( const struct parsec_taskpool_s * tp , const parsec_assignment_t * assignments )
const parsec_expr_op_int64_inline_func_t = Ptr{Cvoid}

# typedef float ( * parsec_expr_op_float_inline_func_t ) ( const struct parsec_taskpool_s * tp , const parsec_assignment_t * assignments )
const parsec_expr_op_float_inline_func_t = Ptr{Cvoid}

# typedef double ( * parsec_expr_op_double_inline_func_t ) ( const struct parsec_taskpool_s * tp , const parsec_assignment_t * assignments )
const parsec_expr_op_double_inline_func_t = Ptr{Cvoid}

@cenum parsec_return_type_t::UInt32 begin
    PARSEC_RETURN_TYPE_INT32 = 0
    PARSEC_RETURN_TYPE_INT64 = 1
    PARSEC_RETURN_TYPE_FLOAT = 2
    PARSEC_RETURN_TYPE_DOUBLE = 3
end

struct parsec_cst_or_fct_32_u
    data::NTuple{8, UInt8}
end

function Base.getproperty(x::Ptr{parsec_cst_or_fct_32_u}, f::Symbol)
    f === :cst && return Ptr{Int32}(x + 0)
    f === :fct && return Ptr{parsec_expr_op_int32_inline_func_t}(x + 0)
    return getfield(x, f)
end

function Base.getproperty(x::parsec_cst_or_fct_32_u, f::Symbol)
    r = Ref{parsec_cst_or_fct_32_u}(x)
    ptr = Base.unsafe_convert(Ptr{parsec_cst_or_fct_32_u}, r)
    fptr = getproperty(ptr, f)
    GC.@preserve r unsafe_load(fptr)
end

function Base.setproperty!(x::Ptr{parsec_cst_or_fct_32_u}, f::Symbol, v)
    unsafe_store!(getproperty(x, f), v)
end

function Base.propertynames(x::parsec_cst_or_fct_32_u, private::Bool = false)
    (:cst, :fct, if private
            fieldnames(typeof(x))
        else
            ()
        end...)
end

const parsec_cst_or_fct_32_t = parsec_cst_or_fct_32_u

struct parsec_cst_or_fct_64_u
    data::NTuple{8, UInt8}
end

function Base.getproperty(x::Ptr{parsec_cst_or_fct_64_u}, f::Symbol)
    f === :cst && return Ptr{Int64}(x + 0)
    f === :fct && return Ptr{parsec_expr_op_int64_inline_func_t}(x + 0)
    return getfield(x, f)
end

function Base.getproperty(x::parsec_cst_or_fct_64_u, f::Symbol)
    r = Ref{parsec_cst_or_fct_64_u}(x)
    ptr = Base.unsafe_convert(Ptr{parsec_cst_or_fct_64_u}, r)
    fptr = getproperty(ptr, f)
    GC.@preserve r unsafe_load(fptr)
end

function Base.setproperty!(x::Ptr{parsec_cst_or_fct_64_u}, f::Symbol, v)
    unsafe_store!(getproperty(x, f), v)
end

function Base.propertynames(x::parsec_cst_or_fct_64_u, private::Bool = false)
    (:cst, :fct, if private
            fieldnames(typeof(x))
        else
            ()
        end...)
end

const parsec_cst_or_fct_64_t = parsec_cst_or_fct_64_u

struct parsec_cst_or_fct_datatype_u
    data::NTuple{8, UInt8}
end

function Base.getproperty(x::Ptr{parsec_cst_or_fct_datatype_u}, f::Symbol)
    f === :cst && return Ptr{parsec_datatype_t}(x + 0)
    f === :fct && return Ptr{parsec_expr_op_datatype_inline_func_t}(x + 0)
    return getfield(x, f)
end

function Base.getproperty(x::parsec_cst_or_fct_datatype_u, f::Symbol)
    r = Ref{parsec_cst_or_fct_datatype_u}(x)
    ptr = Base.unsafe_convert(Ptr{parsec_cst_or_fct_datatype_u}, r)
    fptr = getproperty(ptr, f)
    GC.@preserve r unsafe_load(fptr)
end

function Base.setproperty!(x::Ptr{parsec_cst_or_fct_datatype_u}, f::Symbol, v)
    unsafe_store!(getproperty(x, f), v)
end

function Base.propertynames(x::parsec_cst_or_fct_datatype_u, private::Bool = false)
    (:cst, :fct, if private
            fieldnames(typeof(x))
        else
            ()
        end...)
end

const parsec_cst_or_fct_datatype_t = parsec_cst_or_fct_datatype_u

struct parsec_comm_desc_s
    data::NTuple{32, UInt8}
end

function Base.getproperty(x::Ptr{parsec_comm_desc_s}, f::Symbol)
    f === :type && return Ptr{parsec_cst_or_fct_32_t}(x + 0)
    f === :layout && return Ptr{parsec_cst_or_fct_datatype_t}(x + 8)
    f === :count && return Ptr{parsec_cst_or_fct_64_t}(x + 16)
    f === :displ && return Ptr{parsec_cst_or_fct_64_t}(x + 24)
    return getfield(x, f)
end

function Base.getproperty(x::parsec_comm_desc_s, f::Symbol)
    r = Ref{parsec_comm_desc_s}(x)
    ptr = Base.unsafe_convert(Ptr{parsec_comm_desc_s}, r)
    fptr = getproperty(ptr, f)
    GC.@preserve r unsafe_load(fptr)
end

function Base.setproperty!(x::Ptr{parsec_comm_desc_s}, f::Symbol, v)
    unsafe_store!(getproperty(x, f), v)
end

function Base.propertynames(x::parsec_comm_desc_s, private::Bool = false)
    (:type, :layout, :count, :displ, if private
            fieldnames(typeof(x))
        else
            ()
        end...)
end

function parsec_symbol_is_global(symbol)
    ccall((:parsec_symbol_is_global, libparsec), Cint, (Ptr{parsec_symbol_t},), symbol)
end

function parsec_profiling_init(rank)
    ccall((:parsec_profiling_init, libparsec), Cint, (Cint,), rank)
end

function parsec_profiling_set_process_id(rank)
    ccall((:parsec_profiling_set_process_id, libparsec), Cvoid, (Cint,), rank)
end

function parsec_profiling_start()
    ccall((:parsec_profiling_start, libparsec), Cvoid, ())
end

function parsec_profiling_fini()
    ccall((:parsec_profiling_fini, libparsec), Cint, ())
end

function parsec_profiling_reset()
    ccall((:parsec_profiling_reset, libparsec), Cint, ())
end

function parsec_profiling_add_information(key, value)
    ccall((:parsec_profiling_add_information, libparsec), Cvoid, (Ptr{Cchar}, Ptr{Cchar}), key, value)
end

function parsec_profiling_stream_add_information(stream, key, value)
    ccall((:parsec_profiling_stream_add_information, libparsec), Cvoid, (Ptr{parsec_profiling_stream_t}, Ptr{Cchar}, Ptr{Cchar}), stream, key, value)
end

function parsec_profiling_set_default_thread(stream)
    ccall((:parsec_profiling_set_default_thread, libparsec), Ptr{parsec_profiling_stream_t}, (Ptr{parsec_profiling_stream_t},), stream)
end

function parsec_profiling_add_dictionary_keyword(name, attributes, info_length, convertor_code, key_start, key_end)
    ccall((:parsec_profiling_add_dictionary_keyword, libparsec), Cint, (Ptr{Cchar}, Ptr{Cchar}, Csize_t, Ptr{Cchar}, Ptr{Cint}, Ptr{Cint}), name, attributes, info_length, convertor_code, key_start, key_end)
end

function parsec_profiling_dictionary_flush()
    ccall((:parsec_profiling_dictionary_flush, libparsec), Cint, ())
end

function parsec_profiling_ts_trace_flags_info_fn(key, event_id, taskpool_id, info_fn, info_data, flags)
    ccall((:parsec_profiling_ts_trace_flags_info_fn, libparsec), Cint, (Cint, UInt64, UInt32, Ptr{parsec_profiling_info_fn_t}, Ptr{Cvoid}, UInt16), key, event_id, taskpool_id, info_fn, info_data, flags)
end

function parsec_profiling_dbp_start(basefile, hr_id)
    ccall((:parsec_profiling_dbp_start, libparsec), Cint, (Ptr{Cchar}, Ptr{Cchar}), basefile, hr_id)
end

function parsec_profiling_dbp_dump()
    ccall((:parsec_profiling_dbp_dump, libparsec), Cint, ())
end

function parsec_profiling_strerror()
    ccall((:parsec_profiling_strerror, libparsec), Ptr{Cchar}, ())
end

function parsec_profiling_get_time()
    ccall((:parsec_profiling_get_time, libparsec), UInt64, ())
end

struct parsec_profile_data_collection_info_t
    desc::Ptr{parsec_data_collection_s}
    data_id::UInt32
end

struct parsec_task_prof_info_t
    desc::Ptr{parsec_data_collection_s}
    priority::Int32
    data_id::UInt32
    task_class_id::Int32
    task_return_code::Int32
end

function parsec_profiling_enable()
    ccall((:parsec_profiling_enable, libparsec), Cvoid, ())
end

function parsec_profiling_disable()
    ccall((:parsec_profiling_disable, libparsec), Cvoid, ())
end

function profiling_save_dinfo(key, value)
    ccall((:profiling_save_dinfo, libparsec), Cvoid, (Ptr{Cchar}, Cdouble), key, value)
end

function profiling_save_iinfo(key, value)
    ccall((:profiling_save_iinfo, libparsec), Cvoid, (Ptr{Cchar}, Cint), key, value)
end

function profiling_save_uint64info(key, value)
    ccall((:profiling_save_uint64info, libparsec), Cvoid, (Ptr{Cchar}, Culonglong), key, value)
end

function profiling_save_sinfo(key, svalue)
    ccall((:profiling_save_sinfo, libparsec), Cvoid, (Ptr{Cchar}, Ptr{Cchar}), key, svalue)
end

function profiling_stream_save_dinfo(stream, key, value)
    ccall((:profiling_stream_save_dinfo, libparsec), Cvoid, (Ptr{parsec_profiling_stream_t}, Ptr{Cchar}, Cdouble), stream, key, value)
end

function profiling_stream_save_iinfo(stream, key, value)
    ccall((:profiling_stream_save_iinfo, libparsec), Cvoid, (Ptr{parsec_profiling_stream_t}, Ptr{Cchar}, Cint), stream, key, value)
end

function profiling_stream_save_uint64info(stream, key, value)
    ccall((:profiling_stream_save_uint64info, libparsec), Cvoid, (Ptr{parsec_profiling_stream_t}, Ptr{Cchar}, Culonglong), stream, key, value)
end

function profiling_stream_save_sinfo(stream, key, svalue)
    ccall((:profiling_stream_save_sinfo, libparsec), Cvoid, (Ptr{parsec_profiling_stream_t}, Ptr{Cchar}, Ptr{Cchar}), stream, key, svalue)
end

function parsec_thread_mempool_allocate_when_empty(thread_mempool)
    ccall((:parsec_thread_mempool_allocate_when_empty, libparsec), Ptr{Cvoid}, (Ptr{parsec_thread_mempool_t},), thread_mempool)
end

function parsec_thread_mempool_pop(thread_mempool)
    ccall((:parsec_thread_mempool_pop, libparsec), Ptr{Cvoid}, (Ptr{parsec_thread_mempool_t},), thread_mempool)
end

function parsec_thread_mempool_allocate_internal(thread_mempool, file, line)
    ccall((:parsec_thread_mempool_allocate_internal, libparsec), Ptr{Cvoid}, (Ptr{parsec_thread_mempool_t}, Ptr{Cchar}, Cint), thread_mempool, file, line)
end

function parsec_thread_mempool_allocate(thread_mempool)
    ccall((:parsec_thread_mempool_allocate, libparsec), Ptr{Cvoid}, (Ptr{parsec_thread_mempool_t},), thread_mempool)
end

function parsec_thread_mempool_push(thread_mempool, elt)
    ccall((:parsec_thread_mempool_push, libparsec), Cvoid, (Ptr{parsec_thread_mempool_t}, Ptr{Cvoid}), thread_mempool, elt)
end

function parsec_thread_mempool_free(thread_mempool, elt)
    ccall((:parsec_thread_mempool_free, libparsec), Cvoid, (Ptr{parsec_thread_mempool_t}, Ptr{Cvoid}), thread_mempool, elt)
end

function parsec_mempool_free(mempool, elt)
    ccall((:parsec_mempool_free, libparsec), Cvoid, (Ptr{parsec_mempool_t}, Ptr{Cvoid}), mempool, elt)
end

function parsec_mempool_destruct(mempool)
    ccall((:parsec_mempool_destruct, libparsec), UInt64, (Ptr{parsec_mempool_t},), mempool)
end

mutable struct data_repo_head_s end

const data_repo_head_t = data_repo_head_s

function data_repo_create_nothreadsafe(hashsize_hint, key_functions, key_hash_data, nbdata)
    ccall((:data_repo_create_nothreadsafe, libparsec), Ptr{data_repo_t}, (Cuint, parsec_key_fn_t, Ptr{Cvoid}, Cuint), hashsize_hint, key_functions, key_hash_data, nbdata)
end

function data_repo_lookup_entry(repo, key)
    ccall((:data_repo_lookup_entry, libparsec), Ptr{data_repo_entry_t}, (Ptr{data_repo_t}, parsec_key_t), repo, key)
end

function data_repo_destroy_nothreadsafe(repo)
    ccall((:data_repo_destroy_nothreadsafe, libparsec), Cvoid, (Ptr{data_repo_t},), repo)
end

# typedef void * ( * parsec_info_constructor_t ) ( void * obj , void * cb_data )
const parsec_info_constructor_t = Ptr{Cvoid}

# typedef void ( * parsec_info_destructor_t ) ( void * elt , void * cb_data )
const parsec_info_destructor_t = Ptr{Cvoid}

struct parsec_info_entry_s
    list_item::parsec_list_item_t
    info::Ptr{parsec_info_t}
    name::Ptr{Cchar}
    constructor::parsec_info_constructor_t
    cons_data::Ptr{Cvoid}
    destructor::parsec_info_destructor_t
    des_data::Ptr{Cvoid}
    cb_data::Ptr{Cvoid}
    iid::parsec_info_id_t
end

const parsec_info_entry_t = parsec_info_entry_s

function parsec_info_register(nfo, name, destructor, des_data, constructor, cons_data, cb_data)
    ccall((:parsec_info_register, libparsec), parsec_info_id_t, (Ptr{parsec_info_t}, Ptr{Cchar}, parsec_info_destructor_t, Ptr{Cvoid}, parsec_info_constructor_t, Ptr{Cvoid}, Ptr{Cvoid}), nfo, name, destructor, des_data, constructor, cons_data, cb_data)
end

function parsec_info_unregister(nfo, info_id, pcb_data)
    ccall((:parsec_info_unregister, libparsec), parsec_info_id_t, (Ptr{parsec_info_t}, parsec_info_id_t, Ptr{Ptr{Cvoid}}), nfo, info_id, pcb_data)
end

function parsec_info_lookup(nfo, name, pcb_data)
    ccall((:parsec_info_lookup, libparsec), parsec_info_id_t, (Ptr{parsec_info_t}, Ptr{Cchar}, Ptr{Ptr{Cvoid}}), nfo, name, pcb_data)
end

function parsec_info_object_array_init(oa, nfo, cons_obj)
    ccall((:parsec_info_object_array_init, libparsec), Cvoid, (Ptr{parsec_info_object_array_t}, Ptr{parsec_info_t}, Ptr{Cvoid}), oa, nfo, cons_obj)
end

function parsec_info_set(oa, iid, info)
    ccall((:parsec_info_set, libparsec), Ptr{Cvoid}, (Ptr{parsec_info_object_array_t}, parsec_info_id_t, Ptr{Cvoid}), oa, iid, info)
end

function parsec_info_test_and_set(oa, iid, info, old)
    ccall((:parsec_info_test_and_set, libparsec), Ptr{Cvoid}, (Ptr{parsec_info_object_array_t}, parsec_info_id_t, Ptr{Cvoid}, Ptr{Cvoid}), oa, iid, info, old)
end

function parsec_info_get(oa, info_id)
    ccall((:parsec_info_get, libparsec), Ptr{Cvoid}, (Ptr{parsec_info_object_array_t}, parsec_info_id_t), oa, info_id)
end

struct mca_base_module_2_0_0_t
    dummy_value::Cint
end

const mca_base_module_t = mca_base_module_2_0_0_t

const mca_base_component_t = mca_base_component_2_0_0_t

const mca_base_component_data_t = mca_base_component_data_2_0_0_t

@cenum var"##Ctag#282"::Int32 begin
    MCA_SUCCESS = 0
    MCA_ERROR = -1
    MCA_ERR_OUT_OF_RESOURCE = -2
    MCA_ERR_TEMP_OUT_OF_RESOURCE = -3
    MCA_ERR_BAD_PARAM = -5
    MCA_ERR_NOT_IMPLEMENTED = -10
    MCA_ERR_NOT_SUPPORTED = -11
    MCA_ERR_NOT_AVAILABLE = -12
    MCA_MAX_ERROR = -20
end

# typedef void ( * parsec_pins_callback ) ( struct parsec_execution_stream_s * es , struct parsec_task_s * task , struct parsec_pins_next_callback_s * cb_data )
const parsec_pins_callback = Ptr{Cvoid}

struct parsec_pins_next_callback_s
    cb_func::parsec_pins_callback
    cb_data::Ptr{parsec_pins_next_callback_s}
end

const parsec_pins_next_callback_t = parsec_pins_next_callback_s

@cenum PARSEC_PINS_FLAG::UInt32 begin
    SELECT_BEGIN = 0
    SELECT_END = 1
    PREPARE_INPUT_BEGIN = 2
    PREPARE_INPUT_END = 3
    RELEASE_DEPS_BEGIN = 4
    RELEASE_DEPS_END = 5
    ACTIVATE_CB_BEGIN = 6
    ACTIVATE_CB_END = 7
    DATA_FLUSH_BEGIN = 8
    DATA_FLUSH_END = 9
    EXEC_BEGIN = 10
    EXEC_END = 11
    COMPLETE_EXEC_BEGIN = 12
    COMPLETE_EXEC_END = 13
    SCHEDULE_BEGIN = 14
    SCHEDULE_END = 15
    THREAD_INIT = 16
    THREAD_FINI = 17
    PARSEC_PINS_FLAG_COUNT = 18
end

# typedef int ( * parsec_pins_profiling_register_func_t ) ( void )
const parsec_pins_profiling_register_func_t = Ptr{Cvoid}

struct parsec_pins_base_module_profiling_s
    register_properties::parsec_pins_profiling_register_func_t
end

const parsec_pins_base_module_profiling_t = parsec_pins_base_module_profiling_s

struct parsec_pins_base_component_2_0_0
    base_version::mca_base_component_2_0_0_t
    base_data::mca_base_component_data_2_0_0_t
end

const parsec_pins_base_component_2_0_0_t = parsec_pins_base_component_2_0_0

const parsec_pins_base_component_t = parsec_pins_base_component_2_0_0

# typedef void ( * parsec_pins_base_module_init_fn_t ) ( struct parsec_context_s * master )
const parsec_pins_base_module_init_fn_t = Ptr{Cvoid}

# typedef void ( * parsec_pins_base_module_fini_fn_t ) ( struct parsec_context_s * master )
const parsec_pins_base_module_fini_fn_t = Ptr{Cvoid}

# typedef void ( * parsec_pins_base_module_taskpool_init_fn_t ) ( struct parsec_taskpool_s * tp )
const parsec_pins_base_module_taskpool_init_fn_t = Ptr{Cvoid}

# typedef void ( * parsec_pins_base_module_taskpool_fini_fn_t ) ( struct parsec_taskpool_s * tp )
const parsec_pins_base_module_taskpool_fini_fn_t = Ptr{Cvoid}

# typedef void ( * parsec_pins_base_module_thread_init_fn_t ) ( struct parsec_execution_stream_s * es )
const parsec_pins_base_module_thread_init_fn_t = Ptr{Cvoid}

# typedef void ( * parsec_pins_base_module_thread_fini_fn_t ) ( struct parsec_execution_stream_s * es )
const parsec_pins_base_module_thread_fini_fn_t = Ptr{Cvoid}

struct parsec_pins_base_module_1_0_0_t
    init::parsec_pins_base_module_init_fn_t
    fini::parsec_pins_base_module_fini_fn_t
    taskpool_init::parsec_pins_base_module_taskpool_init_fn_t
    taskpool_fini::parsec_pins_base_module_taskpool_fini_fn_t
    thread_init::parsec_pins_base_module_thread_init_fn_t
    thread_fini::parsec_pins_base_module_thread_fini_fn_t
end

const parsec_pins_base_module_t = parsec_pins_base_module_1_0_0_t

struct parsec_pins_module_t
    component::Ptr{parsec_pins_base_component_t}
    _module::parsec_pins_base_module_t
    init_profiling::parsec_pins_base_module_profiling_t
end

function parsec_pins_init(master)
    ccall((:parsec_pins_init, libparsec), Cvoid, (Ptr{parsec_context_s},), master)
end

function parsec_pins_fini(master)
    ccall((:parsec_pins_fini, libparsec), Cvoid, (Ptr{parsec_context_s},), master)
end

function parsec_pins_taskpool_init(tp)
    ccall((:parsec_pins_taskpool_init, libparsec), Cvoid, (Ptr{parsec_taskpool_s},), tp)
end

function parsec_pins_taskpool_fini(tp)
    ccall((:parsec_pins_taskpool_fini, libparsec), Cvoid, (Ptr{parsec_taskpool_s},), tp)
end

function parsec_pins_thread_init(es)
    ccall((:parsec_pins_thread_init, libparsec), Cvoid, (Ptr{parsec_execution_stream_s},), es)
end

function parsec_pins_thread_fini(es)
    ccall((:parsec_pins_thread_fini, libparsec), Cvoid, (Ptr{parsec_execution_stream_s},), es)
end

function parsec_pins_instrument(es, method_flag, task)
    ccall((:parsec_pins_instrument, libparsec), Cvoid, (Ptr{parsec_execution_stream_s}, PARSEC_PINS_FLAG, Ptr{parsec_task_s}), es, method_flag, task)
end

function parsec_pins_disable_registration(disable)
    ccall((:parsec_pins_disable_registration, libparsec), Cvoid, (Cint,), disable)
end

function parsec_pins_is_module_enabled(module_name)
    ccall((:parsec_pins_is_module_enabled, libparsec), Cint, (Ptr{Cchar},), module_name)
end

function parsec_pins_nb_modules_enabled()
    ccall((:parsec_pins_nb_modules_enabled, libparsec), Cint, ())
end

function parsec_pins_register_callback(es, method_flag, cb, cb_data)
    ccall((:parsec_pins_register_callback, libparsec), Cint, (Ptr{parsec_execution_stream_s}, PARSEC_PINS_FLAG, parsec_pins_callback, Ptr{parsec_pins_next_callback_t}), es, method_flag, cb, cb_data)
end

function parsec_pins_unregister_callback(es, method_flag, cb, cb_data)
    ccall((:parsec_pins_unregister_callback, libparsec), Cint, (Ptr{parsec_execution_stream_s}, PARSEC_PINS_FLAG, parsec_pins_callback, Ptr{Ptr{parsec_pins_next_callback_t}}), es, method_flag, cb, cb_data)
end

function parsec_pins_name_to_begin_flag(name)
    ccall((:parsec_pins_name_to_begin_flag, libparsec), PARSEC_PINS_FLAG, (Ptr{Cchar},), name)
end

const parsec_device_base_module_1_0_0_t = parsec_device_module_s

const parsec_device_base_module_t = parsec_device_module_s

const parsec_device_base_component_2_0_0_t = parsec_device_base_component_2_0_0

function parsec_device_type_from_name(name, length)
    ccall((:parsec_device_type_from_name, libparsec), UInt8, (Ptr{Cchar}, Csize_t), name, length)
end

function parsec_device_type_to_names(types, buffer, length)
    ccall((:parsec_device_type_to_names, libparsec), Cvoid, (UInt8, Ptr{Cchar}, Csize_t), types, buffer, length)
end

function parsec_device_data_copy_pin_reader(copy)
    ccall((:parsec_device_data_copy_pin_reader, libparsec), Cint, (Ptr{parsec_data_copy_t},), copy)
end

function parsec_device_data_copy_unpin_reader(copy)
    ccall((:parsec_device_data_copy_unpin_reader, libparsec), Cvoid, (Ptr{parsec_data_copy_t},), copy)
end

function parsec_device_host_copy_take_reader(copy)
    ccall((:parsec_device_host_copy_take_reader, libparsec), Cint, (Ptr{parsec_data_copy_t},), copy)
end

function parsec_device_data_copy_try_pin_reader(copy)
    ccall((:parsec_device_data_copy_try_pin_reader, libparsec), Cint, (Ptr{parsec_data_copy_t},), copy)
end

function parsec_device_data_copy_pin_value(copy)
    ccall((:parsec_device_data_copy_pin_value, libparsec), Ptr{parsec_data_copy_t}, (Ptr{parsec_data_copy_t},), copy)
end

function parsec_select_best_device(this_task)
    ccall((:parsec_select_best_device, libparsec), Cint, (Ptr{parsec_task_t},), this_task)
end

function parsec_select_device_for_write_data(tp, original, valid_types)
    ccall((:parsec_select_device_for_write_data, libparsec), Ptr{parsec_device_module_t}, (Ptr{parsec_taskpool_t}, Ptr{parsec_data_t}, Cuint), tp, original, valid_types)
end

function parsec_mca_device_type_supports_batch(device_type)
    ccall((:parsec_mca_device_type_supports_batch, libparsec), Cint, (UInt32,), device_type)
end

function parsec_mca_device_init()
    ccall((:parsec_mca_device_init, libparsec), Cint, ())
end

function parsec_mca_device_fini()
    ccall((:parsec_mca_device_fini, libparsec), Cint, ())
end

function parsec_mca_device_attach(arg1)
    ccall((:parsec_mca_device_attach, libparsec), Cint, (Ptr{parsec_context_t},), arg1)
end

function parsec_mca_device_registration_complete(arg1)
    ccall((:parsec_mca_device_registration_complete, libparsec), Cint, (Ptr{parsec_context_t},), arg1)
end

function parsec_mca_device_registration_completed(arg1)
    ccall((:parsec_mca_device_registration_completed, libparsec), Cint, (Ptr{parsec_context_t},), arg1)
end

function parsec_devices_reset_load(context)
    ccall((:parsec_devices_reset_load, libparsec), Cvoid, (Ptr{parsec_context_t},), context)
end

function parsec_mca_device_add(arg1, arg2)
    ccall((:parsec_mca_device_add, libparsec), Cint, (Ptr{parsec_context_t}, Ptr{parsec_device_module_t}), arg1, arg2)
end

function parsec_mca_device_get(devindex)
    ccall((:parsec_mca_device_get, libparsec), Ptr{parsec_device_module_t}, (UInt32,), devindex)
end

function parsec_mca_device_is_gpu(devindex)
    ccall((:parsec_mca_device_is_gpu, libparsec), Cint, (UInt32,), devindex)
end

function parsec_mca_device_remove(device)
    ccall((:parsec_mca_device_remove, libparsec), Cint, (Ptr{parsec_device_module_t},), device)
end

function parsec_mca_device_reset_statistics(parsec_context)
    ccall((:parsec_mca_device_reset_statistics, libparsec), Cvoid, (Ptr{parsec_context_t},), parsec_context)
end

function parsec_mca_device_dump_and_reset_statistics(parsec_context)
    ccall((:parsec_mca_device_dump_and_reset_statistics, libparsec), Cvoid, (Ptr{parsec_context_t},), parsec_context)
end

function parsec_devices_save_statistics(pstats)
    ccall((:parsec_devices_save_statistics, libparsec), Cvoid, (Ptr{Ptr{UInt64}},), pstats)
end

function parsec_devices_free_statistics(pstats)
    ccall((:parsec_devices_free_statistics, libparsec), Cvoid, (Ptr{Ptr{UInt64}},), pstats)
end

function parsec_devices_print_statistics(parsec_context, start_stats)
    ccall((:parsec_devices_print_statistics, libparsec), Cvoid, (Ptr{parsec_context_t}, Ptr{UInt64}), parsec_context, start_stats)
end

function parsec_mca_device_enabled()
    ccall((:parsec_mca_device_enabled, libparsec), Cint, ())
end

function parsec_mca_device_taskpool_restrict(tp, device_type)
    ccall((:parsec_mca_device_taskpool_restrict, libparsec), Cvoid, (Ptr{parsec_taskpool_t}, UInt8), tp, device_type)
end

function parsec_devices_release_memory()
    ccall((:parsec_devices_release_memory, libparsec), Cint, ())
end

function parsec_advise_data_on_device(data, device, advice)
    ccall((:parsec_advise_data_on_device, libparsec), Cint, (Ptr{parsec_data_t}, Cint, Cint), data, device, advice)
end

function parsec_device_find_function(function_name, libname, paths)
    ccall((:parsec_device_find_function, libparsec), Ptr{Cvoid}, (Ptr{Cchar}, Ptr{Cchar}, Ptr{Ptr{Cchar}}), function_name, libname, paths)
end

const parsec_arena_chunk_t = parsec_arena_chunk_s

struct parsec_dependencies_union_t
    data::NTuple{8, UInt8}
end

function Base.getproperty(x::Ptr{parsec_dependencies_union_t}, f::Symbol)
    f === :dependencies && return Ptr{NTuple{1, parsec_dependency_t}}(x + 0)
    f === :next && return Ptr{NTuple{1, Ptr{parsec_dependencies_t}}}(x + 0)
    return getfield(x, f)
end

function Base.getproperty(x::parsec_dependencies_union_t, f::Symbol)
    r = Ref{parsec_dependencies_union_t}(x)
    ptr = Base.unsafe_convert(Ptr{parsec_dependencies_union_t}, r)
    fptr = getproperty(ptr, f)
    GC.@preserve r unsafe_load(fptr)
end

function Base.setproperty!(x::Ptr{parsec_dependencies_union_t}, f::Symbol, v)
    unsafe_store!(getproperty(x, f), v)
end

function Base.propertynames(x::parsec_dependencies_union_t, private::Bool = false)
    (:dependencies, :next, if private
            fieldnames(typeof(x))
        else
            ()
        end...)
end

struct parsec_dependencies_s
    data::NTuple{24, UInt8}
end

function Base.getproperty(x::Ptr{parsec_dependencies_s}, f::Symbol)
    f === :flags && return Ptr{Cint}(x + 0)
    f === :min && return Ptr{Cint}(x + 4)
    f === :max && return Ptr{Cint}(x + 8)
    f === :u && return Ptr{parsec_dependencies_union_t}(x + 16)
    return getfield(x, f)
end

function Base.getproperty(x::parsec_dependencies_s, f::Symbol)
    r = Ref{parsec_dependencies_s}(x)
    ptr = Base.unsafe_convert(Ptr{parsec_dependencies_s}, r)
    fptr = getproperty(ptr, f)
    GC.@preserve r unsafe_load(fptr)
end

function Base.setproperty!(x::Ptr{parsec_dependencies_s}, f::Symbol, v)
    unsafe_store!(getproperty(x, f), v)
end

function Base.propertynames(x::parsec_dependencies_s, private::Bool = false)
    (:flags, :min, :max, :u, if private
            fieldnames(typeof(x))
        else
            ()
        end...)
end

const parsec_dependencies_t = parsec_dependencies_s

const parsec_vp_t = parsec_vp_s

struct parsec_termdet_base_component_2_0_0
    base_version::mca_base_component_2_0_0_t
    base_data::mca_base_component_data_2_0_0_t
end

const parsec_termdet_base_component_2_0_0_t = parsec_termdet_base_component_2_0_0

const parsec_termdet_base_component_t = parsec_termdet_base_component_2_0_0

@cenum parsec_termdet_taskpool_state_t::UInt32 begin
    PARSEC_TERM_TP_NOT_MONITORED = 0
    PARSEC_TERM_TP_NOT_READY = 1
    PARSEC_TERM_TP_BUSY = 2
    PARSEC_TERM_TP_IDLE = 3
    PARSEC_TERM_TP_TERMINATED = 4
end

function parsec_termdet_open_dyn_module(tp)
    ccall((:parsec_termdet_open_dyn_module, libparsec), Cint, (Ptr{parsec_taskpool_t},), tp)
end

function parsec_termdet_open_module(tp, name)
    ccall((:parsec_termdet_open_module, libparsec), Cint, (Ptr{parsec_taskpool_t}, Ptr{Cchar}), tp, name)
end

function parsec_termdet_init()
    ccall((:parsec_termdet_init, libparsec), Cint, ())
end

function parsec_termdet_fini()
    ccall((:parsec_termdet_fini, libparsec), Cint, ())
end

struct parsec_termdet_module_s
    component::Ptr{parsec_termdet_base_component_t}
    _module::parsec_termdet_base_module_t
end

const parsec_termdet_module_t = parsec_termdet_module_s

# typedef void ( * parsec_destruct_fn_t ) ( parsec_taskpool_t * tp )
const parsec_destruct_fn_t = Ptr{Cvoid}

@cenum parsec_bcast_topology_e::UInt32 begin
    PARSEC_BCAST_TOPOLOGY_DEFAULT = 0
    PARSEC_BCAST_TOPOLOGY_STAR = 1
    PARSEC_BCAST_TOPOLOGY_CHAIN = 2
    PARSEC_BCAST_TOPOLOGY_BINOMIAL = 3
end

const parsec_bcast_topology_t = parsec_bcast_topology_e

function parsec_destruct_dependencies(d)
    ccall((:parsec_destruct_dependencies, libparsec), Csize_t, (Ptr{parsec_dependencies_t},), d)
end

struct parsec_hashable_dependency_s
    ht_item::parsec_hash_table_item_t
    mempool_owner::Ptr{parsec_thread_mempool_t}
    dependency::parsec_dependency_t
end

const parsec_hashable_dependency_t = parsec_hashable_dependency_s

@cenum parsec_ontask_iterate_t::UInt32 begin
    PARSEC_ITERATE_STOP = 0
    PARSEC_ITERATE_CONTINUE = 1
end

# typedef parsec_ontask_iterate_t ( parsec_ontask_function_t ) ( struct parsec_execution_stream_s * es , const parsec_task_t * newcontext , const parsec_task_t * oldcontext , const parsec_dep_t * dep , parsec_dep_data_description_t * data , int rank_src , int rank_dst , int vpid_dst , data_repo_t * successor_repo , parsec_key_t successor_repo_key , void * param )
const parsec_ontask_function_t = Cvoid

struct parsec_data_ref_s
    dc::Ptr{parsec_data_collection_s}
    key::parsec_data_key_t
end

const parsec_data_ref_t = parsec_data_ref_s

function parsec_default_find_deps(tp, es, task)
    ccall((:parsec_default_find_deps, libparsec), Ptr{parsec_dependency_t}, (Ptr{parsec_taskpool_t}, Ptr{parsec_execution_stream_t}, Ptr{parsec_task_t}), tp, es, task)
end

function parsec_hash_find_deps(tp, es, task)
    ccall((:parsec_hash_find_deps, libparsec), Ptr{parsec_dependency_t}, (Ptr{parsec_taskpool_t}, Ptr{parsec_execution_stream_t}, Ptr{parsec_task_t}), tp, es, task)
end

function parsec_update_deps_with_mask(tp, task, deps, origin, origin_flow, dest_flow)
    ccall((:parsec_update_deps_with_mask, libparsec), Cint, (Ptr{parsec_taskpool_t}, Ptr{parsec_task_t}, Ptr{parsec_dependency_t}, Ptr{parsec_task_t}, Ptr{parsec_flow_t}, Ptr{parsec_flow_t}), tp, task, deps, origin, origin_flow, dest_flow)
end

function parsec_update_deps_with_mask_count_task(tp, task, deps, origin, origin_flow, dest_flow)
    ccall((:parsec_update_deps_with_mask_count_task, libparsec), Cint, (Ptr{parsec_taskpool_t}, Ptr{parsec_task_t}, Ptr{parsec_dependency_t}, Ptr{parsec_task_t}, Ptr{parsec_flow_t}, Ptr{parsec_flow_t}), tp, task, deps, origin, origin_flow, dest_flow)
end

function parsec_update_deps_with_counter(tp, task, deps, origin, origin_flow, dest_flow)
    ccall((:parsec_update_deps_with_counter, libparsec), Cint, (Ptr{parsec_taskpool_t}, Ptr{parsec_task_t}, Ptr{parsec_dependency_t}, Ptr{parsec_task_t}, Ptr{parsec_flow_t}, Ptr{parsec_flow_t}), tp, task, deps, origin, origin_flow, dest_flow)
end

function parsec_update_deps_with_counter_count_task(tp, task, deps, origin, origin_flow, dest_flow)
    ccall((:parsec_update_deps_with_counter_count_task, libparsec), Cint, (Ptr{parsec_taskpool_t}, Ptr{parsec_task_t}, Ptr{parsec_dependency_t}, Ptr{parsec_task_t}, Ptr{parsec_flow_t}, Ptr{parsec_flow_t}), tp, task, deps, origin, origin_flow, dest_flow)
end

function parsec_task_class_device_types(tc)
    ccall((:parsec_task_class_device_types, libparsec), UInt8, (Ptr{parsec_task_class_t},), tc)
end

function parsec_task_class_drop_chores(tc, drop_types)
    ccall((:parsec_task_class_drop_chores, libparsec), Cint, (Ptr{parsec_task_class_t}, UInt8), tc, drop_types)
end

function parsec_taskpool_drop_chores(tp, tc_name, drop_types)
    ccall((:parsec_taskpool_drop_chores, libparsec), Cint, (Ptr{parsec_taskpool_t}, Ptr{Cchar}, UInt8), tp, tc_name, drop_types)
end

struct parsec_minimal_execution_context_s
    super::parsec_list_item_t
    mempool_owner::Ptr{parsec_thread_mempool_t}
    taskpool::Ptr{parsec_taskpool_t}
    task_class::Ptr{parsec_task_class_t}
    priority::Int32
    status::UInt8
    chore_mask::UInt8
    selected_chore::Int16
    pinned_input_mask::UInt32
    selected_device::Ptr{parsec_device_module_t}
    load::UInt64
    repo_entry::Ptr{data_repo_entry_s}
    locals::NTuple{20, parsec_assignment_t}
end

struct parsec_release_dep_fct_arg_t
    action_mask::UInt32
    output_usage::UInt32
    output_entry::Ptr{data_repo_entry_t}
    output_repo::Ptr{data_repo_t}
    ready_lists::Ptr{Ptr{parsec_task_t}}
    remote_deps::Ptr{parsec_remote_deps_s}
end

function parsec_release_dep_fct(es, newcontext, oldcontext, dep, data, rank_src, rank_dst, vpid_dst, successor_repo, successor_repo_key, param)
    ccall((:parsec_release_dep_fct, libparsec), parsec_ontask_iterate_t, (Ptr{parsec_execution_stream_s}, Ptr{parsec_task_t}, Ptr{parsec_task_t}, Ptr{parsec_dep_t}, Ptr{parsec_dep_data_description_t}, Cint, Cint, Cint, Ptr{data_repo_t}, parsec_key_t, Ptr{Cvoid}), es, newcontext, oldcontext, dep, data, rank_src, rank_dst, vpid_dst, successor_repo, successor_repo_key, param)
end

function parsec_set_up_reshape_promise(es, newcontext, oldcontext, dep, data, src_rank, dst_rank, dst_vpid, successor_repo, successor_repo_key, param)
    ccall((:parsec_set_up_reshape_promise, libparsec), parsec_ontask_iterate_t, (Ptr{parsec_execution_stream_t}, Ptr{parsec_task_t}, Ptr{parsec_task_t}, Ptr{parsec_dep_t}, Ptr{parsec_dep_data_description_t}, Cint, Cint, Cint, Ptr{data_repo_t}, parsec_key_t, Ptr{Cvoid}), es, newcontext, oldcontext, dep, data, src_rank, dst_rank, dst_vpid, successor_repo, successor_repo_key, param)
end

function parsec_get_copy_reshape_from_desc(es, tp, task, dep_flow_index, reshape_repo, reshape_entry_key, data, reshape)
    ccall((:parsec_get_copy_reshape_from_desc, libparsec), Cint, (Ptr{parsec_execution_stream_t}, Ptr{parsec_taskpool_t}, Ptr{parsec_task_t}, UInt8, Ptr{data_repo_t}, parsec_key_t, Ptr{parsec_dep_data_description_t}, Ptr{Ptr{parsec_data_copy_t}}), es, tp, task, dep_flow_index, reshape_repo, reshape_entry_key, data, reshape)
end

function parsec_get_copy_reshape_from_dep(es, tp, task, dep_flow_index, reshape_repo, reshape_entry_key, data, reshape)
    ccall((:parsec_get_copy_reshape_from_dep, libparsec), Cint, (Ptr{parsec_execution_stream_t}, Ptr{parsec_taskpool_t}, Ptr{parsec_task_t}, UInt8, Ptr{data_repo_t}, parsec_key_t, Ptr{parsec_dep_data_description_t}, Ptr{Ptr{parsec_data_copy_t}}), es, tp, task, dep_flow_index, reshape_repo, reshape_entry_key, data, reshape)
end

function parsec_task_deps_with_final_output(task, deps)
    ccall((:parsec_task_deps_with_final_output, libparsec), Cint, (Ptr{parsec_task_t}, Ptr{Ptr{parsec_dep_t}}), task, deps)
end

function parsec_add_fetch_runtime_task(tp, nb_tasks)
    ccall((:parsec_add_fetch_runtime_task, libparsec), Int32, (Ptr{parsec_taskpool_t}, Int32), tp, nb_tasks)
end

function parsec_dependencies_mark_task_as_startup(task, es)
    ccall((:parsec_dependencies_mark_task_as_startup, libparsec), Cvoid, (Ptr{parsec_task_t}, Ptr{parsec_execution_stream_t}), task, es)
end

function parsec_release_local_OUT_dependencies(es, origin, origin_flow, task, dest_flow, data, pready_ring, target_repo, target_dc, target_repo_entry)
    ccall((:parsec_release_local_OUT_dependencies, libparsec), Cint, (Ptr{parsec_execution_stream_t}, Ptr{parsec_task_t}, Ptr{parsec_flow_t}, Ptr{parsec_task_t}, Ptr{parsec_flow_t}, Ptr{parsec_dep_data_description_t}, Ptr{Ptr{parsec_task_t}}, Ptr{data_repo_t}, Ptr{parsec_data_copy_t}, Ptr{data_repo_entry_t}), es, origin, origin_flow, task, dest_flow, data, pready_ring, target_repo, target_dc, target_repo_entry)
end

function parsec_set_my_execution_stream(es)
    ccall((:parsec_set_my_execution_stream, libparsec), Cvoid, (Ptr{parsec_execution_stream_t},), es)
end

@cenum parsec_matrix_type_e::UInt32 begin
    PARSEC_MATRIX_BYTE = 0
    PARSEC_MATRIX_INTEGER = 1
    PARSEC_MATRIX_FLOAT = 2
    PARSEC_MATRIX_DOUBLE = 3
    PARSEC_MATRIX_COMPLEX_FLOAT = 4
    PARSEC_MATRIX_COMPLEX_DOUBLE = 5
end

const parsec_matrix_type_t = parsec_matrix_type_e

@cenum parsec_matrix_storage_e::UInt32 begin
    PARSEC_MATRIX_LAPACK = 0
    PARSEC_MATRIX_TILE = 1
end

const parsec_matrix_storage_t = parsec_matrix_storage_e

function parsec_datadist_getsizeoftype(type)
    ccall((:parsec_datadist_getsizeoftype, libparsec), Cint, (parsec_matrix_type_t,), type)
end

function parsec_translate_matrix_type(mt, dt)
    ccall((:parsec_translate_matrix_type, libparsec), Cint, (parsec_matrix_type_t, Ptr{parsec_datatype_t}), mt, dt)
end

@cenum var"##Ctag#283"::UInt32 begin
    parsec_matrix_type = 1
    parsec_matrix_block_cyclic_type = 2
    parsec_matrix_sym_block_cyclic_type = 4
    parsec_matrix_tabular_type = 8
    parsec_matrix_sbc_type = 16
end

struct parsec_tiled_matrix_s
    super::parsec_data_collection_t
    data_map::Ptr{Ptr{parsec_data_t}}
    mtype::parsec_matrix_type_t
    storage::parsec_matrix_storage_t
    dtype::Cint
    tileld::Cint
    mb::Cint
    nb::Cint
    bsiz::Csize_t
    lm::Cint
    ln::Cint
    lmt::Cint
    lnt::Cint
    llm::Cint
    lln::Cint
    i::Cint
    j::Cint
    m::Cint
    n::Cint
    mt::Cint
    nt::Cint
    nb_local_tiles::Cint
    slm::Cint
    sln::Cint
end

const parsec_tiled_matrix_t = parsec_tiled_matrix_s

function parsec_tiled_matrix_init(tdesc, dtyp, storage, matrix_distribution_type, nodes, myrank, mb, nb, lm, ln, i, j, m, n)
    ccall((:parsec_tiled_matrix_init, libparsec), Cvoid, (Ptr{parsec_tiled_matrix_t}, parsec_matrix_type_t, parsec_matrix_storage_t, Cint, Cint, Cint, Cint, Cint, Cint, Cint, Cint, Cint, Cint, Cint), tdesc, dtyp, storage, matrix_distribution_type, nodes, myrank, mb, nb, lm, ln, i, j, m, n)
end

function parsec_tiled_matrix_destroy(tdesc)
    ccall((:parsec_tiled_matrix_destroy, libparsec), Cvoid, (Ptr{parsec_tiled_matrix_t},), tdesc)
end

function parsec_tiled_matrix_submatrix(tdesc, i, j, m, n)
    ccall((:parsec_tiled_matrix_submatrix, libparsec), Ptr{parsec_tiled_matrix_t}, (Ptr{parsec_tiled_matrix_t}, Cint, Cint, Cint, Cint), tdesc, i, j, m, n)
end

function parsec_tiled_matrix_data_write(tdesc, filename)
    ccall((:parsec_tiled_matrix_data_write, libparsec), Cint, (Ptr{parsec_tiled_matrix_t}, Ptr{Cchar}), tdesc, filename)
end

function parsec_tiled_matrix_data_read(tdesc, filename)
    ccall((:parsec_tiled_matrix_data_read, libparsec), Cint, (Ptr{parsec_tiled_matrix_t}, Ptr{Cchar}), tdesc, filename)
end

# typedef int ( * parsec_operator_t ) ( struct parsec_execution_stream_s * es , const void * src , void * dst , void * op_data , ... )
const parsec_operator_t = Ptr{Cvoid}

# typedef int ( * parsec_tiled_matrix_unary_op_t ) ( struct parsec_execution_stream_s * es , const parsec_tiled_matrix_t * desc1 , void * data1 , int uplo , int m , int n , void * args )
const parsec_tiled_matrix_unary_op_t = Ptr{Cvoid}

# typedef int ( * parsec_tiled_matrix_binary_op_t ) ( struct parsec_execution_stream_s * es , const parsec_tiled_matrix_t * desc1 , const parsec_tiled_matrix_t * desc2 , const void * data1 , void * data2 , int uplo , int m , int n , void * args )
const parsec_tiled_matrix_binary_op_t = Ptr{Cvoid}

function parsec_map_operator_New(src, dest, op, op_data)
    ccall((:parsec_map_operator_New, libparsec), Ptr{parsec_taskpool_s}, (Ptr{parsec_tiled_matrix_t}, Ptr{parsec_tiled_matrix_t}, parsec_operator_t, Ptr{Cvoid}), src, dest, op, op_data)
end

function parsec_reduce_col_New(src, dest, op, op_data)
    ccall((:parsec_reduce_col_New, libparsec), Ptr{parsec_taskpool_s}, (Ptr{parsec_tiled_matrix_t}, Ptr{parsec_tiled_matrix_t}, parsec_operator_t, Ptr{Cvoid}), src, dest, op, op_data)
end

function parsec_reduce_col_Destruct(o)
    ccall((:parsec_reduce_col_Destruct, libparsec), Cvoid, (Ptr{parsec_taskpool_s},), o)
end

function parsec_reduce_row_New(src, dest, op, op_data)
    ccall((:parsec_reduce_row_New, libparsec), Ptr{parsec_taskpool_s}, (Ptr{parsec_tiled_matrix_t}, Ptr{parsec_tiled_matrix_t}, parsec_operator_t, Ptr{Cvoid}), src, dest, op, op_data)
end

function parsec_reduce_row_Destruct(o)
    ccall((:parsec_reduce_row_Destruct, libparsec), Cvoid, (Ptr{parsec_taskpool_s},), o)
end

function parsec_apply_New(uplo, A, operation, op_args)
    ccall((:parsec_apply_New, libparsec), Ptr{parsec_taskpool_s}, (parsec_matrix_uplo_t, Ptr{parsec_tiled_matrix_t}, parsec_tiled_matrix_unary_op_t, Ptr{Cvoid}), uplo, A, operation, op_args)
end

function parsec_apply_Destruct(o)
    ccall((:parsec_apply_Destruct, libparsec), Cvoid, (Ptr{parsec_taskpool_s},), o)
end

function parsec_apply(parsec, uplo, A, operation, op_args)
    ccall((:parsec_apply, libparsec), Cint, (Ptr{parsec_context_t}, parsec_matrix_uplo_t, Ptr{parsec_tiled_matrix_t}, parsec_tiled_matrix_unary_op_t, Ptr{Cvoid}), parsec, uplo, A, operation, op_args)
end

function parsec_redistribute_New(source, target, size_row, size_col, disi_source, disj_source, disi_target, disj_target)
    ccall((:parsec_redistribute_New, libparsec), Ptr{parsec_taskpool_t}, (Ptr{parsec_tiled_matrix_t}, Ptr{parsec_tiled_matrix_t}, Cint, Cint, Cint, Cint, Cint, Cint), source, target, size_row, size_col, disi_source, disj_source, disi_target, disj_target)
end

function parsec_redistribute_Destruct(taskpool)
    ccall((:parsec_redistribute_Destruct, libparsec), Cvoid, (Ptr{parsec_taskpool_t},), taskpool)
end

function parsec_redistribute(parsec, source, target, size_row, size_col, disi_source, disj_source, disi_target, disj_target)
    ccall((:parsec_redistribute, libparsec), Cint, (Ptr{parsec_context_t}, Ptr{parsec_tiled_matrix_t}, Ptr{parsec_tiled_matrix_t}, Cint, Cint, Cint, Cint, Cint, Cint), parsec, source, target, size_row, size_col, disi_source, disj_source, disi_target, disj_target)
end

function parsec_redistribute_dtd_New(parsec, source, target, size_row, size_col, disi_source, disj_source, disi_target, disj_target)
    ccall((:parsec_redistribute_dtd_New, libparsec), Cint, (Ptr{parsec_context_t}, Ptr{parsec_tiled_matrix_t}, Ptr{parsec_tiled_matrix_t}, Cint, Cint, Cint, Cint, Cint, Cint), parsec, source, target, size_row, size_col, disi_source, disj_source, disi_target, disj_target)
end

function parsec_redistribute_dtd(parsec, source, target, size_row, size_col, disi_source, disj_source, disi_target, disj_target)
    ccall((:parsec_redistribute_dtd, libparsec), Cint, (Ptr{parsec_context_t}, Ptr{parsec_tiled_matrix_t}, Ptr{parsec_tiled_matrix_t}, Cint, Cint, Cint, Cint, Cint, Cint), parsec, source, target, size_row, size_col, disi_source, disj_source, disi_target, disj_target)
end

function parsec_tiled_matrix_create_data(matrix, ptr, pos, key)
    ccall((:parsec_tiled_matrix_create_data, libparsec), Ptr{parsec_data_t}, (Ptr{parsec_tiled_matrix_t}, Ptr{Cvoid}, Cint, parsec_data_key_t), matrix, ptr, pos, key)
end

function parsec_tiled_matrix_destroy_data(matrix)
    ccall((:parsec_tiled_matrix_destroy_data, libparsec), Cvoid, (Ptr{parsec_tiled_matrix_t},), matrix)
end

function parsec_matrix_define_datatype(newtype, oldtype, uplo, diag, m, n, ld, resized, extent)
    ccall((:parsec_matrix_define_datatype, libparsec), Cint, (Ptr{parsec_datatype_t}, parsec_datatype_t, parsec_matrix_uplo_t, Cint, Cuint, Cuint, Cuint, Cint, Ptr{Cptrdiff_t}), newtype, oldtype, uplo, diag, m, n, ld, resized, extent)
end

function parsec_matrix_adt_define_rect(adt, oldtype, m, n, ld)
    ccall((:parsec_matrix_adt_define_rect, libparsec), Cint, (Ptr{parsec_arena_datatype_t}, parsec_datatype_t, Cuint, Cuint, Cuint), adt, oldtype, m, n, ld)
end

function parsec_matrix_adt_new_rect(oldtype, m, n, ld)
    ccall((:parsec_matrix_adt_new_rect, libparsec), Ptr{parsec_arena_datatype_t}, (parsec_datatype_t, Cuint, Cuint, Cuint), oldtype, m, n, ld)
end

function parsec_matrix_adt_define_upper(adt, oldtype, diag, m)
    ccall((:parsec_matrix_adt_define_upper, libparsec), Cint, (Ptr{parsec_arena_datatype_t}, parsec_datatype_t, Cint, Cuint), adt, oldtype, diag, m)
end

function parsec_matrix_adt_new_upper(oldtype, diag, m)
    ccall((:parsec_matrix_adt_new_upper, libparsec), Ptr{parsec_arena_datatype_t}, (parsec_datatype_t, Cint, Cuint), oldtype, diag, m)
end

function parsec_matrix_adt_define_lower(adt, oldtype, diag, m)
    ccall((:parsec_matrix_adt_define_lower, libparsec), Cint, (Ptr{parsec_arena_datatype_t}, parsec_datatype_t, Cint, Cuint), adt, oldtype, diag, m)
end

function parsec_matrix_adt_new_lower(oldtype, diag, m)
    ccall((:parsec_matrix_adt_new_lower, libparsec), Ptr{parsec_arena_datatype_t}, (parsec_datatype_t, Cint, Cuint), oldtype, diag, m)
end

function parsec_matrix_adt_define_square(adt, oldtype, m)
    ccall((:parsec_matrix_adt_define_square, libparsec), Cint, (Ptr{parsec_arena_datatype_t}, parsec_datatype_t, Cuint), adt, oldtype, m)
end

function parsec_matrix_adt_new_square(oldtype, m)
    ccall((:parsec_matrix_adt_new_square, libparsec), Ptr{parsec_arena_datatype_t}, (parsec_datatype_t, Cuint), oldtype, m)
end

function parsec_matrix_adt_free(padt)
    ccall((:parsec_matrix_adt_free, libparsec), Cint, (Ptr{Ptr{parsec_arena_datatype_t}},), padt)
end

@cenum matrix_type::UInt32 begin
    matrix_Byte = 0
    matrix_Integer = 1
    matrix_RealFloat = 2
    matrix_RealDouble = 3
    matrix_ComplexFloat = 4
    matrix_ComplexDouble = 5
end

@cenum matrix_storage::UInt32 begin
    matrix_Lapack = 0
    matrix_Tile = 1
end

@cenum matrix_uplo::UInt32 begin
    matrix_Upper = 121
    matrix_Lower = 122
    matrix_UpperLower = 123
end

@cenum var"##Ctag#284"::UInt32 begin
    parsec_tiled_matrix_dc_type = 1
    two_dim_block_cyclic_type = 2
    sym_two_dim_block_cyclic_type = 4
    two_dim_tabular_type = 8
end

const parsec_tiled_matrix_dc_t = parsec_tiled_matrix_t

function parsec_tiled_matrix_dc_init(tdesc, dtyp, storage, matrix_distribution_type, nodes, myrank, mb, nb, lm, ln, i, j, m, n)
    ccall((:parsec_tiled_matrix_dc_init, libparsec), Cvoid, (Ptr{parsec_tiled_matrix_t}, parsec_matrix_type_t, parsec_matrix_storage_t, Cint, Cint, Cint, Cint, Cint, Cint, Cint, Cint, Cint, Cint, Cint), tdesc, dtyp, storage, matrix_distribution_type, nodes, myrank, mb, nb, lm, ln, i, j, m, n)
end

function parsec_tiled_matrix_dc_destroy(tdesc)
    ccall((:parsec_tiled_matrix_dc_destroy, libparsec), Cvoid, (Ptr{parsec_tiled_matrix_t},), tdesc)
end

function tiled_matrix_submatrix(tdesc, i, j, m, n)
    ccall((:tiled_matrix_submatrix, libparsec), Ptr{parsec_tiled_matrix_t}, (Ptr{parsec_tiled_matrix_t}, Cint, Cint, Cint, Cint), tdesc, i, j, m, n)
end

function tiled_matrix_data_write(tdesc, filename)
    ccall((:tiled_matrix_data_write, libparsec), Cint, (Ptr{parsec_tiled_matrix_t}, Ptr{Cchar}), tdesc, filename)
end

function tiled_matrix_data_read(tdesc, filename)
    ccall((:tiled_matrix_data_read, libparsec), Cint, (Ptr{parsec_tiled_matrix_t}, Ptr{Cchar}), tdesc, filename)
end

const tiled_matrix_unary_op_t = parsec_tiled_matrix_unary_op_t

const tiled_matrix_binary_op_t = parsec_tiled_matrix_binary_op_t

function parsec_matrix_create_data(matrix, ptr, pos, key)
    ccall((:parsec_matrix_create_data, libparsec), Ptr{parsec_data_t}, (Ptr{parsec_tiled_matrix_t}, Ptr{Cvoid}, Cint, parsec_data_key_t), matrix, ptr, pos, key)
end

function parsec_matrix_destroy_data(matrix)
    ccall((:parsec_matrix_destroy_data, libparsec), Cvoid, (Ptr{parsec_tiled_matrix_t},), matrix)
end

function parsec_matrix_del2arena(adt)
    ccall((:parsec_matrix_del2arena, libparsec), Cint, (Ptr{parsec_arena_datatype_t},), adt)
end

function parsec_del2arena(adt)
    ccall((:parsec_del2arena, libparsec), Cint, (Ptr{parsec_arena_datatype_t},), adt)
end

struct parsec_grid_2Dcyclic
    rank::Cint
    rows::Cint
    cols::Cint
    ip::Cint
    jq::Cint
    krows::Cint
    kcols::Cint
    crank::Cint
    rrank::Cint
    rloc::Cint
    cloc::Cint
    vp_p::Cint
    vp_q::Cint
end

const parsec_grid_2Dcyclic_t = parsec_grid_2Dcyclic

function parsec_grid_2Dcyclic_init(grid, rank, P, Q, kp, kq, ip, jq)
    ccall((:parsec_grid_2Dcyclic_init, libparsec), Cvoid, (Ptr{parsec_grid_2Dcyclic_t}, Cint, Cint, Cint, Cint, Cint, Cint, Cint), grid, rank, P, Q, kp, kq, ip, jq)
end

const grid_2Dcyclic_t = parsec_grid_2Dcyclic_t

function grid_2Dcyclic_init(grid, rank, P, Q, kp, kq, ip, jq)
    ccall((:grid_2Dcyclic_init, libparsec), Cvoid, (Ptr{parsec_grid_2Dcyclic_t}, Cint, Cint, Cint, Cint, Cint, Cint, Cint), grid, rank, P, Q, kp, kq, ip, jq)
end

struct parsec_matrix_sym_block_cyclic
    super::parsec_tiled_matrix_t
    grid::parsec_grid_2Dcyclic_t
    mat::Ptr{Cvoid}
    uplo::parsec_matrix_uplo_t
end

const parsec_matrix_sym_block_cyclic_t = parsec_matrix_sym_block_cyclic

function parsec_matrix_sym_block_cyclic_init(dc, mtype, myrank, mb, nb, lm, ln, i, j, m, n, P, Q, uplo)
    ccall((:parsec_matrix_sym_block_cyclic_init, libparsec), Cvoid, (Ptr{parsec_matrix_sym_block_cyclic_t}, parsec_matrix_type_t, Cint, Cint, Cint, Cint, Cint, Cint, Cint, Cint, Cint, Cint, Cint, parsec_matrix_uplo_t), dc, mtype, myrank, mb, nb, lm, ln, i, j, m, n, P, Q, uplo)
end

const sym_two_dim_block_cyclic_t = parsec_matrix_sym_block_cyclic_t

function sym_two_dim_block_cyclic_init(dc, mtype, myrank, mb, nb, lm, ln, i, j, m, n, P, Q, uplo)
    ccall((:sym_two_dim_block_cyclic_init, libparsec), Cvoid, (Ptr{parsec_matrix_sym_block_cyclic_t}, parsec_matrix_type_t, Cint, Cint, Cint, Cint, Cint, Cint, Cint, Cint, Cint, Cint, Cint, parsec_matrix_uplo_t), dc, mtype, myrank, mb, nb, lm, ln, i, j, m, n, P, Q, uplo)
end

struct parsec_matrix_block_cyclic
    super::parsec_tiled_matrix_t
    grid::parsec_grid_2Dcyclic_t
    mat::Ptr{Cvoid}
    nb_elem_r::Cint
    nb_elem_c::Cint
end

const parsec_matrix_block_cyclic_t = parsec_matrix_block_cyclic

function parsec_matrix_block_cyclic_init(twoDBCdesc, mtype, storage, myrank, mb, nb, lm, ln, i, j, m, n, p, q, kp, kq, ip, jq)
    ccall((:parsec_matrix_block_cyclic_init, libparsec), Cvoid, (Ptr{parsec_matrix_block_cyclic_t}, parsec_matrix_type_t, parsec_matrix_storage_t, Cint, Cint, Cint, Cint, Cint, Cint, Cint, Cint, Cint, Cint, Cint, Cint, Cint, Cint, Cint), twoDBCdesc, mtype, storage, myrank, mb, nb, lm, ln, i, j, m, n, p, q, kp, kq, ip, jq)
end

function parsec_matrix_block_cyclic_lapack_init(twoDBCdesc, mtype, storage, myrank, mb, nb, lm, ln, i, j, m, n, p, q, kp, kq, ip, jq, mloc, nloc)
    ccall((:parsec_matrix_block_cyclic_lapack_init, libparsec), Cvoid, (Ptr{parsec_matrix_block_cyclic_t}, parsec_matrix_type_t, parsec_matrix_storage_t, Cint, Cint, Cint, Cint, Cint, Cint, Cint, Cint, Cint, Cint, Cint, Cint, Cint, Cint, Cint, Cint, Cint), twoDBCdesc, mtype, storage, myrank, mb, nb, lm, ln, i, j, m, n, p, q, kp, kq, ip, jq, mloc, nloc)
end

function parsec_matrix_block_cyclic_kview(target, origin, kp, kq)
    ccall((:parsec_matrix_block_cyclic_kview, libparsec), Cvoid, (Ptr{parsec_matrix_block_cyclic_t}, Ptr{parsec_matrix_block_cyclic_t}, Cint, Cint), target, origin, kp, kq)
end

const two_dim_block_cyclic_t = parsec_matrix_block_cyclic_t

function two_dim_block_cyclic_init(twoDBCdesc, mtype, storage, myrank, mb, nb, lm, ln, i, j, m, n, p, q, kp, kq, ip, jq)
    ccall((:two_dim_block_cyclic_init, libparsec), Cvoid, (Ptr{parsec_matrix_block_cyclic_t}, parsec_matrix_type_t, parsec_matrix_storage_t, Cint, Cint, Cint, Cint, Cint, Cint, Cint, Cint, Cint, Cint, Cint, Cint, Cint, Cint, Cint), twoDBCdesc, mtype, storage, myrank, mb, nb, lm, ln, i, j, m, n, p, q, kp, kq, ip, jq)
end

function two_dim_block_cyclic_lapack_init(twoDBCdesc, mtype, storage, myrank, mb, nb, lm, ln, i, j, m, n, p, q, kp, kq, ip, jq, mloc, nloc)
    ccall((:two_dim_block_cyclic_lapack_init, libparsec), Cvoid, (Ptr{parsec_matrix_block_cyclic_t}, parsec_matrix_type_t, parsec_matrix_storage_t, Cint, Cint, Cint, Cint, Cint, Cint, Cint, Cint, Cint, Cint, Cint, Cint, Cint, Cint, Cint, Cint, Cint), twoDBCdesc, mtype, storage, myrank, mb, nb, lm, ln, i, j, m, n, p, q, kp, kq, ip, jq, mloc, nloc)
end

function two_dim_block_cyclic_kview(target, origin, kp, kq)
    ccall((:two_dim_block_cyclic_kview, libparsec), Cvoid, (Ptr{parsec_matrix_block_cyclic_t}, Ptr{parsec_matrix_block_cyclic_t}, Cint, Cint), target, origin, kp, kq)
end

struct parsec_hash_datadist_entry_s
    key::UInt32
    data::Ptr{parsec_data_t}
    actual_data::Ptr{Cvoid}
    rank::Cint
    vpid::Cint
    size::UInt32
    next::Ptr{parsec_hash_datadist_entry_s}
end

const parsec_hash_datadist_entry_t = parsec_hash_datadist_entry_s

struct parsec_hash_datadist_s
    super::parsec_data_collection_t
    hash_size::UInt32
    hash::Ptr{Ptr{parsec_hash_datadist_entry_t}}
end

const parsec_hash_datadist_t = parsec_hash_datadist_s

function parsec_hash_datadist_create(np, myrank)
    ccall((:parsec_hash_datadist_create, libparsec), Ptr{parsec_hash_datadist_t}, (Cint, Cint), np, myrank)
end

function parsec_hash_datadist_destroy(d)
    ccall((:parsec_hash_datadist_destroy, libparsec), Cvoid, (Ptr{parsec_hash_datadist_t},), d)
end

function parsec_hash_datadist_set_data(d, actual_data, key, vpid, rank, size)
    ccall((:parsec_hash_datadist_set_data, libparsec), Cvoid, (Ptr{parsec_hash_datadist_t}, Ptr{Cvoid}, UInt32, Cint, Cint, UInt32), d, actual_data, key, vpid, rank, size)
end

function remote_deps_allocate(lifo)
    ccall((:remote_deps_allocate, libparsec), Ptr{parsec_remote_deps_t}, (Ptr{parsec_lifo_t},), lifo)
end

@cenum dep_cmd_action_t::Int32 begin
    DEP_ACTIVATE = -1
    DEP_NEW_TASKPOOL = 0
    DEP_MEMCPY = 1
    DEP_MEMCPY_RESHAPE = 2
    DEP_RELEASE = 3
    DEP_DTD_DELAYED_RELEASE = 4
    DEP_PUT_DATA = 5
    DEP_GET_DATA = 6
    DEP_CTL = 7
    DEP_LAST = 8
end

struct dep_cmd_u
    data::NTuple{104, UInt8}
end

function Base.getproperty(x::Ptr{dep_cmd_u}, f::Symbol)
    f === :activate && return Ptr{var"##Ctag#591"}(x + 0)
    f === :release && return Ptr{var"##Ctag#592"}(x + 0)
    f === :ctl && return Ptr{var"##Ctag#593"}(x + 0)
    f === :new_taskpool && return Ptr{var"##Ctag#594"}(x + 0)
    f === :memcpy && return Ptr{var"##Ctag#595"}(x + 0)
    f === :memcpy_reshape && return Ptr{var"##Ctag#596"}(x + 0)
    return getfield(x, f)
end

function Base.getproperty(x::dep_cmd_u, f::Symbol)
    r = Ref{dep_cmd_u}(x)
    ptr = Base.unsafe_convert(Ptr{dep_cmd_u}, r)
    fptr = getproperty(ptr, f)
    GC.@preserve r unsafe_load(fptr)
end

function Base.setproperty!(x::Ptr{dep_cmd_u}, f::Symbol, v)
    unsafe_store!(getproperty(x, f), v)
end

function Base.propertynames(x::dep_cmd_u, private::Bool = false)
    (:activate, :release, :ctl, :new_taskpool, :memcpy, :memcpy_reshape, if private
            fieldnames(typeof(x))
        else
            ()
        end...)
end

const dep_cmd_t = dep_cmd_u

struct dep_cmd_item_s
    data::NTuple{208, UInt8}
end

function Base.getproperty(x::Ptr{dep_cmd_item_s}, f::Symbol)
    f === :super && return Ptr{parsec_list_item_t}(x + 0)
    f === :pos_list && return Ptr{parsec_list_item_t}(x + 48)
    f === :action && return Ptr{dep_cmd_action_t}(x + 96)
    f === :priority && return Ptr{Cint}(x + 100)
    f === :cmd && return Ptr{dep_cmd_t}(x + 104)
    return getfield(x, f)
end

function Base.getproperty(x::dep_cmd_item_s, f::Symbol)
    r = Ref{dep_cmd_item_s}(x)
    ptr = Base.unsafe_convert(Ptr{dep_cmd_item_s}, r)
    fptr = getproperty(ptr, f)
    GC.@preserve r unsafe_load(fptr)
end

function Base.setproperty!(x::Ptr{dep_cmd_item_s}, f::Symbol, v)
    unsafe_store!(getproperty(x, f), v)
end

function Base.propertynames(x::dep_cmd_item_s, private::Bool = false)
    (:super, :pos_list, :action, :priority, :cmd, if private
            fieldnames(typeof(x))
        else
            ()
        end...)
end

const dep_cmd_item_t = dep_cmd_item_s

function parsec_bindthread(cpu, ht)
    ccall((:parsec_bindthread, libparsec), Cint, (Cint, Cint), cpu, ht)
end

function parsec_bindthread_mask(cpuset)
    ccall((:parsec_bindthread_mask, libparsec), Cint, (hwloc_cpuset_t,), cpuset)
end

const parsec_dequeue_t = parsec_list_t

function parsec_dequeue_is_empty(dequeue)
    ccall((:parsec_dequeue_is_empty, libparsec), Cint, (Ptr{parsec_dequeue_t},), dequeue)
end

function parsec_dequeue_pop_back(dequeue)
    ccall((:parsec_dequeue_pop_back, libparsec), Ptr{parsec_list_item_t}, (Ptr{parsec_dequeue_t},), dequeue)
end

function parsec_dequeue_try_pop_back(dequeue)
    ccall((:parsec_dequeue_try_pop_back, libparsec), Ptr{parsec_list_item_t}, (Ptr{parsec_dequeue_t},), dequeue)
end

function parsec_dequeue_pop_front(dequeue)
    ccall((:parsec_dequeue_pop_front, libparsec), Ptr{parsec_list_item_t}, (Ptr{parsec_dequeue_t},), dequeue)
end

function parsec_dequeue_try_pop_front(dequeue)
    ccall((:parsec_dequeue_try_pop_front, libparsec), Ptr{parsec_list_item_t}, (Ptr{parsec_dequeue_t},), dequeue)
end

function parsec_dequeue_push_back(dequeue, item)
    ccall((:parsec_dequeue_push_back, libparsec), Cvoid, (Ptr{parsec_dequeue_t}, Ptr{parsec_list_item_t}), dequeue, item)
end

function parsec_dequeue_push_front(dequeue, item)
    ccall((:parsec_dequeue_push_front, libparsec), Cvoid, (Ptr{parsec_dequeue_t}, Ptr{parsec_list_item_t}), dequeue, item)
end

function parsec_dequeue_chain_front(dequeue, items)
    ccall((:parsec_dequeue_chain_front, libparsec), Cvoid, (Ptr{parsec_dequeue_t}, Ptr{parsec_list_item_t}), dequeue, items)
end

function parsec_dequeue_chain_back(dequeue, items)
    ccall((:parsec_dequeue_chain_back, libparsec), Cvoid, (Ptr{parsec_dequeue_t}, Ptr{parsec_list_item_t}), dequeue, items)
end

function parsec_dequeue_nolock_is_empty(dequeue)
    ccall((:parsec_dequeue_nolock_is_empty, libparsec), Cint, (Ptr{parsec_dequeue_t},), dequeue)
end

function parsec_dequeue_nolock_pop_front(dequeue)
    ccall((:parsec_dequeue_nolock_pop_front, libparsec), Ptr{parsec_list_item_t}, (Ptr{parsec_dequeue_t},), dequeue)
end

function parsec_dequeue_nolock_pop_back(dequeue)
    ccall((:parsec_dequeue_nolock_pop_back, libparsec), Ptr{parsec_list_item_t}, (Ptr{parsec_dequeue_t},), dequeue)
end

function parsec_dequeue_nolock_push_front(dequeue, item)
    ccall((:parsec_dequeue_nolock_push_front, libparsec), Cvoid, (Ptr{parsec_dequeue_t}, Ptr{parsec_list_item_t}), dequeue, item)
end

function parsec_dequeue_nolock_push_back(dequeue, item)
    ccall((:parsec_dequeue_nolock_push_back, libparsec), Cvoid, (Ptr{parsec_dequeue_t}, Ptr{parsec_list_item_t}), dequeue, item)
end

function parsec_dequeue_nolock_chain_front(dequeue, items)
    ccall((:parsec_dequeue_nolock_chain_front, libparsec), Cvoid, (Ptr{parsec_dequeue_t}, Ptr{parsec_list_item_t}), dequeue, items)
end

function parsec_dequeue_nolock_chain_back(dequeue, items)
    ccall((:parsec_dequeue_nolock_chain_back, libparsec), Cvoid, (Ptr{parsec_dequeue_t}, Ptr{parsec_list_item_t}), dequeue, items)
end

@cenum parsec_mem_type_t::UInt32 begin
    PARSEC_MEM_TYPE_CONTIGUOUS = 0
    PARSEC_MEM_TYPE_NONCONTIGUOUS = 1
end

@cenum parsec_remote_dep_tag_t::UInt32 begin
    PARSEC_CE_MPI_FUNNELLED_GET_TAG_INTERNAL = 0
    PARSEC_CE_MPI_FUNNELLED_PUT_TAG_INTERNAL = 1
    PARSEC_CE_REMOTE_DEP_ACTIVATE_TAG = 2
    PARSEC_CE_REMOTE_DEP_GET_DATA_TAG = 3
    PARSEC_CE_REMOTE_DEP_PUT_END_TAG = 4
    PARSEC_TERMDET_FOURCOUNTER_MSG_TAG = 5
    PARSEC_TERMDET_USER_TRIGGER_MSG_TAG = 6
    PARSEC_DSL_TTG_TAG = 7
    PARSEC_DSL_TTG_RMA_TAG = 8
    PARSEC_CE_REMOTE_DEP_MAX_CTRL_TAG = 9
end

const parsec_ce_mem_reg_handle_t = Ptr{Cvoid}

struct parsec_comm_engine_capabilites_s
    data::NTuple{4, UInt8}
end

function Base.getproperty(x::Ptr{parsec_comm_engine_capabilites_s}, f::Symbol)
    f === :sided && return (Ptr{Cuint}(x + 0), 0, 2)
    f === :supports_noncontiguous_datatype && return (Ptr{Cuint}(x + 0), 2, 1)
    f === :multithreaded && return (Ptr{Cuint}(x + 0), 3, 1)
    f === :buffer_device_types && return Ptr{UInt8}(x + 1)
    return getfield(x, f)
end

function Base.getproperty(x::parsec_comm_engine_capabilites_s, f::Symbol)
    r = Ref{parsec_comm_engine_capabilites_s}(x)
    ptr = Base.unsafe_convert(Ptr{parsec_comm_engine_capabilites_s}, r)
    fptr = getproperty(ptr, f)
    begin
        if fptr isa Ptr
            return GC.@preserve(r, unsafe_load(fptr))
        else
            (baseptr, offset, width) = fptr
            ty = eltype(baseptr)
            baseptr32 = convert(Ptr{UInt32}, baseptr)
            u64 = GC.@preserve(r, unsafe_load(baseptr32))
            if offset + width > 32
                u64 |= GC.@preserve(r, unsafe_load(baseptr32 + 4)) << 32
            end
            u64 = u64 >> offset & (1 << width - 1)
            return u64 % ty
        end
    end
end

function Base.setproperty!(x::Ptr{parsec_comm_engine_capabilites_s}, f::Symbol, v)
    fptr = getproperty(x, f)
    if fptr isa Ptr
        unsafe_store!(getproperty(x, f), v)
    else
        (baseptr, offset, width) = fptr
        baseptr32 = convert(Ptr{UInt32}, baseptr)
        u64 = unsafe_load(baseptr32)
        straddle = offset + width > 32
        if straddle
            u64 |= unsafe_load(baseptr32 + 4) << 32
        end
        mask = 1 << width - 1
        u64 &= ~(mask << offset)
        u64 |= (unsigned(v) & mask) << offset
        unsafe_store!(baseptr32, u64 & typemax(UInt32))
        if straddle
            unsafe_store!(baseptr32 + 4, u64 >> 32)
        end
    end
end

function Base.propertynames(x::parsec_comm_engine_capabilites_s, private::Bool = false)
    (:sided, :supports_noncontiguous_datatype, :multithreaded, :buffer_device_types, if private
            fieldnames(typeof(x))
        else
            ()
        end...)
end

const parsec_comm_engine_capabilites_t = parsec_comm_engine_capabilites_s

# typedef int ( * parsec_ce_enable_fn_t ) ( parsec_comm_engine_t * comm_engine )
const parsec_ce_enable_fn_t = Ptr{Cvoid}

# typedef int ( * parsec_ce_disable_fn_t ) ( parsec_comm_engine_t * comm_engine )
const parsec_ce_disable_fn_t = Ptr{Cvoid}

# typedef int ( * parsec_ce_set_ctx_fn_t ) ( parsec_comm_engine_t * comm_engine , intptr_t ctx )
const parsec_ce_set_ctx_fn_t = Ptr{Cvoid}

# typedef int ( * parsec_ce_fini_fn_t ) ( parsec_comm_engine_t * comm_engine )
const parsec_ce_fini_fn_t = Ptr{Cvoid}

# typedef int ( * parsec_ce_tag_register_fn_t ) ( parsec_ce_tag_t tag , parsec_ce_am_callback_t cb , void * cb_data , size_t msg_length /*bytes*/ )
const parsec_ce_tag_register_fn_t = Ptr{Cvoid}

# typedef int ( * parsec_ce_tag_unregister_fn_t ) ( parsec_ce_tag_t tag )
const parsec_ce_tag_unregister_fn_t = Ptr{Cvoid}

# typedef int ( * parsec_ce_mem_register_fn_t ) ( void * mem , parsec_mem_type_t mem_type , size_t count , parsec_datatype_t datatype , size_t mem_size , parsec_ce_mem_reg_handle_t * lreg , size_t * lreg_size )
const parsec_ce_mem_register_fn_t = Ptr{Cvoid}

# typedef int ( * parsec_ce_mem_unregister_fn_t ) ( parsec_ce_mem_reg_handle_t * lreg )
const parsec_ce_mem_unregister_fn_t = Ptr{Cvoid}

# typedef int ( * parsec_ce_get_mem_reg_handle_size_fn_t ) ( void )
const parsec_ce_get_mem_reg_handle_size_fn_t = Ptr{Cvoid}

# typedef int ( * parsec_ce_mem_retrieve_fn_t ) ( parsec_ce_mem_reg_handle_t lreg , void * * mem , parsec_datatype_t * datatype , int * count )
const parsec_ce_mem_retrieve_fn_t = Ptr{Cvoid}

# typedef int ( * parsec_ce_put_fn_t ) ( parsec_comm_engine_t * comm_engine , parsec_ce_mem_reg_handle_t lreg , ptrdiff_t ldispl , parsec_ce_mem_reg_handle_t rreg , ptrdiff_t rdispl , size_t size , int remote , parsec_ce_onesided_callback_t l_cb , void * l_cb_data , parsec_ce_tag_t r_tag , void * r_cb_data , size_t r_cb_data_size )
const parsec_ce_put_fn_t = Ptr{Cvoid}

# typedef int ( * parsec_ce_get_fn_t ) ( parsec_comm_engine_t * comm_engine , parsec_ce_mem_reg_handle_t lreg , ptrdiff_t ldispl , parsec_ce_mem_reg_handle_t rreg , ptrdiff_t rdispl , size_t size , int remote , parsec_ce_onesided_callback_t l_cb , void * l_cb_data , parsec_ce_tag_t r_tag , void * r_cb_data , size_t r_cb_data_size )
const parsec_ce_get_fn_t = Ptr{Cvoid}

# typedef int ( * parsec_ce_progress_fn_t ) ( parsec_comm_engine_t * comm_engine )
const parsec_ce_progress_fn_t = Ptr{Cvoid}

# typedef int ( * parsec_ce_pack_fn_t ) ( parsec_comm_engine_t * ce , void * inbuf , int incount , parsec_datatype_t type , void * outbuf , int outsize , int * positionA )
const parsec_ce_pack_fn_t = Ptr{Cvoid}

# typedef int ( * parsec_ce_pack_size_fn_t ) ( parsec_comm_engine_t * ce , int incount , parsec_datatype_t type , int * size )
const parsec_ce_pack_size_fn_t = Ptr{Cvoid}

# typedef int ( * parsec_ce_unpack_fn_t ) ( parsec_comm_engine_t * ce , void * inbuf , int insize , int * position , void * outbuf , int outcount , parsec_datatype_t type )
const parsec_ce_unpack_fn_t = Ptr{Cvoid}

# typedef int ( * parsec_ce_reshape_fn_t ) ( parsec_comm_engine_t * ce , parsec_execution_stream_t * es , parsec_data_copy_t * dst , int64_t displ_dst , parsec_datatype_t layout_dst , uint64_t count_dst , parsec_data_copy_t * src , int64_t displ_src , parsec_datatype_t layout_src , uint64_t count_src )
const parsec_ce_reshape_fn_t = Ptr{Cvoid}

# typedef int ( * parsec_ce_sync_fn_t ) ( parsec_comm_engine_t * comm_engine )
const parsec_ce_sync_fn_t = Ptr{Cvoid}

# typedef int ( * parsec_ce_can_serve_fn_t ) ( parsec_comm_engine_t * comm_engine )
const parsec_ce_can_serve_fn_t = Ptr{Cvoid}

# typedef int ( * parsec_ce_send_active_message_fn_t ) ( parsec_comm_engine_t * comm_engine , parsec_ce_tag_t tag , int remote , void * addr , size_t size )
const parsec_ce_send_active_message_fn_t = Ptr{Cvoid}

# typedef int ( * parsec_ce_taskpool_sync_ids_fn_t ) ( parsec_comm_engine_t * comm_engine , intptr_t comm_ctx , uint32_t * next_taskpool_id )
const parsec_ce_taskpool_sync_ids_fn_t = Ptr{Cvoid}

# typedef int ( * parsec_ce_node_reduce_fn_t ) ( parsec_comm_engine_t * comm_engine , void * buffer , int count , parsec_datatype_t dtt , parsec_ce_reduce_op_t op , int * nb_local )
const parsec_ce_node_reduce_fn_t = Ptr{Cvoid}

# typedef int ( * parsec_ce_describe_fn_t ) ( parsec_comm_engine_t * comm_engine , size_t len , char * description )
const parsec_ce_describe_fn_t = Ptr{Cvoid}

struct parsec_comm_engine_s
    data::NTuple{200, UInt8}
end

function Base.getproperty(x::Ptr{parsec_comm_engine_s}, f::Symbol)
    f === :parsec_context && return Ptr{Ptr{parsec_context_t}}(x + 0)
    f === :capabilites && return Ptr{parsec_comm_engine_capabilites_t}(x + 8)
    f === :enable && return Ptr{parsec_ce_enable_fn_t}(x + 16)
    f === :disable && return Ptr{parsec_ce_disable_fn_t}(x + 24)
    f === :set_ctx && return Ptr{parsec_ce_set_ctx_fn_t}(x + 32)
    f === :fini && return Ptr{parsec_ce_fini_fn_t}(x + 40)
    f === :tag_register && return Ptr{parsec_ce_tag_register_fn_t}(x + 48)
    f === :tag_unregister && return Ptr{parsec_ce_tag_unregister_fn_t}(x + 56)
    f === :mem_register && return Ptr{parsec_ce_mem_register_fn_t}(x + 64)
    f === :mem_unregister && return Ptr{parsec_ce_mem_unregister_fn_t}(x + 72)
    f === :get_mem_handle_size && return Ptr{parsec_ce_get_mem_reg_handle_size_fn_t}(x + 80)
    f === :mem_retrieve && return Ptr{parsec_ce_mem_retrieve_fn_t}(x + 88)
    f === :put && return Ptr{parsec_ce_put_fn_t}(x + 96)
    f === :get && return Ptr{parsec_ce_get_fn_t}(x + 104)
    f === :progress && return Ptr{parsec_ce_progress_fn_t}(x + 112)
    f === :pack && return Ptr{parsec_ce_pack_fn_t}(x + 120)
    f === :pack_size && return Ptr{parsec_ce_pack_size_fn_t}(x + 128)
    f === :unpack && return Ptr{parsec_ce_unpack_fn_t}(x + 136)
    f === :reshape && return Ptr{parsec_ce_reshape_fn_t}(x + 144)
    f === :sync && return Ptr{parsec_ce_sync_fn_t}(x + 152)
    f === :can_serve && return Ptr{parsec_ce_can_serve_fn_t}(x + 160)
    f === :send_am && return Ptr{parsec_ce_send_active_message_fn_t}(x + 168)
    f === :taskpool_sync_ids && return Ptr{parsec_ce_taskpool_sync_ids_fn_t}(x + 176)
    f === :node_reduce && return Ptr{parsec_ce_node_reduce_fn_t}(x + 184)
    f === :describe && return Ptr{parsec_ce_describe_fn_t}(x + 192)
    return getfield(x, f)
end

function Base.getproperty(x::parsec_comm_engine_s, f::Symbol)
    r = Ref{parsec_comm_engine_s}(x)
    ptr = Base.unsafe_convert(Ptr{parsec_comm_engine_s}, r)
    fptr = getproperty(ptr, f)
    GC.@preserve r unsafe_load(fptr)
end

function Base.setproperty!(x::Ptr{parsec_comm_engine_s}, f::Symbol, v)
    unsafe_store!(getproperty(x, f), v)
end

function Base.propertynames(x::parsec_comm_engine_s, private::Bool = false)
    (:parsec_context, :capabilites, :enable, :disable, :set_ctx, :fini, :tag_register, :tag_unregister, :mem_register, :mem_unregister, :get_mem_handle_size, :mem_retrieve, :put, :get, :progress, :pack, :pack_size, :unpack, :reshape, :sync, :can_serve, :send_am, :taskpool_sync_ids, :node_reduce, :describe, if private
            fieldnames(typeof(x))
        else
            ()
        end...)
end

const parsec_comm_engine_t = parsec_comm_engine_s

# typedef int ( * parsec_ce_callback_t ) ( void * cb_data )
const parsec_ce_callback_t = Ptr{Cvoid}

const parsec_ce_tag_t = UInt64

# typedef int ( * parsec_ce_am_callback_t ) ( parsec_comm_engine_t * ce , parsec_ce_tag_t tag , void * msg , size_t msg_size , int src , void * cb_data )
const parsec_ce_am_callback_t = Ptr{Cvoid}

# typedef int ( * parsec_ce_onesided_callback_t ) ( parsec_comm_engine_t * comm_engine , parsec_ce_mem_reg_handle_t lreg , ptrdiff_t ldispl , parsec_ce_mem_reg_handle_t rreg , ptrdiff_t rdispl , size_t size , int remote , void * cb_data )
const parsec_ce_onesided_callback_t = Ptr{Cvoid}

@cenum parsec_ce_reduce_op_e::UInt32 begin
    PARSEC_CE_REDUCE_OP_MAX = 0
    PARSEC_CE_REDUCE_OP_SUM = 1
end

const parsec_ce_reduce_op_t = parsec_ce_reduce_op_e

function parsec_comm_engine_init(parsec_context)
    ccall((:parsec_comm_engine_init, libparsec), Ptr{parsec_comm_engine_t}, (Ptr{parsec_context_t},), parsec_context)
end

function parsec_comm_engine_fini(comm_engine)
    ccall((:parsec_comm_engine_fini, libparsec), Cint, (Ptr{parsec_comm_engine_t},), comm_engine)
end

struct remote_dep_wire_get_s
    source_deps::remote_dep_datakey_t
    remote_callback_data::remote_dep_datakey_t
    output_mask::remote_dep_datakey_t
    callback_fn::Csize_t
    remote_memory_handle::parsec_ce_mem_reg_handle_t
end

const remote_dep_wire_get_t = remote_dep_wire_get_s

struct parsec_remote_dep_context_t
    data::NTuple{64, UInt8}
end

function Base.getproperty(x::Ptr{parsec_remote_dep_context_t}, f::Symbol)
    f === :freelist && return Ptr{parsec_lifo_t}(x + 0)
    f === :max_dep_count && return Ptr{UInt32}(x + 48)
    f === :max_nodes_number && return Ptr{UInt32}(x + 52)
    f === :elem_size && return Ptr{UInt32}(x + 56)
    return getfield(x, f)
end

function Base.getproperty(x::parsec_remote_dep_context_t, f::Symbol)
    r = Ref{parsec_remote_dep_context_t}(x)
    ptr = Base.unsafe_convert(Ptr{parsec_remote_dep_context_t}, r)
    fptr = getproperty(ptr, f)
    GC.@preserve r unsafe_load(fptr)
end

function Base.setproperty!(x::Ptr{parsec_remote_dep_context_t}, f::Symbol, v)
    unsafe_store!(getproperty(x, f), v)
end

function Base.propertynames(x::parsec_remote_dep_context_t, private::Bool = false)
    (:freelist, :max_dep_count, :max_nodes_number, :elem_size, if private
            fieldnames(typeof(x))
        else
            ()
        end...)
end

function remote_dep_dequeue_on(context)
    ccall((:remote_dep_dequeue_on, libparsec), Cint, (Ptr{parsec_context_t},), context)
end

function remote_dep_dequeue_off(context)
    ccall((:remote_dep_dequeue_off, libparsec), Cint, (Ptr{parsec_context_t},), context)
end

function remote_dep_dequeue_new_taskpool(tp)
    ccall((:remote_dep_dequeue_new_taskpool, libparsec), Cint, (Ptr{parsec_taskpool_t},), tp)
end

function remote_dep_dequeue_nothread_progress(es, cycles)
    ccall((:remote_dep_dequeue_nothread_progress, libparsec), Cint, (Ptr{parsec_execution_stream_t}, Cint), es, cycles)
end

function remote_deps_free(deps)
    ccall((:remote_deps_free, libparsec), Cvoid, (Ptr{parsec_remote_deps_t},), deps)
end

function parsec_remote_dep_init(context)
    ccall((:parsec_remote_dep_init, libparsec), Cint, (Ptr{parsec_context_t},), context)
end

function parsec_remote_dep_fini(context)
    ccall((:parsec_remote_dep_fini, libparsec), Cint, (Ptr{parsec_context_t},), context)
end

function parsec_remote_dep_on(context)
    ccall((:parsec_remote_dep_on, libparsec), Cint, (Ptr{parsec_context_t},), context)
end

function parsec_remote_dep_off(context)
    ccall((:parsec_remote_dep_off, libparsec), Cint, (Ptr{parsec_context_t},), context)
end

function parsec_remote_dep_progress(es)
    ccall((:parsec_remote_dep_progress, libparsec), Cint, (Ptr{parsec_execution_stream_t},), es)
end

function parsec_remote_dep_new_taskpool(tp)
    ccall((:parsec_remote_dep_new_taskpool, libparsec), Cint, (Ptr{parsec_taskpool_t},), tp)
end

function parsec_remote_dep_activate(es, origin, remote_deps, propagation_mask)
    ccall((:parsec_remote_dep_activate, libparsec), Cint, (Ptr{parsec_execution_stream_t}, Ptr{parsec_task_t}, Ptr{parsec_remote_deps_t}, UInt32), es, origin, remote_deps, propagation_mask)
end

function parsec_remote_dep_memcpy(es, tp, dst, src, data)
    ccall((:parsec_remote_dep_memcpy, libparsec), Cvoid, (Ptr{parsec_execution_stream_t}, Ptr{parsec_taskpool_t}, Ptr{parsec_data_copy_t}, Ptr{parsec_data_copy_t}, Ptr{parsec_dep_data_description_t}), es, tp, dst, src, data)
end

function remote_dep_dequeue_delayed_dep_release(deps)
    ccall((:remote_dep_dequeue_delayed_dep_release, libparsec), Cint, (Ptr{parsec_remote_deps_t},), deps)
end

function parsec_remote_dep_reconfigure(context)
    ccall((:parsec_remote_dep_reconfigure, libparsec), Cint, (Ptr{parsec_context_t},), context)
end

function parsec_remote_dep_propagate(es, task, deps)
    ccall((:parsec_remote_dep_propagate, libparsec), Cint, (Ptr{parsec_execution_stream_t}, Ptr{parsec_task_t}, Ptr{parsec_remote_deps_t}), es, task, deps)
end

function remote_dep_bcast_is_star(taskpool)
    ccall((:remote_dep_bcast_is_star, libparsec), Cint, (Ptr{parsec_taskpool_t},), taskpool)
end

function remote_dep_bcast_group_size(nb_outputs)
    ccall((:remote_dep_bcast_group_size, libparsec), Cint, (Cint,), nb_outputs)
end

function parsec_dep_description_retarget(desc, from, to)
    ccall((:parsec_dep_description_retarget, libparsec), Cvoid, (Ptr{parsec_dep_type_description_s}, Ptr{parsec_data_copy_s}, Ptr{parsec_data_copy_s}), desc, from, to)
end

function remote_dep_dequeue_main(context)
    ccall((:remote_dep_dequeue_main, libparsec), Ptr{Cvoid}, (Ptr{parsec_context_t},), context)
end

function remote_dep_dequeue_init(context)
    ccall((:remote_dep_dequeue_init, libparsec), Cint, (Ptr{parsec_context_t},), context)
end

function remote_dep_dequeue_fini(context)
    ccall((:remote_dep_dequeue_fini, libparsec), Cint, (Ptr{parsec_context_t},), context)
end

function remote_dep_dequeue_send(es, rank, deps)
    ccall((:remote_dep_dequeue_send, libparsec), Cint, (Ptr{parsec_execution_stream_t}, Cint, Ptr{parsec_remote_deps_t}), es, rank, deps)
end

function remote_dep_bind_thread(context)
    ccall((:remote_dep_bind_thread, libparsec), Cint, (Ptr{parsec_context_t},), context)
end

function remote_dep_complete_and_cleanup(deps, ncompleted)
    ccall((:remote_dep_complete_and_cleanup, libparsec), Cint, (Ptr{Ptr{parsec_remote_deps_t}}, Cint), deps, ncompleted)
end

function remote_dep_inc_flying_messages(handle)
    ccall((:remote_dep_inc_flying_messages, libparsec), Cvoid, (Ptr{parsec_taskpool_t},), handle)
end

function remote_dep_dec_flying_messages(handle)
    ccall((:remote_dep_dec_flying_messages, libparsec), Cvoid, (Ptr{parsec_taskpool_t},), handle)
end

function remote_deps_allocation_init(np, max_output_deps)
    ccall((:remote_deps_allocation_init, libparsec), Cvoid, (Cint, Cint), np, max_output_deps)
end

function remote_deps_allocation_fini()
    ccall((:remote_deps_allocation_fini, libparsec), Cvoid, ())
end

struct parsec_profile_remote_dep_comm_info_t
    rank_src::Cint
    rank_dst::Cint
    tid::UInt64
    tpid::UInt32
    tcid::UInt32
    msg_size::Cint
    dep::Cint
end

function remote_dep_cmd_to_string(origin, str, len)
    ccall((:remote_dep_cmd_to_string, libparsec), Ptr{Cchar}, (Ptr{remote_dep_wire_activate_t}, Ptr{Cchar}, Csize_t), origin, str, len)
end

function remote_dep_rank_bits_length_for(np)
    ccall((:remote_dep_rank_bits_length_for, libparsec), UInt32, (Cint,), np)
end

function remote_dep_rank_bits_length()
    ccall((:remote_dep_rank_bits_length, libparsec), UInt32, ())
end

function remote_dep_popcount(word)
    ccall((:remote_dep_popcount, libparsec), Cint, (UInt32,), word)
end

function remote_dep_rank_position(rank_bits, bank, bit)
    ccall((:remote_dep_rank_position, libparsec), Cint, (Ptr{UInt32}, UInt32, UInt32), rank_bits, bank, bit)
end

function remote_dep_rank_to_bit(rank, bank, bit, root)
    ccall((:remote_dep_rank_to_bit, libparsec), Cvoid, (Cint, Ptr{UInt32}, Ptr{UInt32}, Cint), rank, bank, bit, root)
end

function remote_dep_bit_to_rank(rank, bank, bit, root)
    ccall((:remote_dep_bit_to_rank, libparsec), Cvoid, (Ptr{Cint}, UInt32, UInt32, Cint), rank, bank, bit, root)
end

struct parsec_apply_taskpool_s
    super::parsec_taskpool_t
    _g_uplo::Cint
    _g_descA::Ptr{parsec_tiled_matrix_t}
    _g_operation::parsec_tiled_matrix_unary_op_t
    _g_op_args::Ptr{Cvoid}
    _g_matrix_upper::Cint
    _g_matrix_lower::Cint
    arenas_datatypes::NTuple{1, parsec_arena_datatype_t}
    arenas_datatypes_size::UInt32
end

const parsec_apply_taskpool_t = parsec_apply_taskpool_s

function parsec_apply_new(_g_uplo, _g_descA, _g_operation, _g_op_args)
    ccall((:parsec_apply_new, libparsec), Ptr{parsec_apply_taskpool_t}, (Cint, Ptr{parsec_tiled_matrix_t}, parsec_tiled_matrix_unary_op_t, Ptr{Cvoid}), _g_uplo, _g_descA, _g_operation, _g_op_args)
end

struct __parsec_apply_APPLY_DIAG_assignment_s
    k::parsec_assignment_t
    reserved::NTuple{19, parsec_assignment_t}
end

const __parsec_apply_APPLY_DIAG_parsec_assignment_t = __parsec_apply_APPLY_DIAG_assignment_s

struct __parsec_apply_APPLY_DIAG_data_s
    _f_A::parsec_data_pair_t
    unused::NTuple{19, parsec_data_pair_t}
end

const __parsec_apply_APPLY_DIAG_data_t = __parsec_apply_APPLY_DIAG_data_s

struct __parsec_apply_APPLY_DIAG_task_s
    super::parsec_list_item_t
    mempool_owner::Ptr{parsec_thread_mempool_t}
    taskpool::Ptr{parsec_taskpool_t}
    task_class::Ptr{parsec_task_class_t}
    priority::Int32
    status::UInt8
    chore_mask::UInt8
    selected_chore::Int16
    pinned_input_mask::UInt32
    selected_device::Ptr{parsec_device_module_t}
    load::UInt64
    repo_entry::Ptr{data_repo_entry_s}
    locals::__parsec_apply_APPLY_DIAG_assignment_s
    data::__parsec_apply_APPLY_DIAG_data_s
end

const __parsec_apply_APPLY_DIAG_task_t = __parsec_apply_APPLY_DIAG_task_s

struct __parsec_apply_APPLY_U_assignment_s
    m::parsec_assignment_t
    n::parsec_assignment_t
    reserved::NTuple{18, parsec_assignment_t}
end

const __parsec_apply_APPLY_U_parsec_assignment_t = __parsec_apply_APPLY_U_assignment_s

struct __parsec_apply_APPLY_U_data_s
    _f_A::parsec_data_pair_t
    unused::NTuple{19, parsec_data_pair_t}
end

const __parsec_apply_APPLY_U_data_t = __parsec_apply_APPLY_U_data_s

struct __parsec_apply_APPLY_U_task_s
    super::parsec_list_item_t
    mempool_owner::Ptr{parsec_thread_mempool_t}
    taskpool::Ptr{parsec_taskpool_t}
    task_class::Ptr{parsec_task_class_t}
    priority::Int32
    status::UInt8
    chore_mask::UInt8
    selected_chore::Int16
    pinned_input_mask::UInt32
    selected_device::Ptr{parsec_device_module_t}
    load::UInt64
    repo_entry::Ptr{data_repo_entry_s}
    locals::__parsec_apply_APPLY_U_assignment_s
    data::__parsec_apply_APPLY_U_data_s
end

const __parsec_apply_APPLY_U_task_t = __parsec_apply_APPLY_U_task_s

struct __parsec_apply_APPLY_L_assignment_s
    m::parsec_assignment_t
    n::parsec_assignment_t
    reserved::NTuple{18, parsec_assignment_t}
end

const __parsec_apply_APPLY_L_parsec_assignment_t = __parsec_apply_APPLY_L_assignment_s

struct __parsec_apply_APPLY_L_data_s
    _f_A::parsec_data_pair_t
    unused::NTuple{19, parsec_data_pair_t}
end

const __parsec_apply_APPLY_L_data_t = __parsec_apply_APPLY_L_data_s

struct __parsec_apply_APPLY_L_task_s
    super::parsec_list_item_t
    mempool_owner::Ptr{parsec_thread_mempool_t}
    taskpool::Ptr{parsec_taskpool_t}
    task_class::Ptr{parsec_task_class_t}
    priority::Int32
    status::UInt8
    chore_mask::UInt8
    selected_chore::Int16
    pinned_input_mask::UInt32
    selected_device::Ptr{parsec_device_module_t}
    load::UInt64
    repo_entry::Ptr{data_repo_entry_s}
    locals::__parsec_apply_APPLY_L_assignment_s
    data::__parsec_apply_APPLY_L_data_s
end

const __parsec_apply_APPLY_L_task_t = __parsec_apply_APPLY_L_task_s

struct parsec_diag_band_to_rect_taskpool_s
    super::parsec_taskpool_t
    _g_descA::Ptr{parsec_matrix_sym_block_cyclic_t}
    _g_descB::Ptr{parsec_matrix_block_cyclic_t}
    _g_MT::Cint
    _g_NT::Cint
    _g_MB::Cint
    _g_NB::Cint
    _g_TY::Csize_t
    arenas_datatypes::NTuple{1, parsec_arena_datatype_t}
    arenas_datatypes_size::UInt32
end

const parsec_diag_band_to_rect_taskpool_t = parsec_diag_band_to_rect_taskpool_s

function parsec_diag_band_to_rect_new(_g_descA, _g_descB, _g_MT, _g_NT, _g_MB, _g_NB, _g_TY)
    ccall((:parsec_diag_band_to_rect_new, libparsec), Ptr{parsec_diag_band_to_rect_taskpool_t}, (Ptr{parsec_matrix_sym_block_cyclic_t}, Ptr{parsec_matrix_block_cyclic_t}, Cint, Cint, Cint, Cint, Csize_t), _g_descA, _g_descB, _g_MT, _g_NT, _g_MB, _g_NB, _g_TY)
end

struct __parsec_diag_band_to_rect_read_subdiag_assignment_s
    k::parsec_assignment_t
    reserved::NTuple{19, parsec_assignment_t}
end

const __parsec_diag_band_to_rect_read_subdiag_parsec_assignment_t = __parsec_diag_band_to_rect_read_subdiag_assignment_s

struct __parsec_diag_band_to_rect_read_subdiag_data_s
    _f_A::parsec_data_pair_t
    unused::NTuple{19, parsec_data_pair_t}
end

const __parsec_diag_band_to_rect_read_subdiag_data_t = __parsec_diag_band_to_rect_read_subdiag_data_s

struct __parsec_diag_band_to_rect_read_subdiag_task_s
    super::parsec_list_item_t
    mempool_owner::Ptr{parsec_thread_mempool_t}
    taskpool::Ptr{parsec_taskpool_t}
    task_class::Ptr{parsec_task_class_t}
    priority::Int32
    status::UInt8
    chore_mask::UInt8
    selected_chore::Int16
    pinned_input_mask::UInt32
    selected_device::Ptr{parsec_device_module_t}
    load::UInt64
    repo_entry::Ptr{data_repo_entry_s}
    locals::__parsec_diag_band_to_rect_read_subdiag_assignment_s
    data::__parsec_diag_band_to_rect_read_subdiag_data_s
end

const __parsec_diag_band_to_rect_read_subdiag_task_t = __parsec_diag_band_to_rect_read_subdiag_task_s

struct __parsec_diag_band_to_rect_read_diag_assignment_s
    k::parsec_assignment_t
    reserved::NTuple{19, parsec_assignment_t}
end

const __parsec_diag_band_to_rect_read_diag_parsec_assignment_t = __parsec_diag_band_to_rect_read_diag_assignment_s

struct __parsec_diag_band_to_rect_read_diag_data_s
    _f_A::parsec_data_pair_t
    unused::NTuple{19, parsec_data_pair_t}
end

const __parsec_diag_band_to_rect_read_diag_data_t = __parsec_diag_band_to_rect_read_diag_data_s

struct __parsec_diag_band_to_rect_read_diag_task_s
    super::parsec_list_item_t
    mempool_owner::Ptr{parsec_thread_mempool_t}
    taskpool::Ptr{parsec_taskpool_t}
    task_class::Ptr{parsec_task_class_t}
    priority::Int32
    status::UInt8
    chore_mask::UInt8
    selected_chore::Int16
    pinned_input_mask::UInt32
    selected_device::Ptr{parsec_device_module_t}
    load::UInt64
    repo_entry::Ptr{data_repo_entry_s}
    locals::__parsec_diag_band_to_rect_read_diag_assignment_s
    data::__parsec_diag_band_to_rect_read_diag_data_s
end

const __parsec_diag_band_to_rect_read_diag_task_t = __parsec_diag_band_to_rect_read_diag_task_s

struct __parsec_diag_band_to_rect_convert_diag_assignment_s
    k::parsec_assignment_t
    reserved::NTuple{19, parsec_assignment_t}
end

const __parsec_diag_band_to_rect_convert_diag_parsec_assignment_t = __parsec_diag_band_to_rect_convert_diag_assignment_s

struct __parsec_diag_band_to_rect_convert_diag_data_s
    _f_B::parsec_data_pair_t
    _f_D::parsec_data_pair_t
    _f_SD::parsec_data_pair_t
    unused::NTuple{17, parsec_data_pair_t}
end

const __parsec_diag_band_to_rect_convert_diag_data_t = __parsec_diag_band_to_rect_convert_diag_data_s

struct __parsec_diag_band_to_rect_convert_diag_task_s
    super::parsec_list_item_t
    mempool_owner::Ptr{parsec_thread_mempool_t}
    taskpool::Ptr{parsec_taskpool_t}
    task_class::Ptr{parsec_task_class_t}
    priority::Int32
    status::UInt8
    chore_mask::UInt8
    selected_chore::Int16
    pinned_input_mask::UInt32
    selected_device::Ptr{parsec_device_module_t}
    load::UInt64
    repo_entry::Ptr{data_repo_entry_s}
    locals::__parsec_diag_band_to_rect_convert_diag_assignment_s
    data::__parsec_diag_band_to_rect_convert_diag_data_s
end

const __parsec_diag_band_to_rect_convert_diag_task_t = __parsec_diag_band_to_rect_convert_diag_task_s

struct parsec_two_dim_td_table_elem_s
    rank::UInt32
    vpid::Int32
    pos::Int32
    data::Ptr{Cvoid}
end

const parsec_two_dim_td_table_elem_t = parsec_two_dim_td_table_elem_s

struct parsec_two_dim_td_table_s
    nbelem::Cint
    elems::NTuple{1, parsec_two_dim_td_table_elem_t}
end

const parsec_two_dim_td_table_t = parsec_two_dim_td_table_s

struct parsec_matrix_tabular_s
    super::parsec_tiled_matrix_t
    user_table::Cint
    tiles_table::Ptr{parsec_two_dim_td_table_t}
end

const parsec_matrix_tabular_t = parsec_matrix_tabular_s

function parsec_matrix_tabular_init(dc, mtype, nodes, myrank, mb, nb, lm, ln, i, j, m, n, table)
    ccall((:parsec_matrix_tabular_init, libparsec), Cvoid, (Ptr{parsec_matrix_tabular_t}, parsec_matrix_type_t, Cuint, Cuint, Cuint, Cuint, Cuint, Cuint, Cuint, Cuint, Cuint, Cuint, Ptr{parsec_two_dim_td_table_t}), dc, mtype, nodes, myrank, mb, nb, lm, ln, i, j, m, n, table)
end

function parsec_matrix_tabular_destroy(tdc)
    ccall((:parsec_matrix_tabular_destroy, libparsec), Cvoid, (Ptr{parsec_matrix_tabular_t},), tdc)
end

function parsec_matrix_tabular_set_table(dc, table)
    ccall((:parsec_matrix_tabular_set_table, libparsec), Cvoid, (Ptr{parsec_matrix_tabular_t}, Ptr{parsec_two_dim_td_table_t}), dc, table)
end

function parsec_matrix_tabular_set_user_table(dc, table)
    ccall((:parsec_matrix_tabular_set_user_table, libparsec), Cvoid, (Ptr{parsec_matrix_tabular_t}, Ptr{parsec_two_dim_td_table_t}), dc, table)
end

function parsec_matrix_tabular_set_random_table(dc, seed)
    ccall((:parsec_matrix_tabular_set_random_table, libparsec), Cvoid, (Ptr{parsec_matrix_tabular_t}, Cuint), dc, seed)
end

function parsec_matrix_tabular_clone_table_structure(Src, Dst)
    ccall((:parsec_matrix_tabular_clone_table_structure, libparsec), Cvoid, (Ptr{parsec_matrix_tabular_t}, Ptr{parsec_matrix_tabular_t}), Src, Dst)
end

const two_dim_td_table_elem_t = parsec_two_dim_td_table_elem_t

const two_dim_td_table_t = parsec_two_dim_td_table_t

const two_dim_tabular_t = parsec_matrix_tabular_t

function two_dim_tabular_init(dc, mtype, nodes, myrank, mb, nb, lm, ln, i, j, m, n, table)
    ccall((:two_dim_tabular_init, libparsec), Cvoid, (Ptr{parsec_matrix_tabular_t}, parsec_matrix_type_t, Cuint, Cuint, Cuint, Cuint, Cuint, Cuint, Cuint, Cuint, Cuint, Cuint, Ptr{parsec_two_dim_td_table_t}), dc, mtype, nodes, myrank, mb, nb, lm, ln, i, j, m, n, table)
end

function two_dim_tabular_destroy(tdc)
    ccall((:two_dim_tabular_destroy, libparsec), Cvoid, (Ptr{parsec_matrix_tabular_t},), tdc)
end

function two_dim_tabular_set_table(dc, table)
    ccall((:two_dim_tabular_set_table, libparsec), Cvoid, (Ptr{parsec_matrix_tabular_t}, Ptr{parsec_two_dim_td_table_t}), dc, table)
end

function two_dim_tabular_set_user_table(dc, table)
    ccall((:two_dim_tabular_set_user_table, libparsec), Cvoid, (Ptr{parsec_matrix_tabular_t}, Ptr{parsec_two_dim_td_table_t}), dc, table)
end

function two_dim_tabular_set_random_table(dc, seed)
    ccall((:two_dim_tabular_set_random_table, libparsec), Cvoid, (Ptr{parsec_matrix_tabular_t}, Cuint), dc, seed)
end

function two_dim_td_table_clone_table_structure(Src, Dst)
    ccall((:two_dim_td_table_clone_table_structure, libparsec), Cvoid, (Ptr{parsec_matrix_tabular_t}, Ptr{parsec_matrix_tabular_t}), Src, Dst)
end

struct parsec_matrix_sbc_s
    super::parsec_tiled_matrix_t
    mat::Ptr{Cvoid}
    uplo::parsec_matrix_uplo_t
    r::UInt16
    diag_patterns::UInt16
    extended::UInt8
end

const parsec_matrix_sbc_t = parsec_matrix_sbc_s

function parsec_matrix_sbc_init(dc, mtype, myrank, mb, nb, lm, ln, i, j, m, n, nodes, r, uplo)
    ccall((:parsec_matrix_sbc_init, libparsec), Cint, (Ptr{parsec_matrix_sbc_t}, parsec_matrix_type_t, Cint, Cint, Cint, Cint, Cint, Cint, Cint, Cint, Cint, Cint, Cint, parsec_matrix_uplo_t), dc, mtype, myrank, mb, nb, lm, ln, i, j, m, n, nodes, r, uplo)
end

function getsize(index, index_start, index_end, mb, size, dis)
    ccall((:getsize, libparsec), Cint, (Cint, Cint, Cint, Cint, Cint, Cint), index, index_start, index_end, mb, size, dis)
end

function redistribute_distribution_num_cols(dc, size_col)
    ccall((:redistribute_distribution_num_cols, libparsec), Cint, (Ptr{parsec_tiled_matrix_t}, Cint), dc, size_col)
end

function redistribute_pair_num_cols(dcY, dcT, size_col)
    ccall((:redistribute_pair_num_cols, libparsec), Cint, (Ptr{parsec_tiled_matrix_t}, Ptr{parsec_tiled_matrix_t}, Cint), dcY, dcT, size_col)
end

function redistribute_region_is_stored(dc, size_row, size_col, disi, disj)
    ccall((:redistribute_region_is_stored, libparsec), Cint, (Ptr{parsec_tiled_matrix_t}, Cint, Cint, Cint, Cint), dc, size_row, size_col, disi, disj)
end

function CORE_redistribute_dtd(T, Y, mb_Y, nb_Y, m_Y, n_Y, m_Y_start, m_Y_end, n_Y_start, n_Y_end, i_start, i_end, j_start, j_end, mb_T_inner, size_row, size_col, R, i_start_T, j_start_T)
    ccall((:CORE_redistribute_dtd, libparsec), Cvoid, (Ptr{Cdouble}, Ptr{Cdouble}, Cint, Cint, Cint, Cint, Cint, Cint, Cint, Cint, Cint, Cint, Cint, Cint, Cint, Cint, Cint, Cint, Cint, Cint), T, Y, mb_Y, nb_Y, m_Y, n_Y, m_Y_start, m_Y_end, n_Y_start, n_Y_end, i_start, i_end, j_start, j_end, mb_T_inner, size_row, size_col, R, i_start_T, j_start_T)
end

function CORE_redistribute_reshuffle_copy(T, Y, mb, nb, T_LDA, Y_LDA)
    ccall((:CORE_redistribute_reshuffle_copy, libparsec), Cvoid, (Ptr{Cdouble}, Ptr{Cdouble}, Cint, Cint, Cint, Cint), T, Y, mb, nb, T_LDA, Y_LDA)
end

struct subtile_desc_s
    super::parsec_tiled_matrix_t
    mat::Ptr{Cvoid}
    vpid::Cint
end

const subtile_desc_t = subtile_desc_s

function subtile_desc_create(tdesc, mt, nt, mb, nb, i, j, m, n)
    ccall((:subtile_desc_create, libparsec), Ptr{subtile_desc_t}, (Ptr{parsec_tiled_matrix_t}, Cint, Cint, Cint, Cint, Cint, Cint, Cint, Cint), tdesc, mt, nt, mb, nb, i, j, m, n)
end

struct parsec_matrix_sym_block_cyclic_band_s
    super::parsec_tiled_matrix_t
    band::parsec_matrix_block_cyclic_t
    off_band::parsec_matrix_sym_block_cyclic_t
    band_size::Cuint
end

const parsec_matrix_sym_block_cyclic_band_t = parsec_matrix_sym_block_cyclic_band_s

function parsec_matrix_sym_block_cyclic_band_init(desc, nodes, myrank, band_size)
    ccall((:parsec_matrix_sym_block_cyclic_band_init, libparsec), Cvoid, (Ptr{parsec_matrix_sym_block_cyclic_band_t}, Cint, Cint, Cint), desc, nodes, myrank, band_size)
end

const sym_two_dim_block_cyclic_band_t = parsec_matrix_sym_block_cyclic_band_t

function sym_two_dim_block_cyclic_band_init(desc, nodes, myrank, band_size)
    ccall((:sym_two_dim_block_cyclic_band_init, libparsec), Cvoid, (Ptr{parsec_matrix_sym_block_cyclic_band_t}, Cint, Cint, Cint), desc, nodes, myrank, band_size)
end

struct parsec_matrix_block_cyclic_band_s
    super::parsec_tiled_matrix_t
    band::parsec_matrix_block_cyclic_t
    off_band::parsec_matrix_block_cyclic_t
    band_size::Cuint
end

const parsec_matrix_block_cyclic_band_t = parsec_matrix_block_cyclic_band_s

function parsec_matrix_block_cyclic_band_init(desc, nodes, myrank, band_size)
    ccall((:parsec_matrix_block_cyclic_band_init, libparsec), Cvoid, (Ptr{parsec_matrix_block_cyclic_band_t}, Cint, Cint, Cint), desc, nodes, myrank, band_size)
end

const two_dim_block_cyclic_band_t = parsec_matrix_block_cyclic_band_t

function two_dim_block_cyclic_band_init(desc, nodes, myrank, band_size)
    ccall((:two_dim_block_cyclic_band_init, libparsec), Cvoid, (Ptr{parsec_matrix_block_cyclic_band_t}, Cint, Cint, Cint), desc, nodes, myrank, band_size)
end

@cenum parsec_vector_two_dim_cyclic_distrib_t::UInt32 begin
    PARSEC_VECTOR_DISTRIB_ROW = 0
    PARSEC_VECTOR_DISTRIB_COL = 1
    PARSEC_VECTOR_DISTRIB_DIAG = 2
end

struct parsec_vector_two_dim_cyclic_t_s
    super::parsec_tiled_matrix_t
    grid::parsec_grid_2Dcyclic_t
    distrib::parsec_vector_two_dim_cyclic_distrib_t
    lcm::Cint
    mat::Ptr{Cvoid}
end

const parsec_vector_two_dim_cyclic_t = parsec_vector_two_dim_cyclic_t_s

function parsec_vector_two_dim_cyclic_init(vdesc, mtype, distrib, myrank, mb, lm, i, m, P, Q)
    ccall((:parsec_vector_two_dim_cyclic_init, libparsec), Cvoid, (Ptr{parsec_vector_two_dim_cyclic_t}, parsec_matrix_type_t, parsec_vector_two_dim_cyclic_distrib_t, Cint, Cint, Cint, Cint, Cint, Cint, Cint), vdesc, mtype, distrib, myrank, mb, lm, i, m, P, Q)
end

@cenum vector_distrib::UInt32 begin
    matrix_VectorRow = 0
    matrix_VectorCol = 1
    matrix_VectorDiag = 2
end

const vector_distrib_t = vector_distrib

const vector_two_dim_cyclic_t = parsec_vector_two_dim_cyclic_t

function vector_two_dim_cyclic_init(vdesc, mtype, distrib, myrank, mb, lm, i, m, P, Q)
    ccall((:vector_two_dim_cyclic_init, libparsec), Cvoid, (Ptr{parsec_vector_two_dim_cyclic_t}, parsec_matrix_type_t, parsec_vector_two_dim_cyclic_distrib_t, Cint, Cint, Cint, Cint, Cint, Cint, Cint), vdesc, mtype, distrib, myrank, mb, lm, i, m, P, Q)
end

# typedef int ( * parsec_datatype_module_size_fn_t ) ( parsec_datatype_t type , int * size )
const parsec_datatype_module_size_fn_t = Ptr{Cvoid}

# typedef int ( * parsec_datatype_module_extent_fn_t ) ( parsec_datatype_t type , ptrdiff_t * lb , ptrdiff_t * extent )
const parsec_datatype_module_extent_fn_t = Ptr{Cvoid}

# typedef int ( * parsec_datatype_module_free_fn_t ) ( parsec_datatype_t * type )
const parsec_datatype_module_free_fn_t = Ptr{Cvoid}

# typedef int ( * parsec_datatype_module_create_contiguous_fn_t ) ( int count , parsec_datatype_t oldtype , parsec_datatype_t * newtype )
const parsec_datatype_module_create_contiguous_fn_t = Ptr{Cvoid}

# typedef int ( * parsec_datatype_module_create_vector_fn_t ) ( int count , int blocklength , int stride , parsec_datatype_t oldtype , parsec_datatype_t * newtype )
const parsec_datatype_module_create_vector_fn_t = Ptr{Cvoid}

# typedef int ( * parsec_datatype_module_create_hvector_fn_t ) ( int count , int blocklength , ptrdiff_t stride , parsec_datatype_t oldtype , parsec_datatype_t * newtype )
const parsec_datatype_module_create_hvector_fn_t = Ptr{Cvoid}

# typedef int ( * parsec_datatype_module_create_indexed_fn_t ) ( int count , const int array_of_blocklengths [ ] , const int array_of_displacements [ ] , parsec_datatype_t oldtype , parsec_datatype_t * newtype )
const parsec_datatype_module_create_indexed_fn_t = Ptr{Cvoid}

# typedef int ( * parsec_datatype_module_create_indexed_block_fn_t ) ( int count , int blocklength , const int array_of_displacements [ ] , parsec_datatype_t oldtype , parsec_datatype_t * newtype )
const parsec_datatype_module_create_indexed_block_fn_t = Ptr{Cvoid}

# typedef int ( * parsec_datatype_module_create_struct_fn_t ) ( int count , const int array_of_blocklengths [ ] , const ptrdiff_t array_of_displacements [ ] , const parsec_datatype_t array_of_types [ ] , parsec_datatype_t * newtype )
const parsec_datatype_module_create_struct_fn_t = Ptr{Cvoid}

# typedef int ( * parsec_datatype_module_create_resized_fn_t ) ( parsec_datatype_t oldtype , ptrdiff_t lb , ptrdiff_t extent , parsec_datatype_t * newtype )
const parsec_datatype_module_create_resized_fn_t = Ptr{Cvoid}

# typedef int ( * parsec_datatype_module_contiguous_fn_t ) ( parsec_datatype_t type )
const parsec_datatype_module_contiguous_fn_t = Ptr{Cvoid}

# typedef int ( * parsec_datatype_module_contiguous_in_order_fn_t ) ( parsec_datatype_t type )
const parsec_datatype_module_contiguous_in_order_fn_t = Ptr{Cvoid}

struct parsec_datatype_module_s
    size::parsec_datatype_module_size_fn_t
    extent::parsec_datatype_module_extent_fn_t
    free::parsec_datatype_module_free_fn_t
    create_contiguous::parsec_datatype_module_create_contiguous_fn_t
    create_vector::parsec_datatype_module_create_vector_fn_t
    create_hvector::parsec_datatype_module_create_hvector_fn_t
    create_indexed::parsec_datatype_module_create_indexed_fn_t
    create_indexed_block::parsec_datatype_module_create_indexed_block_fn_t
    create_struct::parsec_datatype_module_create_struct_fn_t
    create_resized::parsec_datatype_module_create_resized_fn_t
    contiguous::parsec_datatype_module_contiguous_fn_t
    contiguous_in_order::parsec_datatype_module_contiguous_in_order_fn_t
end

const parsec_datatype_module_t = parsec_datatype_module_s

function parsec_datatype_module_install(_module)
    ccall((:parsec_datatype_module_install, libparsec), Cint, (Ptr{parsec_datatype_module_t},), _module)
end

function parsec_datatype_module_uninstall()
    ccall((:parsec_datatype_module_uninstall, libparsec), Cint, ())
end

struct parsec_profiling_shmem_s
    nb_xml_pages::Cint
    nb_node_pages::Cint
    nb_vp_pages::Cint
    nb_eu_pages::Cint
    nb_vp::Cint
    nb_eu::Cint
    first_node::Cint
    first_vp::Cint
    first_eu::Cint
    xml_sz::Csize_t
    header::Ptr{Cchar}
    shm_fd::Cint
    shmem_name::Ptr{Cchar}
    buffer::Ptr{Cvoid}
    nb_pages::Cint
end

const parsec_profiling_shmem_t = parsec_profiling_shmem_s

@cenum parsec_profiling_datatype_t::UInt32 begin
    PROPERTIES_INT32 = 0
    PROPERTIES_INT64 = 1
    PROPERTIES_FLOAT = 2
    PROPERTIES_DOUBLE = 3
    PROPERTIES_ULONGLONG = 4
    PROPERTIES_QUAD = 5
    PROPERTIES_UNKNOWN = 6
end

struct var"##Ctag#590"
    data::NTuple{8, UInt8}
end

function Base.getproperty(x::Ptr{var"##Ctag#590"}, f::Symbol)
    f === :inline_func_int32 && return Ptr{parsec_expr_op_int32_inline_func_t}(x + 0)
    f === :inline_func_int64 && return Ptr{parsec_expr_op_int64_inline_func_t}(x + 0)
    f === :inline_func_float && return Ptr{parsec_expr_op_float_inline_func_t}(x + 0)
    f === :inline_func_double && return Ptr{parsec_expr_op_double_inline_func_t}(x + 0)
    return getfield(x, f)
end

function Base.getproperty(x::var"##Ctag#590", f::Symbol)
    r = Ref{var"##Ctag#590"}(x)
    ptr = Base.unsafe_convert(Ptr{var"##Ctag#590"}, r)
    fptr = getproperty(ptr, f)
    GC.@preserve r unsafe_load(fptr)
end

function Base.setproperty!(x::Ptr{var"##Ctag#590"}, f::Symbol, v)
    unsafe_store!(getproperty(x, f), v)
end

function Base.propertynames(x::var"##Ctag#590", private::Bool = false)
    (:inline_func_int32, :inline_func_int64, :inline_func_float, :inline_func_double, if private
            fieldnames(typeof(x))
        else
            ()
        end...)
end

struct parsec_property_function_s
    data::NTuple{24, UInt8}
end

function Base.getproperty(x::Ptr{parsec_property_function_s}, f::Symbol)
    f === :offset && return Ptr{Csize_t}(x + 0)
    f === :type && return Ptr{parsec_profiling_datatype_t}(x + 8)
    f === :func && return Ptr{var"##Ctag#590"}(x + 16)
    return getfield(x, f)
end

function Base.getproperty(x::parsec_property_function_s, f::Symbol)
    r = Ref{parsec_property_function_s}(x)
    ptr = Base.unsafe_convert(Ptr{parsec_property_function_s}, r)
    fptr = getproperty(ptr, f)
    GC.@preserve r unsafe_load(fptr)
end

function Base.setproperty!(x::Ptr{parsec_property_function_s}, f::Symbol, v)
    unsafe_store!(getproperty(x, f), v)
end

function Base.propertynames(x::parsec_property_function_s, private::Bool = false)
    (:offset, :type, :func, if private
            fieldnames(typeof(x))
        else
            ()
        end...)
end

const parsec_property_function_t = parsec_property_function_s

@cenum parsec_profiling_index_t::Int32 begin
    PROFILING_UNINITIALIZED = -1
    PROFILING_PER_NODE = 0
    PROFILING_PER_VP = 1
    PROFILING_PER_EU = 2
    PROFILING_MAX_IDX = 3
end

struct parsec_profiling_property_s
    data::NTuple{72, UInt8}
end

function Base.getproperty(x::Ptr{parsec_profiling_property_s}, f::Symbol)
    f === :super && return Ptr{parsec_hash_table_item_t}(x + 0)
    f === :type && return Ptr{parsec_profiling_index_t}(x + 24)
    f === :accumulate && return Ptr{Cint}(x + 28)
    f === :event && return Ptr{PARSEC_PINS_FLAG}(x + 32)
    f === :freq && return Ptr{Cint}(x + 36)
    f === :counter && return Ptr{Cint}(x + 40)
    f === :state && return Ptr{Cint}(x + 44)
    f === :func && return Ptr{parsec_property_function_t}(x + 48)
    return getfield(x, f)
end

function Base.getproperty(x::parsec_profiling_property_s, f::Symbol)
    r = Ref{parsec_profiling_property_s}(x)
    ptr = Base.unsafe_convert(Ptr{parsec_profiling_property_s}, r)
    fptr = getproperty(ptr, f)
    GC.@preserve r unsafe_load(fptr)
end

function Base.setproperty!(x::Ptr{parsec_profiling_property_s}, f::Symbol, v)
    unsafe_store!(getproperty(x, f), v)
end

function Base.propertynames(x::parsec_profiling_property_s, private::Bool = false)
    (:super, :type, :accumulate, :event, :freq, :counter, :state, :func, if private
            fieldnames(typeof(x))
        else
            ()
        end...)
end

const parsec_profiling_property_t = parsec_profiling_property_s

struct parsec_profiling_task_class_s
    super::parsec_hash_table_item_t
    properties::parsec_hash_table_t
end

const parsec_profiling_task_class_t = parsec_profiling_task_class_s

struct parsec_profiling_namespace_s
    super::parsec_hash_table_item_t
    task_classes::parsec_hash_table_t
end

const parsec_profiling_namespace_t = parsec_profiling_namespace_s

# typedef parsec_hash_table_item_t * ( * create_bucket_fn ) ( char * )
const create_bucket_fn = Ptr{Cvoid}

struct parsec_profiling_node_s
    parent::Ptr{Cvoid} # parent::Ptr{parsec_profiling_node_t}
    left::Ptr{Cvoid} # left::Ptr{parsec_profiling_node_t}
    right::Ptr{Cvoid} # right::Ptr{parsec_profiling_node_t}
    next_sibling::Ptr{Cvoid} # next_sibling::Ptr{parsec_profiling_node_t}
    depth::Cint
    wildcard::Cint
    str::Ptr{Cchar}
    bucket::Ptr{parsec_hash_table_item_t}
    ht::Ptr{parsec_hash_table_t}
    new_bucket::create_bucket_fn
end

function Base.getproperty(x::parsec_profiling_node_s, f::Symbol)
    f === :parent && return Ptr{parsec_profiling_node_t}(getfield(x, f))
    f === :left && return Ptr{parsec_profiling_node_t}(getfield(x, f))
    f === :right && return Ptr{parsec_profiling_node_t}(getfield(x, f))
    f === :next_sibling && return Ptr{parsec_profiling_node_t}(getfield(x, f))
    return getfield(x, f)
end

const parsec_profiling_node_t = parsec_profiling_node_s

struct parsec_profiling_tree_s
    root::Ptr{parsec_profiling_node_t}
    depth::Cint
    first_nodes::Ptr{Ptr{parsec_profiling_node_t}}
end

const parsec_profiling_tree_t = parsec_profiling_tree_s

struct parsec_profiling_dictionary_s
    properties::parsec_hash_table_t
    version::Cint
    running::Cint
    context::Ptr{parsec_context_t}
    tree::Ptr{parsec_profiling_tree_t}
    shmem::Ptr{parsec_profiling_shmem_t}
end

const parsec_profiling_dictionary_t = parsec_profiling_dictionary_s

function parsec_profiling_dictionary_init(master_context, num_modules, modules)
    ccall((:parsec_profiling_dictionary_init, libparsec), Cint, (Ptr{parsec_context_t}, Cint, Ptr{Ptr{parsec_pins_module_t}}), master_context, num_modules, modules)
end

function parsec_profiling_dictionary_free()
    ccall((:parsec_profiling_dictionary_free, libparsec), Cint, ())
end

function parsec_profiling_find_profiling_task_class(ns_name, tc_name)
    ccall((:parsec_profiling_find_profiling_task_class, libparsec), Ptr{parsec_profiling_task_class_t}, (Ptr{Cchar}, Ptr{Cchar}), ns_name, tc_name)
end

function parsec_profiling_find_property(tc, pr)
    ccall((:parsec_profiling_find_property, libparsec), Ptr{parsec_profiling_property_t}, (Ptr{parsec_profiling_task_class_t}, Ptr{Cchar}), tc, pr)
end

function parsec_profiling_add_taskpool_properties(h)
    ccall((:parsec_profiling_add_taskpool_properties, libparsec), Cint, (Ptr{parsec_taskpool_t},), h)
end

function parsec_profiling_register_property(func, namespace, task_class, property, who, accumulative)
    ccall((:parsec_profiling_register_property, libparsec), Cint, (Ptr{parsec_property_function_t}, Ptr{Cchar}, Ptr{Cchar}, Ptr{Cchar}, parsec_profiling_index_t, Cint), func, namespace, task_class, property, who, accumulative)
end

function parsec_profiling_evaluate_property(item, cb_data)
    ccall((:parsec_profiling_evaluate_property, libparsec), Cvoid, (Ptr{Cvoid}, Ptr{Cvoid}), item, cb_data)
end

# typedef void ( * parsec_hbbuffer_parent_push_fct_t ) ( void * store , parsec_list_item_t * elt , int32_t distance )
const parsec_hbbuffer_parent_push_fct_t = Ptr{Cvoid}

struct parsec_hbbuffer_s
    size::Csize_t
    ideal_fill::Csize_t
    assoc_core_num::Cuint
    parent_store::Ptr{Cvoid}
    parent_push_fct::parsec_hbbuffer_parent_push_fct_t
    items::NTuple{1, Ptr{parsec_list_item_t}}
end

const parsec_hbbuffer_t = parsec_hbbuffer_s

function parsec_hbbuffer_new(size, ideal_fill, parent_push_fct, parent_store)
    ccall((:parsec_hbbuffer_new, libparsec), Ptr{parsec_hbbuffer_t}, (Csize_t, Csize_t, parsec_hbbuffer_parent_push_fct_t, Ptr{Cvoid}), size, ideal_fill, parent_push_fct, parent_store)
end

function parsec_hbbuffer_destruct(b)
    ccall((:parsec_hbbuffer_destruct, libparsec), Cvoid, (Ptr{parsec_hbbuffer_t},), b)
end

function parsec_hbbuffer_push_all(b, elt, distance)
    ccall((:parsec_hbbuffer_push_all, libparsec), Cvoid, (Ptr{parsec_hbbuffer_t}, Ptr{parsec_list_item_t}, Int32), b, elt, distance)
end

function parsec_hbbuffer_push_all_by_priority(b, list, distance)
    ccall((:parsec_hbbuffer_push_all_by_priority, libparsec), Cvoid, (Ptr{parsec_hbbuffer_t}, Ptr{parsec_list_item_t}, Int32), b, list, distance)
end

function parsec_hbbuffer_is_empty(b)
    ccall((:parsec_hbbuffer_is_empty, libparsec), Cint, (Ptr{parsec_hbbuffer_t},), b)
end

function parsec_hbbuffer_pop_best(b, priority_offset)
    ccall((:parsec_hbbuffer_pop_best, libparsec), Ptr{parsec_list_item_t}, (Ptr{parsec_hbbuffer_t}, off_t), b, priority_offset)
end

function parsec_hbbuffer_approx_occupency(b)
    ccall((:parsec_hbbuffer_approx_occupency, libparsec), Clonglong, (Ptr{parsec_hbbuffer_t},), b)
end

struct parsec_obj_freelist_s
    super::parsec_obj_allocator_t
    lifo::Ptr{parsec_lifo_t}
    elt_size::Csize_t
    nb_elt::Int32
end

const parsec_obj_freelist_t = parsec_obj_freelist_s

function parsec_obj_freelist_construct(freelist, elt_size)
    ccall((:parsec_obj_freelist_construct, libparsec), Cint, (Ptr{parsec_obj_freelist_t}, Csize_t), freelist, elt_size)
end

struct parsec_dtd_task_param_s
    arg_size::Cint
    op_type::parsec_dtd_op_t
    pointer_to_tile::Ptr{Cvoid}
end

const parsec_dtd_task_param_t = parsec_dtd_task_param_s

struct parsec_dtd_dep_info_s
    flow_index::UInt8
    task::Ptr{parsec_dtd_task_t}
end

const parsec_dtd_dep_info_t = parsec_dtd_dep_info_s

struct parsec_dtd_flow_info_s
    arena_index::Int16
    op_type::Cint
    flags::Cint
    tile::Ptr{parsec_dtd_tile_t}
end

const parsec_dtd_flow_info_t = parsec_dtd_flow_info_s

struct parsec_dtd_task_flow_s
    parent::parsec_dtd_dep_info_t
    desc::parsec_dtd_dep_info_t
    flow::parsec_dtd_flow_info_t
    rank_sent_to::Ptr{UInt32}
end

const parsec_dtd_task_flow_t = parsec_dtd_task_flow_s

function parsec_barrier_init(barrier, pthread_mutex_attr, count)
    ccall((:parsec_barrier_init, libparsec), Cint, (Ptr{parsec_barrier_t}, Ptr{Cvoid}, Cuint), barrier, pthread_mutex_attr, count)
end

function parsec_barrier_wait(barrier)
    ccall((:parsec_barrier_wait, libparsec), Cint, (Ptr{parsec_barrier_t},), barrier)
end

function parsec_barrier_destroy(barrier)
    ccall((:parsec_barrier_destroy, libparsec), Cint, (Ptr{parsec_barrier_t},), barrier)
end

struct parsec_heap_s
    top::Ptr{parsec_list_item_t}
    size::Csize_t
    comp_offset::Csize_t
    seq_offset::Csize_t
    next_seq::UInt64
end

const parsec_binheap_t = parsec_heap_s

function parsec_heap_init(heap, comp_offset, seq_offset)
    ccall((:parsec_heap_init, libparsec), Cvoid, (Ptr{parsec_binheap_t}, Csize_t, Csize_t), heap, comp_offset, seq_offset)
end

function parsec_heap_fini(heap)
    ccall((:parsec_heap_fini, libparsec), Cvoid, (Ptr{parsec_binheap_t},), heap)
end

function parsec_heap_is_empty(heap)
    ccall((:parsec_heap_is_empty, libparsec), Cint, (Ptr{parsec_binheap_t},), heap)
end

function parsec_heap_size(heap)
    ccall((:parsec_heap_size, libparsec), Csize_t, (Ptr{parsec_binheap_t},), heap)
end

function parsec_heap_peek(heap)
    ccall((:parsec_heap_peek, libparsec), Ptr{parsec_list_item_t}, (Ptr{parsec_binheap_t},), heap)
end

function parsec_heap_push(heap, item)
    ccall((:parsec_heap_push, libparsec), Cint, (Ptr{parsec_binheap_t}, Ptr{parsec_list_item_t}), heap, item)
end

function parsec_heap_pop(heap)
    ccall((:parsec_heap_pop, libparsec), Ptr{parsec_list_item_t}, (Ptr{parsec_binheap_t},), heap)
end

function parsec_heap_push_chain(heap, chain)
    ccall((:parsec_heap_push_chain, libparsec), Cint, (Ptr{parsec_binheap_t}, Ptr{parsec_list_item_t}), heap, chain)
end

function parsec_obj_freelist_destruct(freelist)
    ccall((:parsec_obj_freelist_destruct, libparsec), Int32, (Ptr{parsec_obj_freelist_t},), freelist)
end

# typedef int ( * parsec_complete_stage_function_t ) ( parsec_device_gpu_module_t * gpu_device , parsec_gpu_task_t * * gpu_task , parsec_gpu_exec_stream_t * gpu_stream )
const parsec_complete_stage_function_t = Ptr{Cvoid}

# typedef int ( parsec_stage_in_function_t ) ( parsec_gpu_task_t * gtask , uint32_t flow_mask , parsec_gpu_exec_stream_t * gpu_stream )
const parsec_stage_in_function_t = Cvoid

# typedef int ( parsec_stage_out_function_t ) ( parsec_gpu_task_t * gtask , uint32_t flow_mask , parsec_gpu_exec_stream_t * gpu_stream )
const parsec_stage_out_function_t = Cvoid

struct parsec_gpu_task_s
    data::NTuple{152, UInt8}
end

function Base.getproperty(x::Ptr{parsec_gpu_task_s}, f::Symbol)
    f === :list_item && return Ptr{parsec_list_item_t}(x + 0)
    f === :priority && return Ptr{Int32}(x + 48)
    f === :heap_seq && return Ptr{UInt64}(x + 56)
    f === :task_type && return Ptr{UInt16}(x + 64)
    f === :pushout && return Ptr{UInt32}(x + 68)
    f === :data_out_readers && return Ptr{UInt32}(x + 72)
    f === :data_out_writers && return Ptr{UInt32}(x + 76)
    f === :last_status && return Ptr{Int32}(x + 80)
    f === :again_count && return Ptr{Int32}(x + 84)
    f === :submit && return Ptr{parsec_advance_task_function_t}(x + 88)
    f === :complete_stage && return Ptr{parsec_complete_stage_function_t}(x + 96)
    f === :stage_in && return Ptr{Ptr{parsec_stage_in_function_t}}(x + 104)
    f === :stage_out && return Ptr{Ptr{parsec_stage_out_function_t}}(x + 112)
    f === :ec && return Ptr{Ptr{parsec_task_t}}(x + 120)
    f === :last_data_check_epoch && return Ptr{UInt64}(x + 128)
    f === :nb_flows && return Ptr{UInt32}(x + 136)
    f === :flow_info && return Ptr{Ptr{parsec_gpu_flow_info_t}}(x + 144)
    f === :copy && return Ptr{Ptr{parsec_data_copy_t}}(x + 120)
    return getfield(x, f)
end

function Base.getproperty(x::parsec_gpu_task_s, f::Symbol)
    r = Ref{parsec_gpu_task_s}(x)
    ptr = Base.unsafe_convert(Ptr{parsec_gpu_task_s}, r)
    fptr = getproperty(ptr, f)
    GC.@preserve r unsafe_load(fptr)
end

function Base.setproperty!(x::Ptr{parsec_gpu_task_s}, f::Symbol, v)
    unsafe_store!(getproperty(x, f), v)
end

function Base.propertynames(x::parsec_gpu_task_s, private::Bool = false)
    (:list_item, :priority, :heap_seq, :task_type, :pushout, :data_out_readers, :data_out_writers, :last_status, :again_count, :submit, :complete_stage, :stage_in, :stage_out, :ec, :last_data_check_epoch, :nb_flows, :flow_info, :copy, if private
            fieldnames(typeof(x))
        else
            ()
        end...)
end

const parsec_gpu_task_t = parsec_gpu_task_s

struct parsec_gpu_workspace_s
    workspace::NTuple{2, Ptr{Cvoid}}
    stack_head::Cint
    total_workspace::Cint
end

const parsec_gpu_workspace_t = parsec_gpu_workspace_s

struct parsec_gpu_exec_stream_s
    tasks::Ptr{Ptr{parsec_gpu_task_s}}
    name::Ptr{Cchar}
    max_events::Int32
    executed::Int32
    start::Int32
    _end::Int32
    fifo_pending::Ptr{parsec_list_t}
    fifo_batch::Ptr{parsec_list_t}
    workspace::Ptr{parsec_gpu_workspace_t}
    infos::parsec_info_object_array_t
end

const parsec_gpu_exec_stream_t = parsec_gpu_exec_stream_s

# typedef int ( * parsec_device_set_device_fn_t ) ( struct parsec_device_gpu_module_s * gpu )
const parsec_device_set_device_fn_t = Ptr{Cvoid}

# typedef int ( * parsec_device_memcpy_async_fn_t ) ( struct parsec_device_gpu_module_s * gpu , struct parsec_gpu_exec_stream_s * gpu_stream , void * dest , void * source , size_t bytes , parsec_device_transfer_direction_t direction )
const parsec_device_memcpy_async_fn_t = Ptr{Cvoid}

# typedef int ( * parsec_device_memcpy_multi_async_fn_t ) ( struct parsec_device_gpu_module_s * gpu , struct parsec_gpu_exec_stream_s * gpu_stream , void * * dsts , void * * srcs , size_t * sizes , parsec_device_transfer_direction_t * directions , int nb_items )
const parsec_device_memcpy_multi_async_fn_t = Ptr{Cvoid}

# typedef int ( * parsec_device_event_query_fn_t ) ( struct parsec_device_gpu_module_s * gpu , struct parsec_gpu_exec_stream_s * gpu_stream , int32_t event_idx )
const parsec_device_event_query_fn_t = Ptr{Cvoid}

# typedef int ( * parsec_device_event_record_fn_t ) ( struct parsec_device_gpu_module_s * gpu , struct parsec_gpu_exec_stream_s * gpu_stream , int32_t event_idx )
const parsec_device_event_record_fn_t = Ptr{Cvoid}

# typedef int ( * parsec_device_memory_info_fn_t ) ( struct parsec_device_gpu_module_s * gpu , size_t * free_mem , size_t * total_mem )
const parsec_device_memory_info_fn_t = Ptr{Cvoid}

# typedef int ( * parsec_device_memory_allocate_fn_t ) ( struct parsec_device_gpu_module_s * gpu , size_t bytes , void * * addr )
const parsec_device_memory_allocate_fn_t = Ptr{Cvoid}

# typedef int ( * parsec_device_memory_free_fn_t ) ( struct parsec_device_gpu_module_s * gpu , void * addr )
const parsec_device_memory_free_fn_t = Ptr{Cvoid}

# typedef void * ( * parsec_device_find_incarnation_fn_t ) ( parsec_device_gpu_module_t * gpu_device , const char * fname )
const parsec_device_find_incarnation_fn_t = Ptr{Cvoid}

struct segment
    super::parsec_list_item_t
    status::Cint
    nb_units::Cint
    nb_prev::Cint
end

const segment_t = segment

@cenum parsec_rbtree_color_e::UInt32 begin
    PARSEC_RBTREE_RED = 0
    PARSEC_RBTREE_BLACK = 1
end

struct parsec_rbtree_node_t
    super::parsec_list_item_t
    color::parsec_rbtree_color_e
    parent::Ptr{parsec_rbtree_node_t}
end

struct parsec_rbtree_t
    nil_element::parsec_rbtree_node_t
    root::Ptr{parsec_rbtree_node_t}
    nil::Ptr{parsec_rbtree_node_t}
    comp_offset::Csize_t
end

struct zone_malloc_s
    data::NTuple{176, UInt8}
end

function Base.getproperty(x::Ptr{zone_malloc_s}, f::Symbol)
    f === :base && return Ptr{Ptr{Cchar}}(x + 0)
    f === :segments && return Ptr{Ptr{segment_t}}(x + 8)
    f === :unit_size && return Ptr{Csize_t}(x + 16)
    f === :max_segment && return Ptr{Cint}(x + 24)
    f === :next_tid && return Ptr{Cint}(x + 28)
    f === :lock && return Ptr{parsec_atomic_lock_t}(x + 32)
    f === :rbtree && return Ptr{parsec_rbtree_t}(x + 40)
    f === :rbtree_free_list && return Ptr{parsec_lifo_t}(x + 128)
    return getfield(x, f)
end

function Base.getproperty(x::zone_malloc_s, f::Symbol)
    r = Ref{zone_malloc_s}(x)
    ptr = Base.unsafe_convert(Ptr{zone_malloc_s}, r)
    fptr = getproperty(ptr, f)
    GC.@preserve r unsafe_load(fptr)
end

function Base.setproperty!(x::Ptr{zone_malloc_s}, f::Symbol, v)
    unsafe_store!(getproperty(x, f), v)
end

function Base.propertynames(x::zone_malloc_s, private::Bool = false)
    (:base, :segments, :unit_size, :max_segment, :next_tid, :lock, :rbtree, :rbtree_free_list, if private
            fieldnames(typeof(x))
        else
            ()
        end...)
end

struct parsec_device_gpu_module_s
    data::NTuple{848, UInt8}
end

function Base.getproperty(x::Ptr{parsec_device_gpu_module_s}, f::Symbol)
    f === :super && return Ptr{parsec_device_module_t}(x + 0)
    f === :set_device && return Ptr{parsec_device_set_device_fn_t}(x + 352)
    f === :memcpy_async && return Ptr{parsec_device_memcpy_async_fn_t}(x + 360)
    f === :memcpy_multi_async && return Ptr{parsec_device_memcpy_multi_async_fn_t}(x + 368)
    f === :event_query && return Ptr{parsec_device_event_query_fn_t}(x + 376)
    f === :event_record && return Ptr{parsec_device_event_record_fn_t}(x + 384)
    f === :memory_info && return Ptr{parsec_device_memory_info_fn_t}(x + 392)
    f === :memory_allocate && return Ptr{parsec_device_memory_allocate_fn_t}(x + 400)
    f === :memory_free && return Ptr{parsec_device_memory_free_fn_t}(x + 408)
    f === :find_incarnation && return Ptr{parsec_device_find_incarnation_fn_t}(x + 416)
    f === :max_exec_streams && return Ptr{UInt8}(x + 424)
    f === :num_exec_streams && return Ptr{UInt8}(x + 425)
    f === :peer_access_mask && return Ptr{Int16}(x + 426)
    f === :mutex && return Ptr{Int32}(x + 428)
    f === :data_avail_epoch && return Ptr{UInt64}(x + 432)
    f === :gpu_mem_lru && return Ptr{parsec_list_t}(x + 440)
    f === :gpu_mem_owned_lru && return Ptr{parsec_list_t}(x + 520)
    f === :starved_tasks && return Ptr{parsec_list_t}(x + 600)
    f === :pending && return Ptr{parsec_lifo_t}(x + 688)
    f === :pending_heap && return Ptr{parsec_binheap_t}(x + 736)
    f === :memory && return Ptr{Ptr{zone_malloc_s}}(x + 776)
    f === :data_copy_freelist && return Ptr{parsec_obj_freelist_t}(x + 784)
    f === :exec_stream && return Ptr{Ptr{Ptr{parsec_gpu_exec_stream_t}}}(x + 824)
    f === :mem_block_size && return Ptr{Csize_t}(x + 832)
    f === :mem_nb_blocks && return Ptr{Int64}(x + 840)
    return getfield(x, f)
end

function Base.getproperty(x::parsec_device_gpu_module_s, f::Symbol)
    r = Ref{parsec_device_gpu_module_s}(x)
    ptr = Base.unsafe_convert(Ptr{parsec_device_gpu_module_s}, r)
    fptr = getproperty(ptr, f)
    GC.@preserve r unsafe_load(fptr)
end

function Base.setproperty!(x::Ptr{parsec_device_gpu_module_s}, f::Symbol, v)
    unsafe_store!(getproperty(x, f), v)
end

function Base.propertynames(x::parsec_device_gpu_module_s, private::Bool = false)
    (:super, :set_device, :memcpy_async, :memcpy_multi_async, :event_query, :event_record, :memory_info, :memory_allocate, :memory_free, :find_incarnation, :max_exec_streams, :num_exec_streams, :peer_access_mask, :mutex, :data_avail_epoch, :gpu_mem_lru, :gpu_mem_owned_lru, :starved_tasks, :pending, :pending_heap, :memory, :data_copy_freelist, :exec_stream, :mem_block_size, :mem_nb_blocks, if private
            fieldnames(typeof(x))
        else
            ()
        end...)
end

const parsec_device_gpu_module_t = parsec_device_gpu_module_s

@cenum parsec_gpu_task_batch_action_e::UInt32 begin
    PARSEC_GPU_TASK_BATCH_ACCEPT = 0
    PARSEC_GPU_TASK_BATCH_REJECT = 1
    PARSEC_GPU_TASK_BATCH_STOP = 2
end

const parsec_gpu_task_batch_action_t = parsec_gpu_task_batch_action_e

# typedef int ( * parsec_gpu_task_batch_cb_t ) ( parsec_gpu_task_t * candidate , parsec_gpu_task_t * batch_head , void * callback_data )
const parsec_gpu_task_batch_cb_t = Ptr{Cvoid}

@cenum parsec_gpu_task_split_action_e::UInt32 begin
    PARSEC_GPU_TASK_SPLIT_KEEP = 0
    PARSEC_GPU_TASK_SPLIT_RETURN = 1
    PARSEC_GPU_TASK_SPLIT_STOP = 2
end

const parsec_gpu_task_split_action_t = parsec_gpu_task_split_action_e

# typedef int ( * parsec_gpu_task_split_cb_t ) ( parsec_gpu_task_t * member , parsec_gpu_task_t * batch_head , void * callback_data )
const parsec_gpu_task_split_cb_t = Ptr{Cvoid}

struct parsec_gpu_flow_info_s
    flow::Ptr{parsec_flow_t}
    flow_span::Csize_t
    flow_dc::Ptr{parsec_data_collection_t}
    source::Ptr{parsec_data_copy_t}
end

const parsec_gpu_flow_info_t = parsec_gpu_flow_info_s

struct parsec_gpu_dsl_task_s
    data::NTuple{792, UInt8}
end

function Base.getproperty(x::Ptr{parsec_gpu_dsl_task_s}, f::Symbol)
    f === :super && return Ptr{parsec_gpu_task_t}(x + 0)
    f === :flows && return Ptr{NTuple{20, parsec_gpu_flow_info_t}}(x + 152)
    return getfield(x, f)
end

function Base.getproperty(x::parsec_gpu_dsl_task_s, f::Symbol)
    r = Ref{parsec_gpu_dsl_task_s}(x)
    ptr = Base.unsafe_convert(Ptr{parsec_gpu_dsl_task_s}, r)
    fptr = getproperty(ptr, f)
    GC.@preserve r unsafe_load(fptr)
end

function Base.setproperty!(x::Ptr{parsec_gpu_dsl_task_s}, f::Symbol, v)
    unsafe_store!(getproperty(x, f), v)
end

function Base.propertynames(x::parsec_gpu_dsl_task_s, private::Bool = false)
    (:super, :flows, if private
            fieldnames(typeof(x))
        else
            ()
        end...)
end

const parsec_gpu_dsl_task_t = parsec_gpu_dsl_task_s

@cenum parsec_device_transfer_direction_e::UInt32 begin
    parsec_device_gpu_transfer_direction_h2d = 0
    parsec_device_gpu_transfer_direction_d2h = 1
    parsec_device_gpu_transfer_direction_d2d = 2
end

const parsec_device_transfer_direction_t = parsec_device_transfer_direction_e

function parsec_device_dump_exec_stream(exec_stream)
    ccall((:parsec_device_dump_exec_stream, libparsec), Cvoid, (Ptr{parsec_gpu_exec_stream_t},), exec_stream)
end

function parsec_device_dump_gpu_state(gpu_device)
    ccall((:parsec_device_dump_gpu_state, libparsec), Cvoid, (Ptr{parsec_device_gpu_module_t},), gpu_device)
end

const parsec_gpu_data_copy_t = parsec_data_copy_t

function parsec_device_push_workspace(gpu_device, gpu_stream)
    ccall((:parsec_device_push_workspace, libparsec), Cint, (Ptr{parsec_device_gpu_module_t}, Ptr{parsec_gpu_exec_stream_t}), gpu_device, gpu_stream)
end

function parsec_device_pop_workspace(gpu_device, gpu_stream, size)
    ccall((:parsec_device_pop_workspace, libparsec), Ptr{Cvoid}, (Ptr{parsec_device_gpu_module_t}, Ptr{parsec_gpu_exec_stream_t}, Csize_t), gpu_device, gpu_stream, size)
end

function parsec_device_free_workspace(gpu_device)
    ccall((:parsec_device_free_workspace, libparsec), Cint, (Ptr{parsec_device_gpu_module_t},), gpu_device)
end

function parsec_gpu_create_w2r_task(gpu_device, es)
    ccall((:parsec_gpu_create_w2r_task, libparsec), Ptr{parsec_gpu_task_t}, (Ptr{parsec_device_gpu_module_t}, Ptr{parsec_execution_stream_t}), gpu_device, es)
end

function parsec_gpu_complete_w2r_task(gpu_device, w2r_task, es)
    ccall((:parsec_gpu_complete_w2r_task, libparsec), Cint, (Ptr{parsec_device_gpu_module_t}, Ptr{parsec_gpu_task_t}, Ptr{parsec_execution_stream_t}), gpu_device, w2r_task, es)
end

function parsec_gpu_task_collect_batch(gpu_stream, batch_head, callback, callback_data)
    ccall((:parsec_gpu_task_collect_batch, libparsec), Cint, (Ptr{parsec_gpu_exec_stream_t}, Ptr{parsec_gpu_task_t}, parsec_gpu_task_batch_cb_t, Ptr{Cvoid}), gpu_stream, batch_head, callback, callback_data)
end

function parsec_gpu_task_split_batch(gpu_stream, batch_head, callback, callback_data)
    ccall((:parsec_gpu_task_split_batch, libparsec), Cint, (Ptr{parsec_gpu_exec_stream_t}, Ptr{parsec_gpu_task_t}, parsec_gpu_task_split_cb_t, Ptr{Cvoid}), gpu_stream, batch_head, callback, callback_data)
end

function parsec_device_enable_debug()
    ccall((:parsec_device_enable_debug, libparsec), Cvoid, ())
end

function parsec_device_describe_gpu_task(tmp, len, gpu_task)
    ccall((:parsec_device_describe_gpu_task, libparsec), Ptr{Cchar}, (Ptr{Cchar}, Csize_t, Ptr{parsec_gpu_task_t}), tmp, len, gpu_task)
end

function parsec_device_memory_reserve(gpu_device, memory_percentage, number_blocks, eltsize)
    ccall((:parsec_device_memory_reserve, libparsec), Cint, (Ptr{parsec_device_gpu_module_t}, Cint, Cint, Csize_t), gpu_device, memory_percentage, number_blocks, eltsize)
end

function parsec_device_attach(device, context)
    ccall((:parsec_device_attach, libparsec), Cint, (Ptr{parsec_device_module_t}, Ptr{parsec_context_t}), device, context)
end

function parsec_device_detach(device, context)
    ccall((:parsec_device_detach, libparsec), Cint, (Ptr{parsec_device_module_t}, Ptr{parsec_context_t}), device, context)
end

function parsec_device_taskpool_register(device, tp)
    ccall((:parsec_device_taskpool_register, libparsec), Cint, (Ptr{parsec_device_module_t}, Ptr{parsec_taskpool_t}), device, tp)
end

function parsec_device_taskpool_unregister(device, tp)
    ccall((:parsec_device_taskpool_unregister, libparsec), Cint, (Ptr{parsec_device_module_t}, Ptr{parsec_taskpool_t}), device, tp)
end

function parsec_device_data_advise(dev, data, advice)
    ccall((:parsec_device_data_advise, libparsec), Cint, (Ptr{parsec_device_module_t}, Ptr{parsec_data_t}, Cint), dev, data, advice)
end

function parsec_device_flush_lru(device)
    ccall((:parsec_device_flush_lru, libparsec), Cint, (Ptr{parsec_device_module_t},), device)
end

function parsec_device_memory_release(gpu_device)
    ccall((:parsec_device_memory_release, libparsec), Cint, (Ptr{parsec_device_gpu_module_t},), gpu_device)
end

function parsec_device_acquire_owner_token(owner)
    ccall((:parsec_device_acquire_owner_token, libparsec), Cint, (Ptr{parsec_device_gpu_module_t},), owner)
end

function parsec_device_release_owner_token(owner)
    ccall((:parsec_device_release_owner_token, libparsec), Cvoid, (Ptr{parsec_device_gpu_module_t},), owner)
end

function parsec_device_send_release_copy_cmd_to_device(copy, owner)
    ccall((:parsec_device_send_release_copy_cmd_to_device, libparsec), Cvoid, (Ptr{parsec_data_copy_t}, Ptr{parsec_device_gpu_module_t}), copy, owner)
end

function parsec_device_gpu_discover_peer_mesh()
    ccall((:parsec_device_gpu_discover_peer_mesh, libparsec), Cvoid, ())
end

function parsec_device_kernel_scheduler(_module, es, gpu_task)
    ccall((:parsec_device_kernel_scheduler, libparsec), parsec_hook_return_t, (Ptr{parsec_device_module_t}, Ptr{parsec_execution_stream_t}, Ptr{Cvoid}), _module, es, gpu_task)
end

function parsec_device_generic_memcpy_multi_async(gpu, gpu_stream, dsts, srcs, sizes, directions, nb_items)
    ccall((:parsec_device_generic_memcpy_multi_async, libparsec), Cint, (Ptr{parsec_device_gpu_module_t}, Ptr{parsec_gpu_exec_stream_t}, Ptr{Ptr{Cvoid}}, Ptr{Ptr{Cvoid}}, Ptr{Csize_t}, Ptr{parsec_device_transfer_direction_t}, Cint), gpu, gpu_stream, dsts, srcs, sizes, directions, nb_items)
end

function parsec_default_gpu_stage_in(gtask, flow_mask, gpu_stream)
    ccall((:parsec_default_gpu_stage_in, libparsec), Cint, (Ptr{parsec_gpu_task_t}, UInt32, Ptr{parsec_gpu_exec_stream_t}), gtask, flow_mask, gpu_stream)
end

function parsec_default_gpu_stage_out(gtask, flow_mask, gpu_stream)
    ccall((:parsec_default_gpu_stage_out, libparsec), Cint, (Ptr{parsec_gpu_task_t}, UInt32, Ptr{parsec_gpu_exec_stream_t}), gtask, flow_mask, gpu_stream)
end

const parsec_fifo_t = parsec_list_t

function parsec_fifo_is_empty(fifo)
    ccall((:parsec_fifo_is_empty, libparsec), Cint, (Ptr{parsec_fifo_t},), fifo)
end

function parsec_fifo_nolock_is_empty(fifo)
    ccall((:parsec_fifo_nolock_is_empty, libparsec), Cint, (Ptr{parsec_fifo_t},), fifo)
end

function parsec_fifo_push(fifo, item)
    ccall((:parsec_fifo_push, libparsec), Cvoid, (Ptr{parsec_fifo_t}, Ptr{parsec_list_item_t}), fifo, item)
end

function parsec_fifo_nolock_push(fifo, item)
    ccall((:parsec_fifo_nolock_push, libparsec), Cvoid, (Ptr{parsec_fifo_t}, Ptr{parsec_list_item_t}), fifo, item)
end

function parsec_fifo_chain(fifo, items)
    ccall((:parsec_fifo_chain, libparsec), Cvoid, (Ptr{parsec_fifo_t}, Ptr{parsec_list_item_t}), fifo, items)
end

function parsec_fifo_nolock_chain(fifo, items)
    ccall((:parsec_fifo_nolock_chain, libparsec), Cvoid, (Ptr{parsec_fifo_t}, Ptr{parsec_list_item_t}), fifo, items)
end

function parsec_fifo_pop(fifo)
    ccall((:parsec_fifo_pop, libparsec), Ptr{parsec_list_item_t}, (Ptr{parsec_fifo_t},), fifo)
end

function parsec_fifo_try_pop(fifo)
    ccall((:parsec_fifo_try_pop, libparsec), Ptr{parsec_list_item_t}, (Ptr{parsec_fifo_t},), fifo)
end

function parsec_fifo_nolock_pop(fifo)
    ccall((:parsec_fifo_nolock_pop, libparsec), Ptr{parsec_list_item_t}, (Ptr{parsec_fifo_t},), fifo)
end

struct parsec_cuda_task_s
    data::NTuple{152, UInt8}
end

function Base.getproperty(x::Ptr{parsec_cuda_task_s}, f::Symbol)
    f === :super && return Ptr{parsec_gpu_task_t}(x + 0)
    return getfield(x, f)
end

function Base.getproperty(x::parsec_cuda_task_s, f::Symbol)
    r = Ref{parsec_cuda_task_s}(x)
    ptr = Base.unsafe_convert(Ptr{parsec_cuda_task_s}, r)
    fptr = getproperty(ptr, f)
    GC.@preserve r unsafe_load(fptr)
end

function Base.setproperty!(x::Ptr{parsec_cuda_task_s}, f::Symbol, v)
    unsafe_store!(getproperty(x, f), v)
end

function Base.propertynames(x::parsec_cuda_task_s, private::Bool = false)
    (:super, if private
            fieldnames(typeof(x))
        else
            ()
        end...)
end

const parsec_cuda_task_t = parsec_cuda_task_s

struct parsec_cuda_exec_stream_s
    super::parsec_gpu_exec_stream_t
    events::Ptr{cudaEvent_t}
    cuda_stream::cudaStream_t
end

const parsec_cuda_exec_stream_t = parsec_cuda_exec_stream_s

struct parsec_device_cuda_module_s
    data::NTuple{864, UInt8}
end

function Base.getproperty(x::Ptr{parsec_device_cuda_module_s}, f::Symbol)
    f === :super && return Ptr{parsec_device_gpu_module_t}(x + 0)
    f === :cuda_index && return Ptr{UInt8}(x + 848)
    f === :major && return Ptr{UInt8}(x + 849)
    f === :minor && return Ptr{UInt8}(x + 850)
    return getfield(x, f)
end

function Base.getproperty(x::parsec_device_cuda_module_s, f::Symbol)
    r = Ref{parsec_device_cuda_module_s}(x)
    ptr = Base.unsafe_convert(Ptr{parsec_device_cuda_module_s}, r)
    fptr = getproperty(ptr, f)
    GC.@preserve r unsafe_load(fptr)
end

function Base.setproperty!(x::Ptr{parsec_device_cuda_module_s}, f::Symbol, v)
    unsafe_store!(getproperty(x, f), v)
end

function Base.propertynames(x::parsec_device_cuda_module_s, private::Bool = false)
    (:super, :cuda_index, :major, :minor, if private
            fieldnames(typeof(x))
        else
            ()
        end...)
end

const parsec_device_cuda_module_t = parsec_device_cuda_module_s

mutable struct parsec_cuda_workspace_s end

const parsec_cuda_workspace_t = parsec_cuda_workspace_s

function parsec_dtd_access_is_flow(op_type)
    ccall((:parsec_dtd_access_is_flow, libparsec), Cint, (Cint,), op_type)
end

function parsec_dtd_access_is_valid(op_type)
    ccall((:parsec_dtd_access_is_valid, libparsec), Cint, (Cint,), op_type)
end

function parsec_dtd_access_is_unordered(op_type)
    ccall((:parsec_dtd_access_is_unordered, libparsec), Cint, (Cint,), op_type)
end

# typedef void ( parsec_taskpool_wait_t ) ( parsec_taskpool_t * tp )
const parsec_taskpool_wait_t = Cvoid

struct dtd_hash_table_pointer_item_s
    ht_item::parsec_hash_table_item_t
    mempool_owner::Ptr{parsec_thread_mempool_t}
    value::Ptr{Cvoid}
end

const dtd_hash_table_pointer_item_t = dtd_hash_table_pointer_item_s

function parsec_dtd_tile_atomic_write_init(atomic_write)
    ccall((:parsec_dtd_tile_atomic_write_init, libparsec), Cvoid, (Ptr{parsec_dtd_tile_atomic_write_t},), atomic_write)
end

# typedef int ( parsec_dtd_arg_cb ) ( int first_arg , void * second_arg , int third_arg , void * cb_data )
const parsec_dtd_arg_cb = Cvoid

function parsec_dtd_enqueue(tp, arg2)
    ccall((:parsec_dtd_enqueue, libparsec), Cint, (Ptr{parsec_taskpool_t}, Ptr{Cvoid}), tp, arg2)
end

function parsec_dtd_create_and_initialize_task(dtd_tp, tc, rank)
    ccall((:parsec_dtd_create_and_initialize_task, libparsec), Ptr{parsec_dtd_task_t}, (Ptr{parsec_dtd_taskpool_t}, Ptr{parsec_task_class_t}, Cint), dtd_tp, tc, rank)
end

function parsec_dtd_set_params_of_task(this_task, tile, tile_op_type, flow_index, current_val, current_param, arg_size)
    ccall((:parsec_dtd_set_params_of_task, libparsec), Cvoid, (Ptr{parsec_dtd_task_t}, Ptr{parsec_dtd_tile_t}, Cint, Ptr{Cint}, Ptr{Ptr{Cvoid}}, Ptr{parsec_dtd_task_param_t}, Cint), this_task, tile, tile_op_type, flow_index, current_val, current_param, arg_size)
end

function parsec_dtd_startup(context, tp, pready_list)
    ccall((:parsec_dtd_startup, libparsec), Cvoid, (Ptr{parsec_context_t}, Ptr{parsec_taskpool_t}, Ptr{Ptr{parsec_task_t}}), context, tp, pready_list)
end

function data_lookup_of_dtd_task(arg1, arg2)
    ccall((:data_lookup_of_dtd_task, libparsec), Cint, (Ptr{parsec_execution_stream_t}, Ptr{parsec_task_t}), arg1, arg2)
end

function parsec_dtd_ordering_correctly(es, this_task, action_mask, ontask, ontask_arg)
    ccall((:parsec_dtd_ordering_correctly, libparsec), Cvoid, (Ptr{parsec_execution_stream_t}, Ptr{parsec_task_t}, UInt32, Ptr{parsec_ontask_function_t}, Ptr{Cvoid}), es, this_task, action_mask, ontask, ontask_arg)
end

function parsec_dtd_tile_remove(dc, key)
    ccall((:parsec_dtd_tile_remove, libparsec), Cvoid, (Ptr{parsec_data_collection_t}, UInt64), dc, key)
end

function parsec_dtd_tile_find(dc, key)
    ccall((:parsec_dtd_tile_find, libparsec), Ptr{parsec_dtd_tile_t}, (Ptr{parsec_data_collection_t}, UInt64), dc, key)
end

function parsec_dtd_tile_release(tile)
    ccall((:parsec_dtd_tile_release, libparsec), Cvoid, (Ptr{parsec_dtd_tile_t},), tile)
end

function parsec_dtd_tile_insert(key, tile, dc)
    ccall((:parsec_dtd_tile_insert, libparsec), Cvoid, (UInt64, Ptr{parsec_dtd_tile_t}, Ptr{parsec_data_collection_t}), key, tile, dc)
end

function parsec_dtd_find_task_class(tp, key)
    ccall((:parsec_dtd_find_task_class, libparsec), Ptr{parsec_dtd_task_class_t}, (Ptr{parsec_dtd_taskpool_t}, UInt64), tp, key)
end

function parsec_dtd_add_profiling_info(tp, task_class_id, name)
    ccall((:parsec_dtd_add_profiling_info, libparsec), Cvoid, (Ptr{parsec_taskpool_t}, Cint, Ptr{Cchar}), tp, task_class_id, name)
end

function parsec_dtd_add_profiling_info_generic(tp, name, keyin, keyout)
    ccall((:parsec_dtd_add_profiling_info_generic, libparsec), Cvoid, (Ptr{parsec_taskpool_t}, Ptr{Cchar}, Ptr{Cint}, Ptr{Cint}), tp, name, keyin, keyout)
end

function parsec_dtd_task_release(tp, key)
    ccall((:parsec_dtd_task_release, libparsec), Cvoid, (Ptr{parsec_dtd_taskpool_t}, UInt32), tp, key)
end

function parsec_execute_and_come_back(tp, task_threshold_count)
    ccall((:parsec_execute_and_come_back, libparsec), Cvoid, (Ptr{parsec_taskpool_t}, Cint), tp, task_threshold_count)
end

function parsec_dtd_find_and_return_dep(parent_task, desc_task, parent_flow_index, desc_flow_index)
    ccall((:parsec_dtd_find_and_return_dep, libparsec), Ptr{parsec_dep_t}, (Ptr{parsec_dtd_task_t}, Ptr{parsec_dtd_task_t}, Cint, Cint), parent_task, desc_task, parent_flow_index, desc_flow_index)
end

function parsec_dtd_track_task(tp, key, value)
    ccall((:parsec_dtd_track_task, libparsec), Cvoid, (Ptr{parsec_dtd_taskpool_t}, UInt64, Ptr{Cvoid}), tp, key, value)
end

function parsec_dtd_find_task(tp, key)
    ccall((:parsec_dtd_find_task, libparsec), Ptr{Cvoid}, (Ptr{parsec_dtd_taskpool_t}, UInt64), tp, key)
end

function parsec_dtd_untrack_task(tp, key)
    ccall((:parsec_dtd_untrack_task, libparsec), Ptr{Cvoid}, (Ptr{parsec_dtd_taskpool_t}, UInt64), tp, key)
end

function parsec_dtd_track_remote_dep(tp, key, value)
    ccall((:parsec_dtd_track_remote_dep, libparsec), Cvoid, (Ptr{parsec_dtd_taskpool_t}, UInt64, Ptr{Cvoid}), tp, key, value)
end

function parsec_dtd_untrack_remote_dep(tp, key)
    ccall((:parsec_dtd_untrack_remote_dep, libparsec), Ptr{Cvoid}, (Ptr{parsec_dtd_taskpool_t}, UInt64), tp, key)
end

function parsec_dtd_task_is_local(task)
    ccall((:parsec_dtd_task_is_local, libparsec), Cint, (Ptr{parsec_dtd_task_t},), task)
end

function parsec_dtd_task_is_remote(task)
    ccall((:parsec_dtd_task_is_remote, libparsec), Cint, (Ptr{parsec_dtd_task_t},), task)
end

function parsec_dtd_remote_task_release(this_task)
    ccall((:parsec_dtd_remote_task_release, libparsec), Cvoid, (Ptr{parsec_dtd_task_t},), this_task)
end

function parsec_dtd_release_local_task(this_task)
    ccall((:parsec_dtd_release_local_task, libparsec), parsec_hook_return_t, (Ptr{parsec_dtd_task_t},), this_task)
end

function parsec_dtd_tile_retain(tile)
    ccall((:parsec_dtd_tile_retain, libparsec), Cvoid, (Ptr{parsec_dtd_tile_t},), tile)
end

function parsec_dtd_data_flush_sndrcv(es, this_task)
    ccall((:parsec_dtd_data_flush_sndrcv, libparsec), Cint, (Ptr{parsec_execution_stream_t}, Ptr{parsec_task_t}), es, this_task)
end

function parsec_dtd_remote_task_retain(this_task)
    ccall((:parsec_dtd_remote_task_retain, libparsec), Cvoid, (Ptr{parsec_dtd_task_t},), this_task)
end

function parsec_dtd_set_parent(parent_task, parent_flow_index, desc_task, desc_flow_index)
    ccall((:parsec_dtd_set_parent, libparsec), Cvoid, (Ptr{parsec_dtd_task_t}, UInt8, Ptr{parsec_dtd_task_t}, UInt8), parent_task, parent_flow_index, desc_task, desc_flow_index)
end

function parsec_dtd_set_descendant(parent_task, parent_flow_index, desc_task, desc_flow_index, last_user_alive)
    ccall((:parsec_dtd_set_descendant, libparsec), Cvoid, (Ptr{parsec_dtd_task_t}, UInt8, Ptr{parsec_dtd_task_t}, UInt8, Cint), parent_task, parent_flow_index, desc_task, desc_flow_index, last_user_alive)
end

function parsec_dtd_schedule_task_if_ready(satisfied_flow, this_task)
    ccall((:parsec_dtd_schedule_task_if_ready, libparsec), Cint, (Cint, Ptr{parsec_dtd_task_t}), satisfied_flow, this_task)
end

function parsec_dtd_record_local_task_inserted(dtd_tp)
    ccall((:parsec_dtd_record_local_task_inserted, libparsec), Cint, (Ptr{parsec_dtd_taskpool_t},), dtd_tp)
end

function set_deps_for_flush_task(tc)
    ccall((:set_deps_for_flush_task, libparsec), Cint, (Ptr{parsec_task_class_t},), tc)
end

# no prototype is found for this function at insert_function_internal.h:457:1, please use with caution
function parsec_dtd_fini()
    ccall((:parsec_dtd_fini, libparsec), Cvoid, ())
end

function parsec_dtd_atomic_write_prologue_body(es, this_task)
    ccall((:parsec_dtd_atomic_write_prologue_body, libparsec), Cint, (Ptr{parsec_execution_stream_t}, Ptr{parsec_task_t}), es, this_task)
end

function parsec_dtd_atomic_write_epilogue_body(es, this_task)
    ccall((:parsec_dtd_atomic_write_epilogue_body, libparsec), Cint, (Ptr{parsec_execution_stream_t}, Ptr{parsec_task_t}), es, this_task)
end

function parsec_dtd_is_atomic_write_fence(dtd_tc)
    ccall((:parsec_dtd_is_atomic_write_fence, libparsec), Cint, (Ptr{parsec_dtd_task_class_t},), dtd_tc)
end

function parsec_dtd_atomic_write_check_task(this_task)
    ccall((:parsec_dtd_atomic_write_check_task, libparsec), Cvoid, (Ptr{parsec_dtd_task_t},), this_task)
end

function parsec_dtd_atomic_write_order(dtd_tp, this_task, tile, tile_op_type)
    ccall((:parsec_dtd_atomic_write_order, libparsec), Cvoid, (Ptr{parsec_dtd_taskpool_t}, Ptr{parsec_dtd_task_t}, Ptr{parsec_dtd_tile_t}, Cint), dtd_tp, this_task, tile, tile_op_type)
end

function parsec_dtd_atomic_write_track(this_task, flow_index, tile, access)
    ccall((:parsec_dtd_atomic_write_track, libparsec), Cvoid, (Ptr{parsec_dtd_task_t}, Cint, Ptr{parsec_dtd_tile_t}, Cint), this_task, flow_index, tile, access)
end

function parsec_dtd_atomic_write_close_run(dtd_tp, tile)
    ccall((:parsec_dtd_atomic_write_close_run, libparsec), Cvoid, (Ptr{parsec_dtd_taskpool_t}, Ptr{parsec_dtd_tile_t}), dtd_tp, tile)
end

function parsec_dtd_atomic_write_cpu_update(copy)
    ccall((:parsec_dtd_atomic_write_cpu_update, libparsec), Cvoid, (Ptr{parsec_data_copy_t},), copy)
end

function parsec_dtd_atomic_write_evaluate_chore(task)
    ccall((:parsec_dtd_atomic_write_evaluate_chore, libparsec), parsec_hook_return_t, (Ptr{parsec_task_t},), task)
end

function parsec_dtd_task_class_cache_key(function_key, flow_count)
    ccall((:parsec_dtd_task_class_cache_key, libparsec), UInt64, (Csize_t, Cint), function_key, flow_count)
end

function parsec_dtd_taskpool_supports_device_type(tp, device_type, require_exact)
    ccall((:parsec_dtd_taskpool_supports_device_type, libparsec), Cint, (Ptr{parsec_taskpool_t}, Cint, Cint), tp, device_type, require_exact)
end

function parsec_dtd_retain_data_copy(copy)
    ccall((:parsec_dtd_retain_data_copy, libparsec), Cvoid, (Ptr{parsec_data_copy_t},), copy)
end

function parsec_dtd_release_data_copy(copy)
    ccall((:parsec_dtd_release_data_copy, libparsec), Cvoid, (Ptr{parsec_data_copy_t},), copy)
end

function parsec_dtd_data_copy_reader_count(data)
    ccall((:parsec_dtd_data_copy_reader_count, libparsec), Int32, (Ptr{parsec_data_copy_t},), data)
end

function parsec_dtd_data_copy_reader_retain(data)
    ccall((:parsec_dtd_data_copy_reader_retain, libparsec), Int32, (Ptr{parsec_data_copy_t},), data)
end

function parsec_dtd_data_copy_reader_release(data)
    ccall((:parsec_dtd_data_copy_reader_release, libparsec), Int32, (Ptr{parsec_data_copy_t},), data)
end

function parsec_dtd_last_user_lock(last_user)
    ccall((:parsec_dtd_last_user_lock, libparsec), Cvoid, (Ptr{parsec_dtd_tile_user_t},), last_user)
end

function parsec_dtd_last_user_unlock(last_user)
    ccall((:parsec_dtd_last_user_unlock, libparsec), Cvoid, (Ptr{parsec_dtd_tile_user_t},), last_user)
end

function parsec_dtd_iterator_arg_set_param_local(first_arg, tile, tile_op_type, cb_data)
    ccall((:parsec_dtd_iterator_arg_set_param_local, libparsec), Cint, (Cint, Ptr{Cvoid}, Cint, Ptr{Cvoid}), first_arg, tile, tile_op_type, cb_data)
end

function parsec_dtd_iterator_arg_set_param_remote(first_arg, tile, tile_op_type, cb_data)
    ccall((:parsec_dtd_iterator_arg_set_param_remote, libparsec), Cint, (Cint, Ptr{Cvoid}, Cint, Ptr{Cvoid}), first_arg, tile, tile_op_type, cb_data)
end

function parsec_dtd_iterator_arg_get_rank(first_arg, tile, tile_op_type, cb_data)
    ccall((:parsec_dtd_iterator_arg_get_rank, libparsec), Cint, (Cint, Ptr{Cvoid}, Cint, Ptr{Cvoid}), first_arg, tile, tile_op_type, cb_data)
end

function parsec_dtd_iterator_arg_get_size(first_arg, tile, tile_op_type, cb_data)
    ccall((:parsec_dtd_iterator_arg_get_size, libparsec), Cint, (Cint, Ptr{Cvoid}, Cint, Ptr{Cvoid}), first_arg, tile, tile_op_type, cb_data)
end

struct parsec_task_heap_s
    list_item::parsec_list_item_t
    priority::Cuint
    heap::parsec_binheap_t
end

const parsec_task_heap_t = parsec_task_heap_s

function heap_create()
    ccall((:heap_create, libparsec), Ptr{parsec_task_heap_t}, ())
end

function heap_destroy(heap)
    ccall((:heap_destroy, libparsec), Cvoid, (Ptr{Ptr{parsec_task_heap_t}},), heap)
end

function heap_insert(heap, elem)
    ccall((:heap_insert, libparsec), Cvoid, (Ptr{parsec_task_heap_t}, Ptr{parsec_task_t}), heap, elem)
end

function heap_split_and_steal(heap_ptr, new_heap_ptr)
    ccall((:heap_split_and_steal, libparsec), Ptr{parsec_task_t}, (Ptr{Ptr{parsec_task_heap_t}}, Ptr{Ptr{parsec_task_heap_t}}), heap_ptr, new_heap_ptr)
end

function heap_remove(heap_ptr)
    ccall((:heap_remove, libparsec), Ptr{parsec_task_t}, (Ptr{Ptr{parsec_task_heap_t}},), heap_ptr)
end

struct parsec_comm_base_component_2_0_0
    base_version::mca_base_component_2_0_0_t
    base_data::mca_base_component_data_2_0_0_t
end

const parsec_comm_base_component_2_0_0_t = parsec_comm_base_component_2_0_0

const parsec_comm_base_component_t = parsec_comm_base_component_2_0_0

# typedef parsec_comm_engine_t * ( * parsec_comm_base_module_init_fn_t ) ( parsec_context_t * context )
const parsec_comm_base_module_init_fn_t = Ptr{Cvoid}

struct parsec_comm_base_module_1_0_0_t
    init::parsec_comm_base_module_init_fn_t
end

const parsec_comm_base_module_t = parsec_comm_base_module_1_0_0_t

struct parsec_comm_module_s
    component::Ptr{parsec_comm_base_component_t}
    _module::parsec_comm_base_module_t
    datatype::Ptr{parsec_datatype_module_s}
end

const parsec_comm_module_t = parsec_comm_module_s

function parsec_comm_engine_component_init(context)
    ccall((:parsec_comm_engine_component_init, libparsec), Ptr{parsec_comm_engine_t}, (Ptr{parsec_context_t},), context)
end

function parsec_comm_engine_component_fini()
    ccall((:parsec_comm_engine_component_fini, libparsec), Cint, ())
end

function parsec_cuda_module_init(device, _module)
    ccall((:parsec_cuda_module_init, libparsec), Cint, (Cint, Ptr{Ptr{parsec_device_module_t}}), device, _module)
end

function parsec_cuda_module_fini(device)
    ccall((:parsec_cuda_module_fini, libparsec), Cint, (Ptr{parsec_device_module_t},), device)
end

const parsec_time_t = timespec

function take_time()
    ccall((:take_time, libparsec), parsec_time_t, ())
end

function diff_time(start, _end)
    ccall((:diff_time, libparsec), UInt64, (parsec_time_t, parsec_time_t), start, _end)
end

function time_less(start, _end)
    ccall((:time_less, libparsec), Cint, (parsec_time_t, parsec_time_t), start, _end)
end

struct parsec_pins_papi_values_s
    values::NTuple{1, Clonglong}
end

const parsec_pins_papi_values_t = parsec_pins_papi_values_s

@cenum pins_papi_time_type_t::UInt32 begin
    TIME_CYCLES = 0
    TIME_NS = 1
    TIME_US = 2
    TIME_MS = 3
    TIME_S = 4
end

struct parsec_pins_papi_event_s
    socket::Cint
    core::Cint
    pins_papi_native_event::Cint
    group::Cint
    frequency::Cint
    time::Cfloat
    pins_papi_event_name::Ptr{Cchar}
    papi_component_index::Cint
    papi_location::Cint
    papi_data_type::Cint
    papi_update_type::Cint
    next::Ptr{parsec_pins_papi_event_s}
end

const parsec_pins_papi_event_t = parsec_pins_papi_event_s

struct parsec_pins_papi_frequency_group_s
    group_num::Cint
    num_counters::Cint
    pins_prof_event::NTuple{2, Cint}
    begin_end::Cint
    frequency::Cint
    trigger::Cint
    time::Cfloat
    start_time::parsec_time_t
end

const parsec_pins_papi_frequency_group_t = parsec_pins_papi_frequency_group_s

struct parsec_pins_papi_events_s
    num_counters::Cint
    num_allocated_counters::Cint
    events::Ptr{Ptr{parsec_pins_papi_event_t}}
end

const parsec_pins_papi_events_t = parsec_pins_papi_events_s

struct parsec_pins_papi_callback_s
    default_cb::parsec_pins_next_callback_t
    papi_eventset::Cint
    num_counters::Cint
    num_groups::Cint
    to_read::UInt64
    groups::Ptr{parsec_pins_papi_frequency_group_t}
    event::Ptr{parsec_pins_papi_event_t}
end

const parsec_pins_papi_callback_t = parsec_pins_papi_callback_s

function pins_papi_init(master_context)
    ccall((:pins_papi_init, libparsec), Cint, (Ptr{parsec_context_t},), master_context)
end

function pins_papi_fini(master_context)
    ccall((:pins_papi_fini, libparsec), Cint, (Ptr{parsec_context_t},), master_context)
end

function pins_papi_thread_init(es)
    ccall((:pins_papi_thread_init, libparsec), Cint, (Ptr{parsec_execution_stream_t},), es)
end

function pins_papi_thread_fini(es)
    ccall((:pins_papi_thread_fini, libparsec), Cint, (Ptr{parsec_execution_stream_t},), es)
end

function parsec_pins_papi_events_new(events_list)
    ccall((:parsec_pins_papi_events_new, libparsec), Ptr{parsec_pins_papi_events_t}, (Ptr{Cchar},), events_list)
end

function parsec_pins_papi_events_free(pevents)
    ccall((:parsec_pins_papi_events_free, libparsec), Cint, (Ptr{Ptr{parsec_pins_papi_events_t}},), pevents)
end

function parsec_pins_papi_event_cleanup(event_cb, pinfo)
    ccall((:parsec_pins_papi_event_cleanup, libparsec), Cvoid, (Ptr{parsec_pins_papi_callback_t}, Ptr{parsec_pins_papi_values_t}), event_cb, pinfo)
end

function find_unit_name_by_type(type)
    ccall((:find_unit_name_by_type, libparsec), Ptr{Cchar}, (pins_papi_time_type_t,), type)
end

function find_unit_type_by_name(name, ptype)
    ccall((:find_unit_type_by_name, libparsec), Cint, (Ptr{Cchar}, Ptr{pins_papi_time_type_t}), name, ptype)
end

function convert_units(time, source, destination)
    ccall((:convert_units, libparsec), Cint, (Ptr{Cfloat}, pins_papi_time_type_t, pins_papi_time_type_t), time, source, destination)
end

function find_short_unit_name_by_type(type)
    ccall((:find_short_unit_name_by_type, libparsec), Ptr{Cchar}, (pins_papi_time_type_t,), type)
end

function pins_tau_init(master_context)
    ccall((:pins_tau_init, libparsec), Cvoid, (Ptr{parsec_context_t},), master_context)
end

function pins_tau_thread_init(es)
    ccall((:pins_tau_thread_init, libparsec), Cvoid, (Ptr{parsec_execution_stream_t},), es)
end

struct parsec_profiling_output_base_event_s
    key::UInt16
    flags::UInt16
    taskpool_id::UInt32
    event_id::UInt64
    timestamp::UInt64
end

const parsec_profiling_output_base_event_t = parsec_profiling_output_base_event_s

struct parsec_profiling_output_s
    event::parsec_profiling_output_base_event_t
    info::NTuple{1, Cchar}
end

const parsec_profiling_output_t = parsec_profiling_output_s

struct var"##Ctag#598"
    data::NTuple{8, UInt8}
end

function Base.getproperty(x::Ptr{var"##Ctag#598"}, f::Symbol)
    f === :nb_events && return Ptr{Int64}(x + 0)
    f === :nb_dictionary_entries && return Ptr{Int64}(x + 0)
    f === :nb_infos && return Ptr{Int64}(x + 0)
    f === :nb_threads && return Ptr{Int64}(x + 0)
    return getfield(x, f)
end

function Base.getproperty(x::var"##Ctag#598", f::Symbol)
    r = Ref{var"##Ctag#598"}(x)
    ptr = Base.unsafe_convert(Ptr{var"##Ctag#598"}, r)
    fptr = getproperty(ptr, f)
    GC.@preserve r unsafe_load(fptr)
end

function Base.setproperty!(x::Ptr{var"##Ctag#598"}, f::Symbol, v)
    unsafe_store!(getproperty(x, f), v)
end

function Base.propertynames(x::var"##Ctag#598", private::Bool = false)
    (:nb_events, :nb_dictionary_entries, :nb_infos, :nb_threads, if private
            fieldnames(typeof(x))
        else
            ()
        end...)
end

struct parsec_profiling_buffer_s
    data::NTuple{32, UInt8}
end

function Base.getproperty(x::Ptr{parsec_profiling_buffer_s}, f::Symbol)
    f === :this_buffer_file_offset && return Ptr{off_t}(x + 0)
    f === :next_buffer_file_offset && return Ptr{off_t}(x + 8)
    f === :this_buffer && return Ptr{var"##Ctag#598"}(x + 16)
    f === :buffer_type && return Ptr{Cchar}(x + 24)
    f === :buffer && return Ptr{NTuple{1, Cchar}}(x + 25)
    return getfield(x, f)
end

function Base.getproperty(x::parsec_profiling_buffer_s, f::Symbol)
    r = Ref{parsec_profiling_buffer_s}(x)
    ptr = Base.unsafe_convert(Ptr{parsec_profiling_buffer_s}, r)
    fptr = getproperty(ptr, f)
    GC.@preserve r unsafe_load(fptr)
end

function Base.setproperty!(x::Ptr{parsec_profiling_buffer_s}, f::Symbol, v)
    unsafe_store!(getproperty(x, f), v)
end

function Base.propertynames(x::parsec_profiling_buffer_s, private::Bool = false)
    (:this_buffer_file_offset, :next_buffer_file_offset, :this_buffer, :buffer_type, :buffer, if private
            fieldnames(typeof(x))
        else
            ()
        end...)
end

const parsec_profiling_buffer_t = parsec_profiling_buffer_s

struct parsec_profiling_info_buffer_t
    info_size::Int32
    value_size::Int32
    info_and_value::NTuple{1, Cchar}
end

struct parsec_profiling_key_buffer_t
    name::NTuple{64, Cchar}
    attributes::NTuple{128, Cchar}
    keyinfo_convertor_length::Int32
    keyinfo_length::Int32
    convertor::NTuple{1, Cchar}
end

struct parsec_profiling_stream_buffer_t
    next_thread_offset::Int64
    nb_events::UInt64
    hr_id::NTuple{128, Cchar}
    first_events_buffer_offset::Int64
    nb_infos::Int32
    infos::NTuple{1, parsec_profiling_info_buffer_t}
end

struct parsec_profiling_binary_file_header_t
    this_buffer_file_offset::Int64
    magick::NTuple{25, Cchar}
    byte_order::Int64
    profile_buffer_size::Int32
    hr_id::NTuple{128, Cchar}
    dictionary_size::Int32
    dictionary_offset::Int64
    info_size::Int32
    info_offset::Int64
    rank::Int32
    nb_threads::Int32
    thread_offset::Int64
end

struct parsec_memory_pool_t
    data::NTuple{64, UInt8}
end

function Base.getproperty(x::Ptr{parsec_memory_pool_t}, f::Symbol)
    f === :lifo && return Ptr{parsec_lifo_t}(x + 0)
    f === :elem_size && return Ptr{Csize_t}(x + 48)
    return getfield(x, f)
end

function Base.getproperty(x::parsec_memory_pool_t, f::Symbol)
    r = Ref{parsec_memory_pool_t}(x)
    ptr = Base.unsafe_convert(Ptr{parsec_memory_pool_t}, r)
    fptr = getproperty(ptr, f)
    GC.@preserve r unsafe_load(fptr)
end

function Base.setproperty!(x::Ptr{parsec_memory_pool_t}, f::Symbol, v)
    unsafe_store!(getproperty(x, f), v)
end

function Base.propertynames(x::parsec_memory_pool_t, private::Bool = false)
    (:lifo, :elem_size, if private
            fieldnames(typeof(x))
        else
            ()
        end...)
end

function parsec_private_memory_init(pool, size)
    ccall((:parsec_private_memory_init, libparsec), Cint, (Ptr{parsec_memory_pool_t}, Csize_t), pool, size)
end

function parsec_private_memory_pop(pool)
    ccall((:parsec_private_memory_pop, libparsec), Ptr{Cvoid}, (Ptr{parsec_memory_pool_t},), pool)
end

function parsec_private_memory_push(pool, memory)
    ccall((:parsec_private_memory_push, libparsec), Cvoid, (Ptr{parsec_memory_pool_t}, Ptr{Cvoid}), pool, memory)
end

function parsec_private_memory_fini(pool)
    ccall((:parsec_private_memory_fini, libparsec), Cint, (Ptr{parsec_memory_pool_t},), pool)
end

# typedef void ( * parsec_recursive_callback_f ) ( parsec_taskpool_t * , const parsec_recursive_callback_t * )
const parsec_recursive_callback_f = Ptr{Cvoid}

struct parsec_recursive_callback_s
    task::Ptr{parsec_task_t}
    callback::parsec_recursive_callback_f
    nbdesc::Cint
    desc::NTuple{1, Ptr{parsec_data_collection_t}}
end

const parsec_recursive_callback_t = parsec_recursive_callback_s

function parsec_recursivecall_callback(tp, cb_data)
    ccall((:parsec_recursivecall_callback, libparsec), Cint, (Ptr{parsec_taskpool_t}, Ptr{Cvoid}), tp, cb_data)
end

function parsec_argv_append(argc, argv, arg)
    ccall((:parsec_argv_append, libparsec), Cint, (Ptr{Cint}, Ptr{Ptr{Ptr{Cchar}}}, Ptr{Cchar}), argc, argv, arg)
end

function parsec_argv_append_nosize(argv, arg)
    ccall((:parsec_argv_append_nosize, libparsec), Cint, (Ptr{Ptr{Ptr{Cchar}}}, Ptr{Cchar}), argv, arg)
end

function parsec_argv_prepend_nosize(argv, arg)
    ccall((:parsec_argv_prepend_nosize, libparsec), Cint, (Ptr{Ptr{Ptr{Cchar}}}, Ptr{Cchar}), argv, arg)
end

function parsec_argv_append_unique_nosize(argv, arg, overwrite)
    ccall((:parsec_argv_append_unique_nosize, libparsec), Cint, (Ptr{Ptr{Ptr{Cchar}}}, Ptr{Cchar}, Bool), argv, arg, overwrite)
end

function parsec_argv_free(argv)
    ccall((:parsec_argv_free, libparsec), Cvoid, (Ptr{Ptr{Cchar}},), argv)
end

function parsec_argv_split(src_string, delimiter)
    ccall((:parsec_argv_split, libparsec), Ptr{Ptr{Cchar}}, (Ptr{Cchar}, Cint), src_string, delimiter)
end

function parsec_argv_split_with_empty(src_string, delimiter)
    ccall((:parsec_argv_split_with_empty, libparsec), Ptr{Ptr{Cchar}}, (Ptr{Cchar}, Cint), src_string, delimiter)
end

function parsec_argv_count(argv)
    ccall((:parsec_argv_count, libparsec), Cint, (Ptr{Ptr{Cchar}},), argv)
end

function parsec_argv_join(argv, delimiter)
    ccall((:parsec_argv_join, libparsec), Ptr{Cchar}, (Ptr{Ptr{Cchar}}, Cint), argv, delimiter)
end

function parsec_argv_join_range(argv, start, _end, delimiter)
    ccall((:parsec_argv_join_range, libparsec), Ptr{Cchar}, (Ptr{Ptr{Cchar}}, Csize_t, Csize_t, Cint), argv, start, _end, delimiter)
end

function parsec_argv_len(argv)
    ccall((:parsec_argv_len, libparsec), Csize_t, (Ptr{Ptr{Cchar}},), argv)
end

function parsec_argv_copy(argv)
    ccall((:parsec_argv_copy, libparsec), Ptr{Ptr{Cchar}}, (Ptr{Ptr{Cchar}},), argv)
end

function parsec_argv_delete(argc, argv, start, num_to_delete)
    ccall((:parsec_argv_delete, libparsec), Cint, (Ptr{Cint}, Ptr{Ptr{Ptr{Cchar}}}, Cint, Cint), argc, argv, start, num_to_delete)
end

function parsec_argv_insert(target, start, source)
    ccall((:parsec_argv_insert, libparsec), Cint, (Ptr{Ptr{Ptr{Cchar}}}, Cint, Ptr{Ptr{Cchar}}), target, start, source)
end

function parsec_argv_insert_element(target, location, source)
    ccall((:parsec_argv_insert_element, libparsec), Cint, (Ptr{Ptr{Ptr{Cchar}}}, Cint, Ptr{Cchar}), target, location, source)
end

@cenum parsec_mca_param_type_t::Int32 begin
    PARSEC_MCA_PARAM_ERROR = -1
    PARSEC_MCA_PARAM_TYPE_INT = 0
    PARSEC_MCA_PARAM_TYPE_SIZET = 1
    PARSEC_MCA_PARAM_TYPE_STRING = 2
    PARSEC_MCA_PARAM_TYPE_MAX = 3
end

@cenum parsec_mca_param_source_t::UInt32 begin
    MCA_PARAM_SOURCE_DEFAULT = 0
    MCA_PARAM_SOURCE_ENV = 1
    MCA_PARAM_SOURCE_FILE = 2
    MCA_PARAM_SOURCE_OVERRIDE = 3
    MCA_PARAM_SOURCE_MAX = 4
end

struct parsec_mca_param_info_t
    super::parsec_list_item_t
    mbpp_index::Cint
    mbpp_type::parsec_mca_param_type_t
    mbpp_type_name::Ptr{Cchar}
    mbpp_component_name::Ptr{Cchar}
    mbpp_param_name::Ptr{Cchar}
    mbpp_full_name::Ptr{Cchar}
    mbpp_deprecated::Bool
    mbpp_synonyms::Ptr{Ptr{parsec_mca_param_info_t}}
    mbpp_synonyms_len::Cint
    mbpp_synonym_parent::Ptr{parsec_mca_param_info_t}
    mbpp_internal::Bool
    mbpp_read_only::Bool
    mbpp_help_msg::Ptr{Cchar}
end

function parsec_mca_param_init()
    ccall((:parsec_mca_param_init, libparsec), Cint, ())
end

function parsec_mca_param_recache_files()
    ccall((:parsec_mca_param_recache_files, libparsec), Cint, ())
end

function parsec_mca_param_reg_int_name(type, param_name, help_msg, internal, read_only, default_value, current_value)
    ccall((:parsec_mca_param_reg_int_name, libparsec), Cint, (Ptr{Cchar}, Ptr{Cchar}, Ptr{Cchar}, Bool, Bool, Cint, Ptr{Cint}), type, param_name, help_msg, internal, read_only, default_value, current_value)
end

function parsec_mca_param_reg_sizet_name(type, param_name, help_msg, internal, read_only, default_value, current_value)
    ccall((:parsec_mca_param_reg_sizet_name, libparsec), Cint, (Ptr{Cchar}, Ptr{Cchar}, Ptr{Cchar}, Bool, Bool, Csize_t, Ptr{Csize_t}), type, param_name, help_msg, internal, read_only, default_value, current_value)
end

function parsec_mca_param_reg_string_name(type, param_name, help_msg, internal, read_only, default_value, current_value)
    ccall((:parsec_mca_param_reg_string_name, libparsec), Cint, (Ptr{Cchar}, Ptr{Cchar}, Ptr{Cchar}, Bool, Bool, Ptr{Cchar}, Ptr{Ptr{Cchar}}), type, param_name, help_msg, internal, read_only, default_value, current_value)
end

function parsec_mca_param_reg_syn_name(original_index, syn_type, syn_param_name, deprecated)
    ccall((:parsec_mca_param_reg_syn_name, libparsec), Cint, (Cint, Ptr{Cchar}, Ptr{Cchar}, Bool), original_index, syn_type, syn_param_name, deprecated)
end

function parsec_mca_param_deregister(index)
    ccall((:parsec_mca_param_deregister, libparsec), Cint, (Cint,), index)
end

function parsec_mca_param_lookup_int(index, value)
    ccall((:parsec_mca_param_lookup_int, libparsec), Cint, (Cint, Ptr{Cint}), index, value)
end

function parsec_mca_param_lookup_sizet(index, value)
    ccall((:parsec_mca_param_lookup_sizet, libparsec), Cint, (Cint, Ptr{Csize_t}), index, value)
end

function parsec_mca_param_lookup_string(index, value)
    ccall((:parsec_mca_param_lookup_string, libparsec), Cint, (Cint, Ptr{Ptr{Cchar}}), index, value)
end

function parsec_mca_param_lookup_source(index, source, source_file)
    ccall((:parsec_mca_param_lookup_source, libparsec), Cint, (Cint, Ptr{parsec_mca_param_source_t}, Ptr{Ptr{Cchar}}), index, source, source_file)
end

function parsec_mca_param_set_int(index, value)
    ccall((:parsec_mca_param_set_int, libparsec), Cint, (Cint, Cint), index, value)
end

function parsec_mca_param_set_sizet(index, value)
    ccall((:parsec_mca_param_set_sizet, libparsec), Cint, (Cint, Csize_t), index, value)
end

function parsec_mca_param_set_string(index, value)
    ccall((:parsec_mca_param_set_string, libparsec), Cint, (Cint, Ptr{Cchar}), index, value)
end

function parsec_mca_param_unset(index)
    ccall((:parsec_mca_param_unset, libparsec), Cint, (Cint,), index)
end

function parsec_mca_param_env_var(param_name)
    ccall((:parsec_mca_param_env_var, libparsec), Ptr{Cchar}, (Ptr{Cchar},), param_name)
end

function parsec_mca_param_find(type, component, param)
    ccall((:parsec_mca_param_find, libparsec), Cint, (Ptr{Cchar}, Ptr{Cchar}, Ptr{Cchar}), type, component, param)
end

function parsec_mca_param_find_int_name(type, param_name, env, current_value)
    ccall((:parsec_mca_param_find_int_name, libparsec), Cint, (Ptr{Cchar}, Ptr{Cchar}, Ptr{Ptr{Cchar}}, Ptr{Cint}), type, param_name, env, current_value)
end

function parsec_mca_param_find_sizet_name(type, param_name, env, current_value)
    ccall((:parsec_mca_param_find_sizet_name, libparsec), Cint, (Ptr{Cchar}, Ptr{Cchar}, Ptr{Ptr{Cchar}}, Ptr{Csize_t}), type, param_name, env, current_value)
end

function parsec_mca_param_find_string_name(type, param_name, env, current_value)
    ccall((:parsec_mca_param_find_string_name, libparsec), Cint, (Ptr{Cchar}, Ptr{Cchar}, Ptr{Ptr{Cchar}}, Ptr{Ptr{Cchar}}), type, param_name, env, current_value)
end

function parsec_mca_param_check_exclusive_string(type_a, component_a, param_a, type_b, component_b, param_b)
    ccall((:parsec_mca_param_check_exclusive_string, libparsec), Cint, (Ptr{Cchar}, Ptr{Cchar}, Ptr{Cchar}, Ptr{Cchar}, Ptr{Cchar}, Ptr{Cchar}), type_a, component_a, param_a, type_b, component_b, param_b)
end

function parsec_mca_param_set_internal(index, internal)
    ccall((:parsec_mca_param_set_internal, libparsec), Cint, (Cint, Bool), index, internal)
end

function parsec_mca_param_dump(info, internal)
    ccall((:parsec_mca_param_dump, libparsec), Cint, (Ptr{Ptr{parsec_list_t}}, Bool), info, internal)
end

function parsec_mca_param_build_env(env, num_env, internal)
    ccall((:parsec_mca_param_build_env, libparsec), Cint, (Ptr{Ptr{Ptr{Cchar}}}, Ptr{Cint}, Bool), env, num_env, internal)
end

function parsec_mca_param_dump_release(info)
    ccall((:parsec_mca_param_dump_release, libparsec), Cint, (Ptr{parsec_list_t},), info)
end

function parsec_mca_param_finalize()
    ccall((:parsec_mca_param_finalize, libparsec), Cint, ())
end

function parsec_mca_var_env_name(param_name, env_name)
    ccall((:parsec_mca_var_env_name, libparsec), Cint, (Ptr{Cchar}, Ptr{Ptr{Cchar}}), param_name, env_name)
end

function parsec_mca_show_mca_params(info, type, component, pretty_print)
    ccall((:parsec_mca_show_mca_params, libparsec), Cvoid, (Ptr{parsec_list_t}, Ptr{Cchar}, Ptr{Cchar}, Bool), info, type, component, pretty_print)
end

function parsec_setenv_mca_param(param, value, env)
    ccall((:parsec_setenv_mca_param, libparsec), Cvoid, (Ptr{Cchar}, Ptr{Cchar}, Ptr{Ptr{Ptr{Cchar}}}), param, value, env)
end

struct parsec_cmd_line_t
    super::parsec_object_t
    lcl_mutex::parsec_atomic_lock_t
    lcl_options::parsec_list_t
    lcl_argc::Cint
    lcl_argv::Ptr{Ptr{Cchar}}
    lcl_params::parsec_list_t
    lcl_tail_argc::Cint
    lcl_tail_argv::Ptr{Ptr{Cchar}}
end

@cenum parsec_cmd_line_type_t::UInt32 begin
    PARSEC_CMD_LINE_TYPE_NULL = 0
    PARSEC_CMD_LINE_TYPE_STRING = 1
    PARSEC_CMD_LINE_TYPE_INT = 2
    PARSEC_CMD_LINE_TYPE_SIZE_T = 3
    PARSEC_CMD_LINE_TYPE_BOOL = 4
    PARSEC_CMD_LINE_TYPE_MAX = 5
end

struct parsec_cmd_line_init_t
    ocl_mca_param_name::Ptr{Cchar}
    ocl_cmd_short_name::Cchar
    ocl_cmd_single_dash_name::Ptr{Cchar}
    ocl_cmd_long_name::Ptr{Cchar}
    ocl_num_params::Cint
    ocl_variable_dest::Ptr{Cvoid}
    ocl_variable_type::parsec_cmd_line_type_t
    ocl_description::Ptr{Cchar}
end

function parsec_cmd_line_create(cmd, table)
    ccall((:parsec_cmd_line_create, libparsec), Cint, (Ptr{parsec_cmd_line_t}, Ptr{parsec_cmd_line_init_t}), cmd, table)
end

function parsec_cmd_line_make_opt_mca(cmd, entry)
    ccall((:parsec_cmd_line_make_opt_mca, libparsec), Cint, (Ptr{parsec_cmd_line_t}, parsec_cmd_line_init_t), cmd, entry)
end

function parsec_cmd_line_make_opt3(cmd, short_name, sd_name, long_name, num_params, desc)
    ccall((:parsec_cmd_line_make_opt3, libparsec), Cint, (Ptr{parsec_cmd_line_t}, Cchar, Ptr{Cchar}, Ptr{Cchar}, Cint, Ptr{Cchar}), cmd, short_name, sd_name, long_name, num_params, desc)
end

function parsec_cmd_line_parse(cmd, ignore_unknown, argc, argv)
    ccall((:parsec_cmd_line_parse, libparsec), Cint, (Ptr{parsec_cmd_line_t}, Bool, Cint, Ptr{Ptr{Cchar}}), cmd, ignore_unknown, argc, argv)
end

function parsec_cmd_line_get_usage_msg(cmd)
    ccall((:parsec_cmd_line_get_usage_msg, libparsec), Ptr{Cchar}, (Ptr{parsec_cmd_line_t},), cmd)
end

function parsec_cmd_line_is_taken(cmd, opt)
    ccall((:parsec_cmd_line_is_taken, libparsec), Bool, (Ptr{parsec_cmd_line_t}, Ptr{Cchar}), cmd, opt)
end

function parsec_cmd_line_get_argc(cmd)
    ccall((:parsec_cmd_line_get_argc, libparsec), Cint, (Ptr{parsec_cmd_line_t},), cmd)
end

function parsec_cmd_line_get_argv(cmd, index)
    ccall((:parsec_cmd_line_get_argv, libparsec), Ptr{Cchar}, (Ptr{parsec_cmd_line_t}, Cint), cmd, index)
end

function parsec_cmd_line_get_ninsts(cmd, opt)
    ccall((:parsec_cmd_line_get_ninsts, libparsec), Cint, (Ptr{parsec_cmd_line_t}, Ptr{Cchar}), cmd, opt)
end

function parsec_cmd_line_get_param(cmd, opt, instance_num, param_num)
    ccall((:parsec_cmd_line_get_param, libparsec), Ptr{Cchar}, (Ptr{parsec_cmd_line_t}, Ptr{Cchar}, Cint, Cint), cmd, opt, instance_num, param_num)
end

function parsec_cmd_line_get_tail(cmd, tailc, tailv)
    ccall((:parsec_cmd_line_get_tail, libparsec), Cint, (Ptr{parsec_cmd_line_t}, Ptr{Cint}, Ptr{Ptr{Ptr{Cchar}}}), cmd, tailc, tailv)
end

function parsec_mca_cmd_line_setup(cmd)
    ccall((:parsec_mca_cmd_line_setup, libparsec), Cint, (Ptr{parsec_cmd_line_t},), cmd)
end

function parsec_mca_cmd_line_process_args(cmd, context_env, global_env)
    ccall((:parsec_mca_cmd_line_process_args, libparsec), Cint, (Ptr{parsec_cmd_line_t}, Ptr{Ptr{Ptr{Cchar}}}, Ptr{Ptr{Ptr{Cchar}}}), cmd, context_env, global_env)
end

function parsec_environ_merge(minor, major)
    ccall((:parsec_environ_merge, libparsec), Ptr{Ptr{Cchar}}, (Ptr{Ptr{Cchar}}, Ptr{Ptr{Cchar}}), minor, major)
end

function parsec_setenv(name, value, overwrite, env)
    ccall((:parsec_setenv, libparsec), Cint, (Ptr{Cchar}, Ptr{Cchar}, Bool, Ptr{Ptr{Ptr{Cchar}}}), name, value, overwrite, env)
end

function parsec_unsetenv(name, env)
    ccall((:parsec_unsetenv, libparsec), Cint, (Ptr{Cchar}, Ptr{Ptr{Ptr{Cchar}}}), name, env)
end

function parsec_home_directory()
    ccall((:parsec_home_directory, libparsec), Ptr{Cchar}, ())
end

function parsec_tmp_directory()
    ccall((:parsec_tmp_directory, libparsec), Ptr{Cchar}, ())
end

function parsec_process_name()
    ccall((:parsec_process_name, libparsec), Ptr{Cchar}, ())
end

function parsec_show_help_init()
    ccall((:parsec_show_help_init, libparsec), Cint, ())
end

function parsec_show_help_finalize()
    ccall((:parsec_show_help_finalize, libparsec), Cint, ())
end

# typedef int ( * parsec_show_help_fn_t ) ( const char * filename , const char * topic , int want_error_header , ... )
const parsec_show_help_fn_t = Ptr{Cvoid}

# typedef int ( * parsec_show_vhelp_fn_t ) ( const char * filename , const char * topic , int want_error_header , va_list ap )
const parsec_show_vhelp_fn_t = Ptr{Cvoid}

function parsec_show_help_add_dir(directory)
    ccall((:parsec_show_help_add_dir, libparsec), Cint, (Ptr{Cchar},), directory)
end

# typedef void ( parsec_rbtree_visitor_cb ) ( parsec_rbtree_node_t * , void * )
const parsec_rbtree_visitor_cb = Cvoid

function parsec_rbtree_init(tree, compare_offset)
    ccall((:parsec_rbtree_init, libparsec), Cvoid, (Ptr{parsec_rbtree_t}, Csize_t), tree, compare_offset)
end

function parsec_rbtree_fini(tree)
    ccall((:parsec_rbtree_fini, libparsec), Cvoid, (Ptr{parsec_rbtree_t},), tree)
end

function parsec_rbtree_insert(tree, node)
    ccall((:parsec_rbtree_insert, libparsec), Cvoid, (Ptr{parsec_rbtree_t}, Ptr{parsec_rbtree_node_t}), tree, node)
end

function parsec_rbtree_minimum(tree, x)
    ccall((:parsec_rbtree_minimum, libparsec), Ptr{parsec_rbtree_node_t}, (Ptr{parsec_rbtree_t}, Ptr{parsec_rbtree_node_t}), tree, x)
end

function parsec_rbtree_remove(tree, z)
    ccall((:parsec_rbtree_remove, libparsec), Cvoid, (Ptr{parsec_rbtree_t}, Ptr{parsec_rbtree_node_t}), tree, z)
end

function parsec_rbtree_find(tree, data)
    ccall((:parsec_rbtree_find, libparsec), Ptr{parsec_rbtree_node_t}, (Ptr{parsec_rbtree_t}, Cint), tree, data)
end

function parsec_rbtree_find_or_larger(tree, data)
    ccall((:parsec_rbtree_find_or_larger, libparsec), Ptr{parsec_rbtree_node_t}, (Ptr{parsec_rbtree_t}, Cint), tree, data)
end

function parsec_rbtree_update_node(tree, node, newdata)
    ccall((:parsec_rbtree_update_node, libparsec), Cint, (Ptr{parsec_rbtree_t}, Ptr{parsec_rbtree_node_t}, Cint), tree, node, newdata)
end

function parsec_rbtree_foreach(tree, fn, cbdata)
    ccall((:parsec_rbtree_foreach, libparsec), Cvoid, (Ptr{parsec_rbtree_t}, Ptr{parsec_rbtree_visitor_cb}, Ptr{Cvoid}), tree, fn, cbdata)
end

const zone_malloc_t = zone_malloc_s

function zone_malloc_init(base_ptr, _max_segment, _unit_size)
    ccall((:zone_malloc_init, libparsec), Ptr{zone_malloc_t}, (Ptr{Cvoid}, Cint, Csize_t), base_ptr, _max_segment, _unit_size)
end

function zone_malloc_fini(gdata)
    ccall((:zone_malloc_fini, libparsec), Ptr{Cvoid}, (Ptr{Ptr{zone_malloc_t}},), gdata)
end

function zone_malloc(gdata, size)
    ccall((:zone_malloc, libparsec), Ptr{Cvoid}, (Ptr{zone_malloc_t}, Csize_t), gdata, size)
end

function zone_free(gdata, add)
    ccall((:zone_free, libparsec), Cvoid, (Ptr{zone_malloc_t}, Ptr{Cvoid}), gdata, add)
end

function zone_in_use(gdata)
    ccall((:zone_in_use, libparsec), Csize_t, (Ptr{zone_malloc_t},), gdata)
end

function zone_debug(gdata, level, output_id, prefix)
    ccall((:zone_debug, libparsec), Csize_t, (Ptr{zone_malloc_t}, Cint, Cint, Ptr{Cchar}), gdata, level, output_id, prefix)
end

function parsec_hwloc_master_id(level, processor_id)
    ccall((:parsec_hwloc_master_id, libparsec), Cint, (Cint, Cint), level, processor_id)
end

function parsec_hwloc_nb_cores(level, master_id)
    ccall((:parsec_hwloc_nb_cores, libparsec), Cuint, (Cint, Cint), level, master_id)
end

function parsec_hwloc_nb_levels()
    ccall((:parsec_hwloc_nb_levels, libparsec), Cint, ())
end

function parsec_hwloc_cache_size(level, master_id)
    ccall((:parsec_hwloc_cache_size, libparsec), Csize_t, (Cuint, Cint), level, master_id)
end

function parsec_hwloc_distance(id1, id2)
    ccall((:parsec_hwloc_distance, libparsec), Cint, (Cint, Cint), id1, id2)
end

function parsec_hwloc_init()
    ccall((:parsec_hwloc_init, libparsec), Cint, ())
end

function parsec_hwloc_fini()
    ccall((:parsec_hwloc_fini, libparsec), Cint, ())
end

# no prototype is found for this function at parsec_hwloc.h:112:12, please use with caution
function parsec_hwloc_nb_real_cores()
    ccall((:parsec_hwloc_nb_real_cores, libparsec), Cint, ())
end

function parsec_hwloc_bind_on_core_index(cpu_index, ht_index)
    ccall((:parsec_hwloc_bind_on_core_index, libparsec), Cint, (Cint, Cint), cpu_index, ht_index)
end

function parsec_hwloc_socket_id(core_id)
    ccall((:parsec_hwloc_socket_id, libparsec), Cint, (Cint,), core_id)
end

function parsec_hwloc_numa_id(core_id)
    ccall((:parsec_hwloc_numa_id, libparsec), Cint, (Cint,), core_id)
end

# no prototype is found for this function at parsec_hwloc.h:133:5, please use with caution
function parsec_hwloc_core_first_hrwd_ancestor_depth()
    ccall((:parsec_hwloc_core_first_hrwd_ancestor_depth, libparsec), Cint, ())
end

function parsec_hwloc_get_nb_objects(level)
    ccall((:parsec_hwloc_get_nb_objects, libparsec), Cint, (Cint,), level)
end

function parsec_hwloc_nb_cores_per_obj(level, index)
    ccall((:parsec_hwloc_nb_cores_per_obj, libparsec), Cuint, (Cint, Cint), level, index)
end

function parsec_hwloc_export_topology(buflen, xmlbuffer)
    ccall((:parsec_hwloc_export_topology, libparsec), Cint, (Ptr{Cint}, Ptr{Ptr{Cchar}}), buflen, xmlbuffer)
end

function parsec_hwloc_free_xml_buffer(xmlbuffer)
    ccall((:parsec_hwloc_free_xml_buffer, libparsec), Cvoid, (Ptr{Cchar},), xmlbuffer)
end

function parsec_hwloc_bind_on_mask_index(mask_index)
    ccall((:parsec_hwloc_bind_on_mask_index, libparsec), Cint, (hwloc_cpuset_t,), mask_index)
end

function parsec_hwloc_cpuset_per_obj(level, index)
    ccall((:parsec_hwloc_cpuset_per_obj, libparsec), hwloc_cpuset_t, (Cint, Cint), level, index)
end

function parsec_hwloc_get_binding(cpuset, flag)
    ccall((:parsec_hwloc_get_binding, libparsec), Ptr{Cchar}, (Ptr{hwloc_cpuset_t}, Cint), cpuset, flag)
end

function parsec_hwloc_get_ht()
    ccall((:parsec_hwloc_get_ht, libparsec), Cint, ())
end

function parsec_hwloc_cpuset_convert_to_system(cpuset)
    ccall((:parsec_hwloc_cpuset_convert_to_system, libparsec), hwloc_cpuset_t, (hwloc_cpuset_t,), cpuset)
end

function parsec_hwloc_convert_cpuset(convert_to_system, cpuset)
    ccall((:parsec_hwloc_convert_cpuset, libparsec), Ptr{Cchar}, (Cint, hwloc_cpuset_t), convert_to_system, cpuset)
end

function parsec_vpmap_init(optarg, nb_cores)
    ccall((:parsec_vpmap_init, libparsec), Cint, (Ptr{Cchar}, Cint), optarg, nb_cores)
end

function parsec_vpmap_fini()
    ccall((:parsec_vpmap_fini, libparsec), Cvoid, ())
end

function parsec_vpmap_get_nb_vp()
    ccall((:parsec_vpmap_get_nb_vp, libparsec), Cint, ())
end

function parsec_vpmap_get_nb_total_threads()
    ccall((:parsec_vpmap_get_nb_total_threads, libparsec), Cint, ())
end

function parsec_vpmap_get_vp_threads(vp)
    ccall((:parsec_vpmap_get_vp_threads, libparsec), Cint, (Cint,), vp)
end

function parsec_vpmap_get_vp_thread_cores(vp, thread)
    ccall((:parsec_vpmap_get_vp_thread_cores, libparsec), Cint, (Cint, Cint), vp, thread)
end

function parsec_vpmap_get_vp_thread_affinity(vp, thread, ht)
    ccall((:parsec_vpmap_get_vp_thread_affinity, libparsec), hwloc_cpuset_t, (Cint, Cint, Ptr{Cint}), vp, thread, ht)
end

function parsec_vpmap_display_map()
    ccall((:parsec_vpmap_display_map, libparsec), Cvoid, ())
end

struct var"##Ctag#591"
    task::remote_dep_wire_get_t
    peer::Cint
    remote_memory_handle::parsec_ce_mem_reg_handle_t
end
function Base.getproperty(x::Ptr{var"##Ctag#591"}, f::Symbol)
    f === :task && return Ptr{remote_dep_wire_get_t}(x + 0)
    f === :peer && return Ptr{Cint}(x + 40)
    f === :remote_memory_handle && return Ptr{parsec_ce_mem_reg_handle_t}(x + 48)
    return getfield(x, f)
end

function Base.getproperty(x::var"##Ctag#591", f::Symbol)
    r = Ref{var"##Ctag#591"}(x)
    ptr = Base.unsafe_convert(Ptr{var"##Ctag#591"}, r)
    fptr = getproperty(ptr, f)
    GC.@preserve r unsafe_load(fptr)
end

function Base.setproperty!(x::Ptr{var"##Ctag#591"}, f::Symbol, v)
    unsafe_store!(getproperty(x, f), v)
end


struct var"##Ctag#592"
    deps::Ptr{parsec_remote_deps_t}
end
function Base.getproperty(x::Ptr{var"##Ctag#592"}, f::Symbol)
    f === :deps && return Ptr{Ptr{parsec_remote_deps_t}}(x + 0)
    return getfield(x, f)
end

function Base.getproperty(x::var"##Ctag#592", f::Symbol)
    r = Ref{var"##Ctag#592"}(x)
    ptr = Base.unsafe_convert(Ptr{var"##Ctag#592"}, r)
    fptr = getproperty(ptr, f)
    GC.@preserve r unsafe_load(fptr)
end

function Base.setproperty!(x::Ptr{var"##Ctag#592"}, f::Symbol, v)
    unsafe_store!(getproperty(x, f), v)
end


struct var"##Ctag#593"
    enable::Cint
end
function Base.getproperty(x::Ptr{var"##Ctag#593"}, f::Symbol)
    f === :enable && return Ptr{Cint}(x + 0)
    return getfield(x, f)
end

function Base.getproperty(x::var"##Ctag#593", f::Symbol)
    r = Ref{var"##Ctag#593"}(x)
    ptr = Base.unsafe_convert(Ptr{var"##Ctag#593"}, r)
    fptr = getproperty(ptr, f)
    GC.@preserve r unsafe_load(fptr)
end

function Base.setproperty!(x::Ptr{var"##Ctag#593"}, f::Symbol, v)
    unsafe_store!(getproperty(x, f), v)
end


struct var"##Ctag#594"
    tp::Ptr{parsec_taskpool_t}
end
function Base.getproperty(x::Ptr{var"##Ctag#594"}, f::Symbol)
    f === :tp && return Ptr{Ptr{parsec_taskpool_t}}(x + 0)
    return getfield(x, f)
end

function Base.getproperty(x::var"##Ctag#594", f::Symbol)
    r = Ref{var"##Ctag#594"}(x)
    ptr = Base.unsafe_convert(Ptr{var"##Ctag#594"}, r)
    fptr = getproperty(ptr, f)
    GC.@preserve r unsafe_load(fptr)
end

function Base.setproperty!(x::Ptr{var"##Ctag#594"}, f::Symbol, v)
    unsafe_store!(getproperty(x, f), v)
end


struct var"##Ctag#595"
    taskpool::Ptr{parsec_taskpool_t}
    source::Ptr{parsec_data_copy_t}
    destination::Ptr{parsec_data_copy_t}
    layout::parsec_dep_type_description_t
end
function Base.getproperty(x::Ptr{var"##Ctag#595"}, f::Symbol)
    f === :taskpool && return Ptr{Ptr{parsec_taskpool_t}}(x + 0)
    f === :source && return Ptr{Ptr{parsec_data_copy_t}}(x + 8)
    f === :destination && return Ptr{Ptr{parsec_data_copy_t}}(x + 16)
    f === :layout && return Ptr{parsec_dep_type_description_t}(x + 24)
    return getfield(x, f)
end

function Base.getproperty(x::var"##Ctag#595", f::Symbol)
    r = Ref{var"##Ctag#595"}(x)
    ptr = Base.unsafe_convert(Ptr{var"##Ctag#595"}, r)
    fptr = getproperty(ptr, f)
    GC.@preserve r unsafe_load(fptr)
end

function Base.setproperty!(x::Ptr{var"##Ctag#595"}, f::Symbol, v)
    unsafe_store!(getproperty(x, f), v)
end


struct var"##Ctag#596"
    taskpool::Ptr{parsec_taskpool_t}
    source::Ptr{parsec_data_copy_t}
    destination::Ptr{parsec_data_copy_t}
    layout::parsec_dep_type_description_t
    task::Ptr{parsec_task_t}
    future::Ptr{parsec_datacopy_future_t}
    dt::Ptr{parsec_reshape_promise_description_t}
end
function Base.getproperty(x::Ptr{var"##Ctag#596"}, f::Symbol)
    f === :taskpool && return Ptr{Ptr{parsec_taskpool_t}}(x + 0)
    f === :source && return Ptr{Ptr{parsec_data_copy_t}}(x + 8)
    f === :destination && return Ptr{Ptr{parsec_data_copy_t}}(x + 16)
    f === :layout && return Ptr{parsec_dep_type_description_t}(x + 24)
    f === :task && return Ptr{Ptr{parsec_task_t}}(x + 80)
    f === :future && return Ptr{Ptr{parsec_datacopy_future_t}}(x + 88)
    f === :dt && return Ptr{Ptr{parsec_reshape_promise_description_t}}(x + 96)
    return getfield(x, f)
end

function Base.getproperty(x::var"##Ctag#596", f::Symbol)
    r = Ref{var"##Ctag#596"}(x)
    ptr = Base.unsafe_convert(Ptr{var"##Ctag#596"}, r)
    fptr = getproperty(ptr, f)
    GC.@preserve r unsafe_load(fptr)
end

function Base.setproperty!(x::Ptr{var"##Ctag#596"}, f::Symbol, v)
    unsafe_store!(getproperty(x, f), v)
end


struct __pthread_mutex_s
    __lock::Cint
    __count::Cuint
    __owner::Cint
    __nusers::Cuint
    __kind::Cint
    __spins::Cint
    __list::__pthread_list_t
end

struct var"##Ctag#597"
    __lock::Cint
    __futex::Cuint
    __total_seq::Culonglong
    __wakeup_seq::Culonglong
    __woken_seq::Culonglong
    __mutex::Ptr{Cvoid}
    __nwaiters::Cuint
    __broadcast_seq::Cuint
end
function Base.getproperty(x::Ptr{var"##Ctag#597"}, f::Symbol)
    f === :__lock && return Ptr{Cint}(x + 0)
    f === :__futex && return Ptr{Cuint}(x + 4)
    f === :__total_seq && return Ptr{Culonglong}(x + 8)
    f === :__wakeup_seq && return Ptr{Culonglong}(x + 16)
    f === :__woken_seq && return Ptr{Culonglong}(x + 24)
    f === :__mutex && return Ptr{Ptr{Cvoid}}(x + 32)
    f === :__nwaiters && return Ptr{Cuint}(x + 40)
    f === :__broadcast_seq && return Ptr{Cuint}(x + 44)
    return getfield(x, f)
end

function Base.getproperty(x::var"##Ctag#597", f::Symbol)
    r = Ref{var"##Ctag#597"}(x)
    ptr = Base.unsafe_convert(Ptr{var"##Ctag#597"}, r)
    fptr = getproperty(ptr, f)
    GC.@preserve r unsafe_load(fptr)
end

function Base.setproperty!(x::Ptr{var"##Ctag#597"}, f::Symbol, v)
    unsafe_store!(getproperty(x, f), v)
end


struct var"##Ctag#601"
    data::NTuple{8, UInt8}
end

function Base.getproperty(x::Ptr{var"##Ctag#601"}, f::Symbol)
    f === :cst && return Ptr{Cint}(x + 0)
    f === :expr && return Ptr{Ptr{parsec_expr_s}}(x + 0)
    return getfield(x, f)
end

function Base.getproperty(x::var"##Ctag#601", f::Symbol)
    r = Ref{var"##Ctag#601"}(x)
    ptr = Base.unsafe_convert(Ptr{var"##Ctag#601"}, r)
    fptr = getproperty(ptr, f)
    GC.@preserve r unsafe_load(fptr)
end

function Base.setproperty!(x::Ptr{var"##Ctag#601"}, f::Symbol, v)
    unsafe_store!(getproperty(x, f), v)
end

function Base.propertynames(x::var"##Ctag#601", private::Bool = false)
    (:cst, :expr, if private
            fieldnames(typeof(x))
        else
            ()
        end...)
end

struct var"##Ctag#600"
    data::NTuple{24, UInt8}
end

function Base.getproperty(x::Ptr{var"##Ctag#600"}, f::Symbol)
    f === :op1 && return Ptr{Ptr{parsec_expr_s}}(x + 0)
    f === :op2 && return Ptr{Ptr{parsec_expr_s}}(x + 8)
    f === :increment && return Ptr{var"##Ctag#601"}(x + 16)
    return getfield(x, f)
end

function Base.getproperty(x::var"##Ctag#600", f::Symbol)
    r = Ref{var"##Ctag#600"}(x)
    ptr = Base.unsafe_convert(Ptr{var"##Ctag#600"}, r)
    fptr = getproperty(ptr, f)
    GC.@preserve r unsafe_load(fptr)
end

function Base.setproperty!(x::Ptr{var"##Ctag#600"}, f::Symbol, v)
    unsafe_store!(getproperty(x, f), v)
end

function Base.propertynames(x::var"##Ctag#600", private::Bool = false)
    (:op1, :op2, :increment, if private
            fieldnames(typeof(x))
        else
            ()
        end...)
end

struct var"##Ctag#602"
    data::NTuple{16, UInt8}
end

function Base.getproperty(x::Ptr{var"##Ctag#602"}, f::Symbol)
    f === :type && return Ptr{parsec_return_type_t}(x + 0)
    f === :func && return Ptr{var"##Ctag#590"}(x + 8)
    return getfield(x, f)
end

function Base.getproperty(x::var"##Ctag#602", f::Symbol)
    r = Ref{var"##Ctag#602"}(x)
    ptr = Base.unsafe_convert(Ptr{var"##Ctag#602"}, r)
    fptr = getproperty(ptr, f)
    GC.@preserve r unsafe_load(fptr)
end

function Base.setproperty!(x::Ptr{var"##Ctag#602"}, f::Symbol, v)
    unsafe_store!(getproperty(x, f), v)
end

function Base.propertynames(x::var"##Ctag#602", private::Bool = false)
    (:type, :func, if private
            fieldnames(typeof(x))
        else
            ()
        end...)
end

struct var"##Ctag#603"
    data::NTuple{8, UInt8}
end

function Base.getproperty(x::Ptr{var"##Ctag#603"}, f::Symbol)
    f === :inline_func_int32 && return Ptr{parsec_expr_op_int32_inline_func_t}(x + 0)
    f === :inline_func_int64 && return Ptr{parsec_expr_op_int64_inline_func_t}(x + 0)
    f === :inline_func_float && return Ptr{parsec_expr_op_float_inline_func_t}(x + 0)
    f === :inline_func_double && return Ptr{parsec_expr_op_double_inline_func_t}(x + 0)
    return getfield(x, f)
end

function Base.getproperty(x::var"##Ctag#603", f::Symbol)
    r = Ref{var"##Ctag#603"}(x)
    ptr = Base.unsafe_convert(Ptr{var"##Ctag#603"}, r)
    fptr = getproperty(ptr, f)
    GC.@preserve r unsafe_load(fptr)
end

function Base.setproperty!(x::Ptr{var"##Ctag#603"}, f::Symbol, v)
    unsafe_store!(getproperty(x, f), v)
end

function Base.propertynames(x::var"##Ctag#603", private::Bool = false)
    (:inline_func_int32, :inline_func_int64, :inline_func_float, :inline_func_double, if private
            fieldnames(typeof(x))
        else
            ()
        end...)
end

const PARSEC_VERSION_MAJOR = 4

const PARSEC_VERSION_MINOR = 1

const PARSEC_VERSION_RELEASE = 0

const PARSEC_DIST_SHORT_LIMIT = 1

const PARSEC_HAVE_DEV_CAPABILITY_BATCH = 1

const PARSEC_LIB_CUDA_PREFIX = "."

const PARSEC_LIB_HIP_PREFIX = "."

const PARSEC_LIB_LEVEL_ZERO_PREFIX = "."

const PARSEC_SIZEOF_VOID_P = 8

const PARSEC_SIZEOF_SIZE_T = 8

const MAX_LOCAL_COUNT = 20

const MAX_PARAM_COUNT = 20

const MAX_DEP_IN_COUNT = 10

const MAX_DEP_OUT_COUNT = 10

# Skipping MacroDefinition: PARSEC_RESTRICT restrict

const RDEP_MSG_SHORT_LIMIT = PARSEC_DIST_SHORT_LIMIT * 1024

const MAX_TASK_STRLEN = 128

const PARSEC_MAX_DEVICE_NAME_LEN = 64

const PARSEC_PATH_SEP = "/"

const PARSEC_ENV_SEP = Cchar(':')

const parsec_obj_update = parsec_obj_update_not_inline

const parsec_list_prepend = parsec_list_push_front

const parsec_list_append = parsec_list_push_back

# Skipping MacroDefinition: _HEAD ( LIST ) ( ( LIST ) -> ghost_element . list_next )

# Skipping MacroDefinition: _TAIL ( LIST ) ( ( LIST ) -> ghost_element . list_prev )

# Skipping MacroDefinition: _GHOST ( LIST ) ( & ( ( list ) -> ghost_element ) )

# Skipping MacroDefinition: _RET_NULL_GHOST ( LIST , ITEM ) do { if ( _GHOST ( LIST ) != ( ITEM ) ) { PARSEC_ITEM_DETACH ( ITEM ) ; return ( ITEM ) ; } return NULL ; \
#} while ( 0 )

const PARSEC_HOOK_RETURN_RESHAPE_DONE = 1

const PARSEC_HOOK_RETURN_DONE_NO_RESHAPE = 0

const PARSEC_ERR_BASE = 0

const PARSEC_ERR_MAX = PARSEC_ERR_BASE - 100

const PARSEC_DATATYPE_NULL = MPI_DATATYPE_NULL

const PARSEC_DATATYPE_PACKED = MPI_PACKED

const parsec_datatype_int_t = MPI_INT

const parsec_datatype_int8_t = MPI_INT8_T

const parsec_datatype_int16_t = MPI_INT16_T

const parsec_datatype_int32_t = MPI_INT32_T

const parsec_datatype_int64_t = MPI_INT64_T

const parsec_datatype_uint8_t = MPI_UINT8_T

const parsec_datatype_uint16_t = MPI_UINT16_T

const parsec_datatype_uint32_t = MPI_UINT32_T

const parsec_datatype_uint64_t = MPI_UINT64_T

const parsec_datatype_float_t = MPI_FLOAT

const parsec_datatype_double_t = MPI_DOUBLE

const parsec_datatype_complex_t = MPI_C_COMPLEX

const parsec_datatype_double_complex_t = MPI_C_DOUBLE_COMPLEX

const PARSEC_DATA_COHERENCY_INVALID = parsec_data_coherency_t(0x00)

const PARSEC_DATA_COHERENCY_OWNED = parsec_data_coherency_t(0x01)

const PARSEC_DATA_COHERENCY_EXCLUSIVE = parsec_data_coherency_t(0x02)

const PARSEC_DATA_COHERENCY_SHARED = parsec_data_coherency_t(0x04)

const PARSEC_DATA_STATUS_NOT_TRANSFER = parsec_data_status_t(0x00)

const PARSEC_DATA_STATUS_UNDER_TRANSFER = parsec_data_status_t(0x01)

const PARSEC_DATA_STATUS_COMPLETE_TRANSFER = parsec_data_status_t(0x02)

const PARSEC_DATA_FLAG_ARENA = parsec_data_flag_t(1) << 0

const PARSEC_DATA_FLAG_TRANSIT = parsec_data_flag_t(1) << 1

const PARSEC_DATA_FLAG_CPU_MIRROR_PROTECTED = parsec_data_flag_t(1) << 2

const PARSEC_DATA_FLAG_EVICTED = parsec_data_flag_t(1) << 5

const PARSEC_DATA_FLAG_PARSEC_MANAGED = parsec_data_flag_t(1) << 6

const PARSEC_DATA_FLAG_PARSEC_OWNED = parsec_data_flag_t(1) << 7

const PARSEC_RWLOCK_IMPL_STATE = 1

const PARSEC_RWLOCK_IMPL_TICKET = 2

const PARSEC_RWLOCK_IMPL_2LOCKS = 3

const PARSEC_RWLOCK_IMPL_MYTICKET = 4

const PARSEC_RWLOCK_IMPL = PARSEC_RWLOCK_IMPL_TICKET

# Skipping MacroDefinition: PARSEC_RWLOCK_UNLOCKED { 0 , 0 , 0 , 0 }

const PARSEC_HT_CACHE_LINE = 64

# Skipping MacroDefinition: parsec_hash_table_generic_64bits_key_equal NULL

const PARSEC_MEMORY_STATUS_UNREGISTERED = parsec_memory_registration_status_t(0x00)

const PARSEC_MEMORY_STATUS_REGISTERED = parsec_memory_registration_status_t(0x01)

# Skipping MacroDefinition: PARSEC_LOCAL_DATA_TASK_CLASS_ID ( ( uint8_t ) 0xFF )

const PARSEC_DTD_MAX_PARAMS = 64

const PARSEC_ARENA_ALIGNMENT_64b = 8

# Skipping MacroDefinition: PARSEC_ARENA_ALIGNMENT_INT sizeof ( int )

# Skipping MacroDefinition: PARSEC_ARENA_ALIGNMENT_PTR sizeof ( void * )

const PARSEC_ARENA_ALIGNMENT_SSE = 16

const PARSEC_ARENA_ALIGNMENT_CL1 = 64

# Skipping MacroDefinition: PARSEC_DATA_FUTURE_STATUS_INIT ( ( uint8_t ) 0x01 )

# Skipping MacroDefinition: PARSEC_DATA_FUTURE_STATUS_TRIGGERED ( ( uint8_t ) 0x02 )

# Skipping MacroDefinition: PARSEC_DATA_FUTURE_STATUS_COMPLETED ( ( uint8_t ) 0x04 )

# Skipping MacroDefinition: PARSEC_DATA_CREATE_ON_DEMAND ( ( parsec_data_copy_t * ) ( intptr_t ) (  -1 ) )

const PARSEC_EXPR_OP_RANGE_CST_INCREMENT = 24

const PARSEC_EXPR_OP_RANGE_EXPR_INCREMENT = 25

const PARSEC_EXPR_OP_INLINE = 100

const PARSEC_SYM_IN = uint8_t(1 << 0)

const PARSEC_SYM_OUT = uint8_t(1 << 1)

const PARSEC_SYM_INOUT = PARSEC_SYM_IN | PARSEC_SYM_OUT

# Skipping MacroDefinition: PARSEC_FLOW_ACCESS_NONE ( ( uint8_t ) 0x00 )

const PARSEC_FLOW_ACCESS_READ = uint8_t(1 << 2)

const PARSEC_FLOW_ACCESS_WRITE = uint8_t(1 << 3)

const PARSEC_FLOW_ACCESS_RW = PARSEC_FLOW_ACCESS_READ | PARSEC_FLOW_ACCESS_WRITE

const PARSEC_FLOW_ACCESS_MASK = PARSEC_FLOW_ACCESS_READ | PARSEC_FLOW_ACCESS_WRITE

const PARSEC_FLOW_HAS_IN_DEPS = uint8_t(1 << 4)

const PARSEC_FLOW_CONCURRENT_WRITE = uint8_t(1 << 5)

const MAX_CALL_PARAM_COUNT = MAX_PARAM_COUNT

const PARSEC_SYMBOL_IS_GLOBAL = 0x0001

const PARSEC_SYMBOL_IS_STANDALONE = 0x0002

const PARSEC_PROFILING_EVENT_HAS_INFO = 1 << 0

const PARSEC_PROFILING_EVENT_RESCHEDULED = 1 << 1

const PARSEC_PROFILING_EVENT_COUNTER = 1 << 2

const PARSEC_PROFILING_EVENT_TIME_AT_START = 1 << 3

const PARSEC_PROFILING_EVENT_TIME_AT_END = 0 << 3

# Skipping MacroDefinition: PROFILE_OBJECT_ID_NULL ( ( uint32_t ) - 1 )

const PARSEC_PROFILE_DATA_COLLECTION_INFO_CONVERTOR = "dc_key{uint64_t};dc_dataid{uint32_t};dc_padding{uint32_t}"

const PARSEC_TASK_PROF_INFO_CONVERTOR = "dc_key{uint64_t};priority{int32_t};dc_dataid{uint32_t};tcid{uint32_t};trc{int32_t}"

const PARSEC_PROFILE_STREAM_STR = "GPU %d-%d"

const PARSEC_PROFILE_THREAD_STR = "PaRSEC Thread %d of VP %d Bound on %s"

const PARSEC_DEFAULT_DATAREPO_HASH_LENGTH = 4096

const PARSEC_INFO_ID_UNDEFINED = parsec_info_id_t(-1)

const MCA_BASE_MAX_TYPE_NAME_LEN = 31

const MCA_BASE_MAX_COMPONENT_NAME_LEN = 63

# Skipping MacroDefinition: MCA_BASE_METADATA_PARAM_NONE ( uint32_t ) 0x00

# Skipping MacroDefinition: MCA_BASE_METADATA_PARAM_DEBUG ( uint32_t ) 0x02

const MCA_BASE_VERSION_MAJOR = 2

const MCA_BASE_VERSION_MINOR = 0

const MCA_BASE_VERSION_RELEASE = 0

const MCA_BASE_VERSION_2_0_0 = (MCA_BASE_VERSION_MAJOR, MCA_BASE_VERSION_MINOR, MCA_BASE_VERSION_RELEASE)

const PARSEC_PINS_SEPARATOR = ";"

const PARSEC_PINS_BASE_VERSION_2_0_0 = (MCA_BASE_VERSION_2_0_0, "pins", 2, 0, 0)

# Skipping MacroDefinition: PARSEC_DEV_NONE ( ( uint8_t ) 0x00 )

const PARSEC_DEV_CPU = uint8_t(1 << 0)

const PARSEC_DEV_RECURSIVE = uint8_t(1 << 1)

const PARSEC_DEV_CUDA = uint8_t(1 << 2)

const PARSEC_DEV_HIP = uint8_t(1 << 3)

const PARSEC_DEV_LEVEL_ZERO = uint8_t(1 << 4)

const PARSEC_DEV_TEMPLATE = uint8_t(1 << 7)

# Skipping MacroDefinition: PARSEC_DEV_ANY_TYPE ( ( uint8_t ) 0x3f )

# Skipping MacroDefinition: PARSEC_DEV_ALL ( ( uint8_t ) 0x3f )

const PARSEC_DEV_MAX_NB_TYPE = 7

# Skipping MacroDefinition: PARSEC_DEV_CHORE_ALLOW_BATCH ( ( uint32_t ) 0x00000100 )

const PARSEC_DEV_GPU_MASK = (PARSEC_DEV_CUDA | PARSEC_DEV_HIP) | PARSEC_DEV_LEVEL_ZERO

const MAX_DEVICE_TYPE_NAMES_LEN = 64

# Skipping MacroDefinition: PARSEC_DEV_DATA_ADVICE_PREFETCH ( ( int ) 0x01 )

# Skipping MacroDefinition: PARSEC_DEV_DATA_ADVICE_PREFERRED_DEVICE ( ( int ) 0x02 )

# Skipping MacroDefinition: PARSEC_DEV_DATA_ADVICE_WARMUP ( ( int ) 0x03 )

const PARSEC_DEVICE_BASE_VERSION_2_0_0 = (MCA_BASE_VERSION_2_0_0, "device", 2, 0, 0)

const PARSEC_TERMDET_BASE_VERSION_2_0_0 = (MCA_BASE_VERSION_2_0_0, "termdet", 2, 0, 0)

const PARSEC_TASKPOOL_TYPE_PTG = 0x0001

const PARSEC_TASKPOOL_TYPE_COMPOUND = 0x0002

const PARSEC_TASKPOOL_TYPE_DTD = 0x0004

const PARSEC_TASKPOOL_TYPE_TTG = 0x0008

const PARSEC_DEVICES_ALL = UINT16_MAX

const PARSEC_DEPENDENCIES_FLAG_NEXT = 0x01

const PARSEC_DEPENDENCIES_FLAG_FINAL = 0x02

const PARSEC_DEPENDENCIES_FLAG_ALLOCATED = 0x04

const PARSEC_UNDETERMINED_NB_TASKS = 0x0fffffff

# Skipping MacroDefinition: PARSEC_RUNTIME_RESERVED_NB_TASKS ( int32_t ) ( 0xffffffff )

const PARSEC_DEPENDENCIES_TASK_DONE = reinterpret(Int32, UInt32(0x80000000))

const PARSEC_DEPENDENCIES_IN_DONE = reinterpret(Int32, UInt32(0x40000000))

const PARSEC_DEPENDENCIES_STARTUP_TASK = reinterpret(Int32, UInt32(0x20000000))

const PARSEC_DEPENDENCIES_BITMASK = ~((PARSEC_DEPENDENCIES_TASK_DONE | PARSEC_DEPENDENCIES_IN_DONE) | PARSEC_DEPENDENCIES_STARTUP_TASK)

const PARSEC_HAS_IN_IN_DEPENDENCIES = 0x0001

const PARSEC_HAS_OUT_OUT_DEPENDENCIES = 0x0002

const PARSEC_HIGH_PRIORITY_TASK = 0x0008

const PARSEC_IMMEDIATE_TASK = 0x0010

const PARSEC_USE_DEPS_MASK = 0x0020

const PARSEC_HAS_CTL_GATHER = 0x0040

const PARSEC_TASK_CLASS_TYPE_PTG = 0x01

const PARSEC_TASK_CLASS_TYPE_DTD = 0x02

# Skipping MacroDefinition: PARSEC_TASK_STATUS_NONE ( uint8_t ) 0x00

# Skipping MacroDefinition: PARSEC_TASK_STATUS_PREPARE_INPUT ( uint8_t ) 0x01

# Skipping MacroDefinition: PARSEC_TASK_STATUS_EVAL ( uint8_t ) 0x02

# Skipping MacroDefinition: PARSEC_TASK_STATUS_HOOK ( uint8_t ) 0x03

# Skipping MacroDefinition: PARSEC_TASK_STATUS_PREPARE_OUTPUT ( uint8_t ) 0x04

# Skipping MacroDefinition: PARSEC_TASK_STATUS_COMPLETE ( uint8_t ) 0x05

# Skipping MacroDefinition: PARSEC_MINIMAL_EXECUTION_CONTEXT parsec_list_item_t super ; parsec_thread_mempool_t * mempool_owner ; parsec_taskpool_t * taskpool ; const parsec_task_class_t * task_class ; int32_t priority ; uint8_t status ; uint8_t chore_mask ; int16_t selected_chore ; uint32_t pinned_input_mask ; /* Flows whose data_in the body is counted as
#                                                       * reading; outlives a hook returning ASYNC. */ parsec_device_module_t * selected_device ; uint64_t load ; struct data_repo_entry_s * repo_entry ;

# Skipping MacroDefinition: parsec_execution_context_priority_comparator offsetof ( parsec_task_t , priority )

const PARSEC_MAX_REGISTERED_TAGS = 12

const PARSEC_ACTION_DEPS_MASK = 0x00ffffff

const PARSEC_ACTION_RELEASE_LOCAL_DEPS = 0x01000000

const PARSEC_ACTION_RELEASE_LOCAL_REFS = 0x02000000

const PARSEC_ACTION_GET_REPO_ENTRY = 0x04000000

const PARSEC_ACTION_RESHAPE_ON_RELEASE = 0x08000000

const PARSEC_ACTION_SEND_INIT_REMOTE_DEPS = 0x10000000

const PARSEC_ACTION_SEND_REMOTE_DEPS = 0x20000000

const PARSEC_ACTION_RECV_INIT_REMOTE_DEPS = 0x40000000

# Skipping MacroDefinition: PARSEC_ACTION_RESHAPE_REMOTE_ON_RELEASE 0x80000000

const PARSEC_ACTION_RELEASE_REMOTE_DEPS = PARSEC_ACTION_SEND_INIT_REMOTE_DEPS | PARSEC_ACTION_SEND_REMOTE_DEPS

const REMOTE_DEP_BCAST_SET_WORDS = 2048

const REMOTE_DEP_BCAST_SET_LIST = Cuint(1) << 31

# Skipping MacroDefinition: REMOTE_DEP_BCAST_SET_ROOM ( ( REMOTE_DEP_BCAST_SET_WORDS + MAX_PARAM_COUNT ) * sizeof ( uint32_t ) )

const PARSEC_AVOID_RESHAPE_AFTER_RECEPTION = 0x0f

const DEP_NB_CONCURRENT = 3

# Skipping MacroDefinition: dep_cmd_prio ( offsetof ( dep_cmd_item_t , priority ) )

# Skipping MacroDefinition: dep_cmd_pos_list ( offsetof ( dep_cmd_item_t , priority ) - offsetof ( dep_cmd_item_t , pos_list ) )

# Skipping MacroDefinition: rdep_prio ( offsetof ( parsec_remote_deps_t , max_priority ) )

const PARSEC_apply_DEFAULT_ADT_IDX = 0

const PARSEC_apply_ADT_IDX_MAX = 1

const PARSEC_diag_band_to_rect_DEFAULT_ADT_IDX = 0

const PARSEC_diag_band_to_rect_ADT_IDX_MAX = 1

# Skipping MacroDefinition: DTYPE double

const MY_TYPE = parsec_datatype_double_t

const PROPERTY_NO_STATE = 0

const PROPERTY_REQUESTED = 1

const PROPERTY_PROVIDED = 2

const DICT_PAGE_SIZE = 4096

const PROF_ROOT = 0

const PROF_NAMESPACE = 1

const PROF_TASK_CLASS = 2

const PROF_PROPERTY = 3

const NON_CUMULATIVE = 0

const CUMULATIVE = 1

const MAX_LENGTH_NAME = 256

const PARSEC_IMPLEMENT_BARRIERS = 1

const PARSEC_CONTEXT_FLAG_COMM_ACTIVE = 0x0001

const PARSEC_CONTEXT_FLAG_CONTEXT_ACTIVE = 0x0002

const PARSEC_CONTEXT_FLAG_COMM_MT = 0x0004

const PARSEC_CONTEXT_FLAG_WAITING = 0x0008

# Skipping MacroDefinition: PARSEC_HEAP_NO_SEQ ( ( size_t ) - 1 )

const PARSEC_GPU_MAX_STREAMS = 6

const PARSEC_MAX_EVENTS_PER_STREAM = 4

const PARSEC_GPU_MAX_WORKSPACE = 2

const PARSEC_DEVICE_MAX_BATCH_SIZE = 64

const PARSEC_DEVICE_DATA_COPY_ATOMIC_SENTINEL = 1024

const PARSEC_GPU_TASK_TYPE_KERNEL = 0x0000

const PARSEC_GPU_TASK_TYPE_D2HTRANSFER = 0x1000

const PARSEC_GPU_TASK_TYPE_PREFETCH = 0x2000

const PARSEC_GPU_TASK_TYPE_WARMUP = 0x4000

const PARSEC_GPU_TASK_TYPE_D2D_COMPLETE = 0x8000

const PARSEC_GPU_TASK_TYPE_RELEASE_COPY = 0x0800

const PARSEC_GPU_TASK_TYPE_EVACUATE = 0x0400

const PARSEC_GPU_TASK_TYPE_INVALID = 0xf000

const PARSEC_DTD_NB_TASK_CLASSES = 25

# Skipping MacroDefinition: PARSEC_DTD_FLUSH_TC_ID ( ( uint8_t ) 0x00 )

const PARSEC_ACTION_COMPLETE_LOCAL_TASK = 0x08000000

# Skipping MacroDefinition: TASK_IS_NOT_ALIVE ( uint8_t ) 0

# Skipping MacroDefinition: TASK_IS_ALIVE ( uint8_t ) 1

const FLUSHED = 1

const NOT_FLUSHED = 0

const DATA_IS_LOCAL = 0

const DATA_IS_FLOATING = 1

const DATA_IS_BEING_TRACKED = 2

const INVALIDATED = 3

# Skipping MacroDefinition: PARSEC_DTD_RANK_INFO_BITS ( ( int ) ( sizeof ( uint32_t ) * CHAR_BIT ) )

const SUCCESSOR_ITERATED = 1 << 0

const TASK_INSERTED = 1 << 1

const DATA_RELEASED = 1 << 2

const RELEASE_REMOTE_DATA = 1 << 3

const RELEASE_OWNERSHIP_SPECIAL = 1 << 4

const PARSEC_COMM_BASE_VERSION_2_0_0 = (MCA_BASE_VERSION_2_0_0, "comm", 2, 0, 0)

const TIMER_UNIT = "nanosecond"

# Skipping MacroDefinition: ZERO_TIME { 0 , 0 }

const PROFILING_BUFFER_TYPE_EVENTS = 1

const PROFILING_BUFFER_TYPE_DICTIONARY = 2

const PROFILING_BUFFER_TYPE_THREAD = 3

const PROFILING_BUFFER_TYPE_GLOBAL_INFO = 4

const PROFILING_BUFFER_TYPE_HEADER = 5

const PARSEC_PROFILING_MAGICK = "#PARSEC BINARY PROFILE \f"

const SEGMENT_EMPTY = 1

const SEGMENT_FULL = 2

const SEGMENT_UNDEFINED = 3

# exports
const PREFIXES = ["parsec_", "PARSEC_", "PASSED_BY_REF"]
for name in names(@__MODULE__; all=true), prefix in PREFIXES
    if startswith(string(name), prefix)
        @eval export $name
    end
end

end # module
