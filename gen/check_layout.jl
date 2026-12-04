# Compares the struct layouts in src/bindings/LibPaRSEC_<major>.<minor>.jl with the ones the C compiler computes
# from the installed PaRSEC headers, for the structs the high-level layer reads directly.
# Prints a table and exits with status 1 on any mismatch. See gen/README.md.
#
#     julia --project=gen gen/check_layout.jl
#
# The C side is a small program compiled with `gcc` (or `$CC`) against the same headers
# the generator uses (gen/headers.jl). The Julia side is the generated module, with
# MPI.jl's types for the MPI ABI in use, so the check is also the way to confirm the
# bindings against a PaRSEC built for another MPI.
import PaRSEC_jll
import MPI
import Hwloc_jll

include(joinpath(@__DIR__, "headers.jl"))
include(bindings_path)
const L = LibPaRSEC

# C type => fields whose offset is compared (sizeof is always compared).
const cuda_only = ("parsec_cuda_exec_stream_t", "parsec_device_cuda_module_t")
const checks = [
    "parsec_object_t"             => [:obj_reference_count],
    "parsec_taskpool_t"           => [:nb_tasks, :nb_pending_actions],
    "parsec_context_t"            => [:nb_nodes, :my_rank, :nb_vp, :virtual_processes],
    "parsec_vp_t"                 => [:nb_cores],
    "parsec_data_collection_t"    => [:myrank, :rank_of_key, :data_of_key, :vpid_of_key, :key_to_string,
                                      :default_dtt],
    "parsec_device_module_t"      => [:type],
    "parsec_gpu_task_t"           => [:ec],
    "parsec_gpu_exec_stream_t"    => Symbol[],
    "parsec_device_gpu_module_t"  => Symbol[],
    "parsec_cuda_exec_stream_t"   => [:cuda_stream],
    "parsec_device_cuda_module_t" => [:cuda_index],
    "parsec_dtd_param_t"          => [:op, :size, :profile_info],
    # more structs that hold an MPI handle by value (as `parsec_data_collection_t` does in
    # `default_dtt`): their layout depends on the MPI ABI
    "parsec_arena_datatype_t"     => [:opaque_dtt, :ht_item],
    "parsec_dep_type_description_t" => [:src_datatype, :src_count, :dst_datatype, :dst_count],
    "dep_cmd_item_t"              => [:cmd],
]

# ─── C side ──────────────────────────────────────────────────────────────────

function c_program()
    io = IOBuffer()
    print(io, """
        #include <stdio.h>
        #include <stddef.h>
        #include "parsec/parsec_config.h"
        #include "parsec.h"
        #include "parsec/parsec_internal.h"
        #include "parsec/execution_stream.h"
        #include "parsec/data_distribution.h"
        #include "parsec/arena.h"
        #include "parsec/remote_dep.h"
        #include "parsec/interfaces/dtd/insert_function.h"
        #include "parsec/mca/device/device.h"
        #include "parsec/mca/device/device_gpu.h"
        #if defined(PARSEC_HAVE_DEV_CUDA_SUPPORT)
        #include "parsec/mca/device/cuda/device_cuda.h"
        #endif
        int main(void) {
        """)
    for (type, fields) in checks
        type in cuda_only && println(io, "#if defined(PARSEC_HAVE_DEV_CUDA_SUPPORT)")
        println(io, "    printf(\"$type sizeof %zu\\n\", sizeof($type));")
        for field in fields
            println(io, "    printf(\"$type $field %zu\\n\", offsetof($type, $field));")
        end
        type in cuda_only && println(io, "#endif")
    end
    print(io, "    return 0;\n}\n")
    return String(take!(io))
end

function c_layout()
    cc = get(ENV, "CC", "gcc")
    Sys.which(cc) === nothing && error("C compiler `$cc` not found (set CC)")
    mktempdir() do dir
        src = joinpath(dir, "layout.c")
        exe = joinpath(dir, "layout")
        write(src, c_program())
        flags = ["-I$include_dir", "-isystem", mpi_include_dir, "-isystem", hwloc_include_dir]
        cuda_include_dir === nothing || append!(flags, ["-isystem", cuda_include_dir])
        run(`$cc -O1 -w $flags -o $exe $src`)
        layout = Dict{Tuple{String, Symbol}, Int}()
        for line in eachline(`$exe`)
            type, what, value = split(line)
            layout[(String(type), Symbol(what))] = parse(Int, value)
        end
        return layout
    end
end

# ─── Julia side ──────────────────────────────────────────────────────────────

# Offset of a field as the bindings give it: from the Julia struct layout when the field
# is a field of the generated struct, and otherwise from the generated
# `getproperty(::Ptr{T}, field)`, which is what `ptr.field` uses.
function jl_offset(T::Type, field::Symbol)
    if field in fieldnames(T)
        return Int(fieldoffset(T, Base.fieldindex(T, field)))
    end
    p = getproperty(Ptr{T}(C_NULL), field)
    p isa Ptr || error("$T.$field is not addressable through the generated getproperty")
    return Int(UInt(p))
end

function jl_value(type::String, what::Symbol)
    isdefined(L, Symbol(type)) || return nothing
    T = getfield(L, Symbol(type))
    return what === :sizeof ? sizeof(T) : jl_offset(T, what)
end

# ─── Comparison ──────────────────────────────────────────────────────────────

function main()
    c = c_layout()
    println("PaRSEC headers : ", include_dir)
    println("MPI headers    : ", mpi_include_dir)
    println("MPI.jl ABI     : ", MPI.MPIPreferences.abi, "  (MPI_Datatype = ", L.MPI_Datatype, ")")
    println("CUDA headers   : ", have_cuda_headers ? cuda_include_dir : "none in this PaRSEC install")
    println()
    println(rpad("struct", 31), rpad("field", 21), lpad("C", 6), lpad("Julia", 8), "  result")
    println("-"^74)
    nchecked = nbad = nskipped = 0
    for (type, fields) in checks, what in [:sizeof; fields]
        label = what === :sizeof ? "sizeof" : string(what)
        cval = get(c, (type, what), nothing)
        jval = jl_value(type, what)
        if cval === nothing && type in cuda_only
            # not declared by a PaRSEC install without CUDA support
            result = "SKIPPED (no CUDA headers)"
            nskipped += 1
        elseif cval === nothing || jval === nothing || cval != jval
            result = "MISMATCH"
            nchecked += 1
            nbad += 1
        else
            result = "ok"
            nchecked += 1
        end
        println(rpad(type, 31), rpad(label, 21), lpad(something(cval, "-"), 6),
                lpad(something(jval, "-"), 8), "  ", result)
    end
    println("-"^74)
    println("$nchecked values compared, $nbad mismatch(es), $nskipped skipped")
    if nbad > 0
        println("LAYOUT CHECK FAILED")
        exit(1)
    end
    println(nskipped == 0 ? "LAYOUT CHECK PASSED" :
            "LAYOUT CHECK PASSED for the values compared; the CUDA structs were not checked")
end

main()
