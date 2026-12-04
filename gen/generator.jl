# Generates src/bindings/LibPaRSEC_<major>.<minor>.jl from the installed PaRSEC headers. See gen/README.md.
#
# Only PaRSEC's own API is emitted. MPI, hwloc, CUDA and libc are system headers: their
# declarations are parsed, because PaRSEC's declarations refer to them, but not printed.
# The few external types that PaRSEC declarations name are defined in gen/prologue.jl,
# the MPI ones as aliases of MPI.jl's types, so that they follow the MPI ABI in use.
using Clang
using Clang.Generators
import PaRSEC_jll
import MPI
import Hwloc_jll

cd(@__DIR__)

# ─── Header locations ────────────────────────────────────────────────────────

include("headers.jl")

have_cuda_headers ||
    @warn """The PaRSEC install in $include_dir has no CUDA device headers. The bindings
             will lack parsec_cuda_exec_stream_t and parsec_device_cuda_module_t, which
             src/hooks.jl needs. Generate from a CUDA-enabled install (for the local
             PaRSEC_jll stand-in: PARSEC_JLL_VARIANT=cuda)."""

# Directories whose declarations must never be printed, and whose types must come from
# the prologue instead.
const external_dirs = String[mpi_include_dir, hwloc_include_dir]
cuda_include_dir === nothing || push!(external_dirs, cuda_include_dir)

@info "Header locations" include_dir mpi_include_dir hwloc_include_dir cuda_include_dir

# ─── Options and compiler flags ──────────────────────────────────────────────

options = load_options(joinpath(@__DIR__, "generator.toml"))
# One file per PaRSEC major.minor (see headers.jl); PARSEC_BINDINGS_OUTPUT overrides it,
# e.g. to compare two MPI ABIs.
options["general"]["output_file_path"] = bindings_path
mkpath(dirname(bindings_path))

# `get_default_args` returns the libc/compiler include directories as `-isystem`. Clang.jl
# treats every `-isystem` directory as a system directory: declarations found there are
# not emitted, except the ones PaRSEC's declarations depend on (see Fixup 1).
args = get_default_args()  # Note you must call this function firstly and then append your own flags
push!(args, "-I$include_dir")
for dir in external_dirs
    push!(args, "-isystem$dir")
end

# Map __int128_t to Julia's Int128 so struct fields and function params translate correctly
Clang.Generators.add_definition(:__int128_t => Clang.Generators.JuliaCint128())

# Several installed headers are not self-contained: they use `parsec_task_t`,
# `BEGIN_C_DECLS`, ... without including the header that defines them, and
# parsec_internal.h refuses to be included before parsec_config.h. Parsed alone, clang
# reports "unknown type name" and carries on with `int`, which ends up in the bindings as
# `Cint` (for example `heap_insert(::Ptr{parsec_heap_t}, ::Ptr{Cint})`). Every header is
# therefore parsed after this prelude, as a PaRSEC source file would include them.
const prelude = ["parsec/parsec_config.h",
                 "parsec.h",
                 "parsec/parsec_internal.h",
                 "parsec/data_dist/matrix/sym_two_dim_rectangle_cyclic.h",
                 "parsec/data_dist/matrix/two_dim_rectangle_cyclic.h"]
for header in prelude
    isfile(joinpath(include_dir, header)) || error("prelude header $header not found in $include_dir")
    push!(args, "-include", header)
end

# Two installed headers include files by their path in the PaRSEC source tree
# ("parsec/include/parsec.h"), which does not exist in an install. A directory with
# forwarding headers under those paths lets them compile.
const shim_dir = mktempdir()
for (source_tree_path, installed_path) in ("parsec/include/parsec.h" => "parsec.h",
                                           "parsec/include/parsec/os-spec-timing.h" => "parsec/os-spec-timing.h")
    isfile(joinpath(include_dir, source_tree_path)) && continue
    mkpath(dirname(joinpath(shim_dir, source_tree_path)))
    write(joinpath(shim_dir, source_tree_path), "#include \"$(joinpath(include_dir, installed_path))\"\n")
end
push!(args, "-I$shim_dir")

# `detect_headers` returns the headers no other header includes; together they cover the
# whole install, including parsec/mca/device/cuda when it is present.
headers = detect_headers(parsec_dir, args)
if have_cuda_headers
    any(h -> startswith(h, cuda_headers_dir), headers) ||
        error("the CUDA device headers in $cuda_headers_dir were not picked up")
end

# create context
ctx = create_context(headers, args, options)

# A header that does not compile gives wrong bindings silently (see the prelude above),
# so any compiler error stops the generation.
let nerrors = 0
    for tu in ctx.trans_units
        for i in 0:Clang.clang_getNumDiagnostics(tu)-1
            diag = Clang.clang_getDiagnostic(tu, i)
            Clang.clang_getDiagnosticSeverity(diag) >= Clang.CXDiagnostic_Error || continue
            str = Clang.clang_formatDiagnostic(diag, Clang.clang_defaultDiagnosticDisplayOptions())
            @error unsafe_string(Clang.clang_getCString(str))
            Clang.clang_disposeString(str)
            nerrors += 1
        end
    end
    nerrors == 0 || error("$nerrors compiler error(s) in the PaRSEC headers; fix the " *
                          "include directories or the prelude in gen/generator.jl")
end

# Run passes in stages with manual DAG fixups in between.

# Stage 1: Run all passes up to (but not including) Codegen.
codegen_idx = findfirst(p -> p isa Codegen, ctx.passes)
for pass in ctx.passes[1:codegen_idx-1]
    pass(ctx.dag, ctx.options)
end

# Fixup 1: Do not print anything declared in the MPI, hwloc or CUDA headers.
# The CollectDependentSystemNode pass added the system declarations that PaRSEC's
# declarations refer to (for example the `MPI_Datatype` typedef, with MPICH's definition
# `Cint`). The ones from libc stay: PaRSEC structs embed a few of them by value. The ones
# from MPI, hwloc and CUDA are left in the DAG, so that references resolve, but are added
# to the printer's ignore list; gen/prologue.jl defines the names that are referred to.
function cursor_file(node)
    file = Clang.get_filename(node.cursor)
    return isempty(file) ? "" : normpath(file)
end
is_external(node) = any(dir -> startswith(cursor_file(node), dir), external_dirs)

external_ids = unique!(sort!([string(node.id) for node in ctx.dag.nodes if is_external(node)]))
@info "External (MPI/hwloc/CUDA) declarations PaRSEC depends on, not printed" external_ids
let general = ctx.options["general"]
    ignorelist = get!(general, "output_ignorelist", String[])
    for id in external_ids
        push!(ignorelist, "^" * id * "\$")
    end
end

# Fixup 2: Replace StructMutualRef nodes that contain flexible array members with opaque
# structs. parsec_data_s has a `device_copies[]` field (flexible array member of pointers)
# which Clang.jl's StructMutualRef codegen doesn't support.
for (i, node) in enumerate(ctx.dag.nodes)
    if node.type isa Clang.Generators.StructMutualRef
        cursor = node.cursor
        has_flex_array = any(Clang.fields(Clang.getCursorType(cursor))) do field
            ty = Clang.getCursorType(field)
            ty isa Clang.CLIncompleteArray
        end
        if has_flex_array
            ctx.dag.nodes[i] = Clang.Generators.ExprNode(
                node.id, Clang.Generators.StructOpaqueDecl(),
                node.cursor, node.exprs, node.adj)
        end
    end
end

# Stage 2: Run Codegen and passes up to (but not including) CodegenMacro.
macro_codegen_idx = findfirst(p -> p isa CodegenMacro, ctx.passes)
for pass in ctx.passes[codegen_idx:macro_codegen_idx-1]
    pass(ctx.dag, ctx.options)
end

# Fixup 3: Mark macro nodes whose bodies contain C-only tokens (restrict, ->) as
# MacroUnsupported so they are skipped rather than emitting invalid Julia code.
for (i, node) in enumerate(ctx.dag.nodes)
    node.type isa Clang.Generators.MacroDefault || continue
    toks = collect(Clang.tokenize(node.cursor))
    # C datatype keywords that signal a type-cast expression in macro bodies
    c_type_keywords = Set(["char", "double", "float", "int", "long", "short",
                           "signed", "unsigned", "void", "_Bool", "_Complex"])
    # C stdint/size typedef names defined in prologue.jl as Julia type aliases
    c_typedef_names = Set(["uint8_t", "uint16_t", "uint32_t", "uint64_t",
                           "int8_t", "int16_t", "int32_t", "int64_t",
                           "uintptr_t", "intptr_t", "size_t", "ssize_t",
                           "ptrdiff_t"])
    is_bad = any(toks[2:end]) do tok
        # C-only pointer dereference operator
        Clang.Generators.is_punctuation(tok) && tok.text == "->" ||
        # restrict keyword (not valid in Julia)
        (Clang.Generators.is_keyword(tok) || Clang.Generators.is_identifier(tok)) &&
            tok.text == "restrict" ||
        # Hex literals >= 0x80000000 overflow Int32, e.g. in
        # `#define PARSEC_RUNTIME_RESERVED_NB_TASKS (int32_t)(0xffffffff)`
        Clang.Generators.is_literal(tok) && startswith(tok.text, "0x") &&
            tryparse(UInt32, tok.text) !== nothing &&
            tryparse(UInt32, tok.text) > typemax(Int32) ||
        # C type keywords in macro body typically indicate C-style type casts
        Clang.Generators.is_keyword(tok) && tok.text ∈ c_type_keywords ||
        # NULL is a C macro not available in Julia (use C_NULL instead)
        Clang.Generators.is_identifier(tok) && tok.text == "NULL" ||
        # offsetof is a C macro / compiler builtin with no Julia equivalent
        Clang.Generators.is_identifier(tok) && tok.text == "offsetof" ||
        # C compound initializers {a, b, c} are not valid Julia syntax
        Clang.Generators.is_punctuation(tok) && tok.text == "{" ||
        # C logical operators || and && require booleans in Julia but are used
        # with integer operands in C (which returns int, not bool)
        Clang.Generators.is_punctuation(tok) && (tok.text == "||" || tok.text == "&&") ||
        # Identifiers ending in _ are C token-pasting prefixes
        # which have no Julia equivalent and would cause UndefVarError
        Clang.Generators.is_identifier(tok) && endswith(tok.text, "_")
    end
    # Additional check: C typedef name used in arithmetic context (cast like (uint32_t)-1).
    # Pattern: `type )` followed by anything other than `(` means it's a C cast in arithmetic,
    # not a constructor call. E.g., `(uint32_t)-1` → tokens: `uint32_t )`  `-`  `1`  (bad)
    #            `(uint8_t)(expr)` → tokens: `uint8_t`  `)`  `(`  ...   (ok → `uint8_t(expr)`)
    if !is_bad
        for j in 2:length(toks)-1
            tok = toks[j]
            if Clang.Generators.is_identifier(tok) && tok.text ∈ c_typedef_names
                # Find the next non-paren token after the type name
                k = j + 1
                # Skip a single closing paren (the `(type)` cast syntax)
                if k <= length(toks) && Clang.Generators.is_punctuation(toks[k]) && toks[k].text == ")"
                    k += 1
                end
                # If the next token (after optional `)`) is not `(`, it's arithmetic cast
                if k > length(toks) || !(Clang.Generators.is_punctuation(toks[k]) && toks[k].text == "(")
                    is_bad = true
                    break
                end
            end
        end
    end
    if is_bad
        ctx.dag.nodes[i] = Clang.Generators.ExprNode(
            node.id, Clang.Generators.MacroUnsupported(),
            node.cursor, node.exprs, node.adj)
    end
end

# Stage 3: Run the remaining passes (CodegenMacro and printers).
for pass in ctx.passes[macro_codegen_idx:end]
    pass(ctx.dag, ctx.options)
end

const output_path = normpath(@__DIR__, options["general"]["output_file_path"])

# Post-process: fix signed 32-bit overflow in type-constructor bit-shift expressions.
# C: `(parsec_dependency_t)(1 << 31)` is valid (wraps to INT32_MIN), but in Julia
# `Int32(1 << 31)` throws InexactError because 1<<31 is Int64(2147483648).
# Rewrite as `reinterpret(Int32, UInt32(value))` to preserve the intended bit pattern.
let
    content = read(output_path, String)
    content = replace(content,
        r"parsec_dependency_t\((\d+) << (\d+)\)" => function(m)
            m2 = match(r"parsec_dependency_t\((\d+) << (\d+)\)", m)
            val = parse(UInt32, m2[1]) << parse(Int, m2[2])
            "reinterpret(Int32, UInt32(0x$(string(val, base=16))))"
        end)
    # Julia only recognises 0x (lowercase) hex prefix; C also allows 0X (uppercase).
    content = replace(content, r"0X([0-9A-Fa-f]+)" => s"0x\1")
    write(output_path, content)
end

# Check 1: every MPI, hwloc or CUDA name the generated code mentions has a definition in
# the prologue. A new PaRSEC release that uses another external type fails here, with the
# name to add to gen/prologue.jl.
let
    content = read(output_path, String)
    prologue = read(joinpath(@__DIR__, options["general"]["prologue_file_path"]), String)
    occursin(prologue, content) || error("the prologue was not copied verbatim to $output_path")
    code = join(filter(line -> !startswith(lstrip(line), "#"),
                       split(replace(content, prologue => ""), '\n')), '\n')
    defined(name) = occursin(Regex("^const\\s+\\Q$name\\E\\s*=", "m"), prologue)
    word(name) = Regex("(?<![A-Za-z0-9_])\\Q$name\\E(?![A-Za-z0-9_])")
    mentioned = Set(String[id for id in external_ids if occursin(word(id), code)])
    for m in eachmatch(r"(?<![A-Za-z0-9_])(P?MPI[A-Z]?_\w+|hwloc_\w+|HWLOC_\w+|cuda[A-Z]\w+|CU[a-z]\w+)", code)
        push!(mentioned, m.captures[1])
    end
    missing_names = sort!(filter(!defined, collect(mentioned)))
    isempty(missing_names) ||
        error("the generated bindings refer to external names that gen/prologue.jl does " *
              "not define: " * join(missing_names, ", "))
    @info "External names used by the bindings, all defined in the prologue" sort!(collect(mentioned))
end

# Audit: which generated layouts were fixed here, for the MPI ABI of the headers used?
# Clang.jl translates a plain struct to a Julia struct, whose layout Julia computes from
# the field types, so an `MPI_Datatype` field follows MPI.jl's definition. For a union, a
# struct with a union or a bit field, and a nested anonymous struct it writes the size
# and the field offsets as literals (`Ptr{T}(x + 24)`). If such a record holds an MPI
# handle by value, those literals are right only for an MPI ABI that gives the record the
# same layout. The records are listed here; gen/README.md says how to compare two ABIs.
function mpi_types_by_value(ty::Clang.CLType, seen = Set{String}())
    found = String[]
    if ty isa Clang.CLTypedef
        decl = Clang.getTypeDeclaration(ty)
        if startswith(normpath(Clang.get_filename(decl)), mpi_include_dir)
            push!(found, Clang.spelling(decl))
        else
            append!(found, mpi_types_by_value(Clang.getTypedefDeclUnderlyingType(decl), seen))
        end
    elseif ty isa Clang.CLElaborated
        append!(found, mpi_types_by_value(Clang.getNamedType(ty), seen))
    elseif ty isa Clang.CLConstantArray
        append!(found, mpi_types_by_value(Clang.getElementType(ty), seen))
    elseif ty isa Clang.CLRecord
        name = Clang.spelling(ty)
        if name ∉ seen
            push!(seen, name)
            for field in Clang.fields(ty)
                append!(found, mpi_types_by_value(Clang.getCursorType(field), seen))
            end
        end
    end
    return unique!(found)
end

let
    content = read(output_path, String)
    literal = Set{String}()
    for m in eachmatch(r"^function Base\.getproperty\(x::Ptr\{(?:var\")?([^}\"]+)\"?\}, f::Symbol\)\n((?:    .*\n)*?)end"m, content)
        occursin(r"\(x \+ \d+\)", m.captures[2]) && push!(literal, m.captures[1])
    end
    abi_fixed = Pair{String, Vector{String}}[]
    for node in ctx.dag.nodes
        string(node.id) in literal || continue
        Clang.Generators.is_tag_def(node) || continue
        used = mpi_types_by_value(Clang.getCursorType(node.cursor))
        isempty(used) || push!(abi_fixed, string(node.id) => used)
    end
    unique!(abi_fixed)
    @info "Records with literal offsets: $(length(literal)); of these, holding an MPI " *
          "type by value (layout fixed for the MPI ABI of $mpi_include_dir):" abi_fixed
end

# Check 2: the generated module loads. Julia resolves the types of a `ccall` when the
# method is defined, so this also catches an undefined type in any function signature.
let sandbox = Module(:LibPaRSECLoadCheck)
    Base.include(sandbox, output_path)
    @info "Generated module loads" lines = countlines(output_path)
end

@info "Done!" output_path
