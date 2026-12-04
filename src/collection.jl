# Tiles distributed over MPI ranks.

"""
    PaRSEC.TileCollection{T}(ctx, tilesize, ntiles; owner = i -> (i - 1) % PaRSEC.nranks(ctx))

A collection of `ntiles` arrays of element type `T` and size `tilesize`, each owned by one
MPI rank. `owner(i)` gives the rank (0-based) of tile `i` and must return the same value
on every rank. A rank allocates only the tiles it owns.

`c[i]` is a handle to tile `i` that can be passed to a task with `IN`, `OUT` or `INOUT`.
A task runs on the rank that owns the first tile it writes (the first tile it reads if it
writes none); PaRSEC sends the other tiles it needs to that rank and returns every tile to
its owner when the taskpool is waited. The task body receives ordinary `Array`s.

Every rank must insert the same tasks in the same order: that is how the ranks agree on
the task graph.

```julia
c = PaRSEC.TileCollection{Float64}(ctx, (nb, nb), nt)
PaRSEC.taskpool(ctx) do tp
    for i in 1:nt
        PaRSEC.@spawn tp fill!(OUT(c[i]), i)                   # runs on the owner of tile i
    end
    for i in 2:nt
        PaRSEC.@spawn tp axpy!(INOUT(c[i]), IN(c[i - 1]), 1.0)  # tile i-1 travels if needed
    end
end
for i in 1:nt
    PaRSEC.islocal(c[i]) && @show sum(PaRSEC.localdata(c[i]))
end
close(c)
```

With one rank a collection behaves like a vector of arrays.
"""
mutable struct TileCollection{T, N}
    ctx::Context
    tilesize::NTuple{N, Int}
    owners::Vector{UInt32}
    tiles::Vector{Union{Nothing, Array{T, N}}}
    datums::Vector{Union{Nothing, Datum}}
    dc::Ptr{Cvoid}
    arena::Cint                         # id of the DTD arena datatype of a tile
    tp::Any                             # the open taskpool using the collection, if any
    isopen::Bool
end

"""
    PaRSEC.Tile

Handle to one tile of a [`PaRSEC.TileCollection`](@ref), obtained with `collection[i]`.
"""
struct Tile{T, N}
    collection::TileCollection{T, N}
    index::Int
end

function TileCollection{T}(ctx::Context, tilesize::NTuple{N, Integer}, ntiles::Integer;
                           owner = nothing) where {T, N}
    _check_owner(ctx)
    isbitstype(T) || throw(ArgumentError("tiles need an isbits element type, got $T"))
    ntiles >= 1 || throw(ArgumentError("a TileCollection needs at least one tile"))
    dims = map(Int, tilesize)
    nbytes = sizeof(T) * prod(dims)
    0 < nbytes <= typemax(Cuint) || throw(ArgumentError(
        "a tile must hold between 1 byte and 4 GiB, got $nbytes bytes"))
    nr = nranks(ctx); me = myrank(ctx)
    ownerf = owner === nothing ? (i -> (i - 1) % nr) : owner
    owners = Vector{UInt32}(undef, ntiles)
    for i in 1:ntiles
        r = Int(ownerf(i))
        0 <= r < nr || throw(ArgumentError("owner($i) returned $r; ranks go from 0 to $(nr - 1)"))
        owners[i] = UInt32(r)
    end
    tiles = Union{Nothing, Array{T, N}}[owners[i] == me ? zeros(T, dims) : nothing for i in 1:ntiles]
    c = TileCollection{T, N}(ctx, dims, owners, tiles,
                             Union{Nothing, Datum}[nothing for _ in 1:ntiles],
                             C_NULL, Cint(0), nothing, true)
    c.dc = _dc_create(nr, me)
    unsafe_store!(Ptr{Ptr{Cvoid}}(c.dc + sizeof(_DC)), pointer_from_objref(c))
    c.arena = _arena_create(ctx, nbytes)
    push!(ctx.collections, c)        # keeps `c` alive while PaRSEC holds the back pointer
    return c
end

TileCollection{T}(ctx::Context, tilesize::Integer, ntiles::Integer; kwargs...) where {T} =
    TileCollection{T}(ctx, (tilesize,), ntiles; kwargs...)

Base.length(c::TileCollection) = length(c.owners)
Base.isopen(c::TileCollection) = c.isopen
Base.eltype(::Type{TileCollection{T, N}}) where {T, N} = Tile{T, N}
Base.firstindex(c::TileCollection) = 1
Base.lastindex(c::TileCollection) = length(c)

function Base.getindex(c::TileCollection, i::Integer)
    1 <= i <= length(c) || throw(BoundsError(c, i))
    return Tile(c, Int(i))
end

function Base.show(io::IO, c::TileCollection{T, N}) where {T, N}
    print(io, "PaRSEC.TileCollection{", T, "}(", length(c), " tiles of size ",
          join(c.tilesize, "×"), ", ", count(!isnothing, c.tiles), " local",
          c.isopen ? ")" : ", closed)")
end

"""
    PaRSEC.owner(tile) -> Int

Rank (0-based) that owns the tile.
"""
owner(t::Tile) = Int(t.collection.owners[t.index])

"""
    PaRSEC.islocal(tile) -> Bool

Whether this rank owns the tile.
"""
islocal(t::Tile) = t.collection.tiles[t.index] !== nothing

"""
    PaRSEC.localdata(tile) -> Array

The array behind a tile this rank owns. Use it outside of tasks, to initialize a tile
before a taskpool or to read it after `wait`; inside a taskpool PaRSEC may hold a newer
version elsewhere.
"""
function localdata(t::Tile)
    a = t.collection.tiles[t.index]
    a === nothing && throw(ArgumentError(
        "tile $(t.index) belongs to rank $(owner(t)), not to this rank"))
    return a
end

"""
    close(c::PaRSEC.TileCollection)

Release the PaRSEC side of the collection. The arrays of the local tiles stay valid.
Collections still open are closed by `PaRSEC.finalize`.
"""
function Base.close(c::TileCollection)
    c.isopen || return nothing
    _check_owner(c.ctx)
    c.tp === nothing || !(c.tp::Taskpool).isopen || error(
        "the TileCollection is used by a taskpool that is still open")
    # a closed taskpool may still wait for its teardown: PaRSEC must be done with the
    # tiles before the collection goes away
    if c.tp !== nothing
        isempty(c.ctx.open) || error(
            "close the taskpools that are still open before closing this TileCollection")
        _park!(c.ctx)
        _teardown_closed!(c.ctx)
    end
    for d in c.datums
        d === nothing || d.data == C_NULL || L.parsec_data_destroy(d.data)
    end
    fill!(c.datums, nothing)
    _arena_free(c.ctx, c.arena)
    _dc_destroy(c.dc)
    c.dc = C_NULL
    c.isopen = false
    filter!(x -> x !== c, c.ctx.collections)
    return nothing
end

# ─── Glue with the taskpool ──────────────────────────────────────────────────

_trackable(t::Tile) = t

function _datum!(tp::Taskpool, t::Tile{T, N}) where {T, N}
    c = t.collection
    c.isopen || throw(ArgumentError("this TileCollection is closed"))
    c.ctx === tp.ctx || throw(ArgumentError("the TileCollection belongs to another context"))
    if c.tp !== tp
        c.tp === nothing || !(c.tp::Taskpool).isopen || error(
            "a TileCollection can be used by one open taskpool at a time")
        c.tp = tp
        push!(tp.collections, c)
    end
    d = c.datums[t.index]
    if d === nothing
        a = c.tiles[t.index]
        nbytes = Csize_t(sizeof(T) * prod(c.tilesize))
        d = Datum(UInt64(t.index), t, a === nothing ? C_NULL : Ptr{Cvoid}(pointer(a)), nbytes,
                  C_NULL, C_NULL, false, false, Counter(0), c.dc, c.arena, Int(c.owners[t.index]), nothing, -1)
        c.datums[t.index] = d
    end
    return d
end

_collection_owner(c::TileCollection, key::UInt64) =
    1 <= key <= length(c.owners) ? @inbounds(c.owners[key]) : UInt32(0)

# data_of_key callback: PaRSEC asks for the data of a tile this rank owns
function _collection_data!(c::TileCollection, key::UInt64)::Ptr{Cvoid}
    1 <= key <= length(c.datums) || return C_NULL
    d = c.datums[key]
    d === nothing && return C_NULL
    if d.data == C_NULL
        d.ptr == C_NULL && return C_NULL
        d.data = ccall((:parsec_data_create_with_type, L.libparsec), Ptr{L.parsec_data_t},
                       (Ptr{Cvoid}, UInt64, Ptr{Cvoid}, Csize_t, typeof(MPI.BYTE.val)),
                       c.dc, key, d.ptr, d.nbytes, MPI.BYTE.val)
    end
    return Ptr{Cvoid}(d.data)
end

# after a flush every DTD tile of the collection has been released
function _collection_flushed!(c::TileCollection)
    for d in c.datums
        d === nothing || (d.tile = C_NULL)
    end
    return nothing
end

# What a task body receives for a tile: the owner's array when PaRSEC works in place,
# otherwise a view of the copy PaRSEC received from another rank.
@inline function _host_view(t::Tile{T, N}, ptr::Ptr{Cvoid}) where {T, N}
    a = t.collection.tiles[t.index]
    a !== nothing && Ptr{Cvoid}(pointer(a)) == ptr && return a
    return unsafe_wrap(Array, Ptr{T}(ptr), t.collection.tilesize)::Array{T, N}
end

# ─── Arena datatype of a tile ────────────────────────────────────────────────
#
# PaRSEC needs to know how to send a tile and how to allocate room for one it receives.
# DTD names such a description by a small integer carried in the flags of each flow.
# A tile is described as a contiguous block of bytes. The API differs between PaRSEC
# 4.0 and 4.1.

function _arena_create(ctx::Context, nbytes::Integer)::Cint
    id = Ref{Cint}(0)
    byte = MPI.BYTE.val
    if isdefined(L, :parsec_dtd_attach_arena_datatype)          # PaRSEC >= 4.1
        adt = L.parsec_matrix_adt_new_rect(byte, Cuint(nbytes), Cuint(1), Cuint(nbytes))
        adt == C_NULL && error("parsec_matrix_adt_new_rect failed")
        rc = L.parsec_dtd_attach_arena_datatype(ctx.ptr, adt, id)
        rc == 0 || error("parsec_dtd_attach_arena_datatype failed with code $rc")
    else
        adt = L.parsec_dtd_create_arena_datatype(ctx.ptr, id)
        adt == C_NULL && error("parsec_dtd_create_arena_datatype failed")
        rc = L.parsec_add2arena(adt, byte, L.PARSEC_MATRIX_FULL, Cint(1), Cuint(nbytes),
                                Cuint(1), Cuint(nbytes), Csize_t(L.PARSEC_ARENA_ALIGNMENT_SSE), Cint(-1))
        rc == 0 || error("parsec_add2arena failed with code $rc")
    end
    return id[]
end

function _arena_free(ctx::Context, id::Cint)
    if isdefined(L, :parsec_dtd_free_arena_datatype)             # PaRSEC >= 4.1
        L.parsec_dtd_free_arena_datatype(ctx.ptr, id)
    else
        adt = L.parsec_dtd_get_arena_datatype(ctx.ptr, id)
        adt == C_NULL || L.parsec_del2arena(adt)
        L.parsec_dtd_destroy_arena_datatype(ctx.ptr, id)
    end
    return nothing
end
