# Arrays whose memory is first written by PaRSEC's worker threads.

"""
    PaRSEC.copy_tiles(ctx, tiles) -> new_tiles
    PaRSEC.zeros_tiles(ctx, T, tilesize, dims...) -> tiles

Make arrays whose memory is first written by PaRSEC's worker threads, one task per array.

Linux places a page of memory on the NUMA domain of the thread that first writes it. Arrays
allocated and filled by one Julia thread therefore all sit on one domain, and once PaRSEC
uses many cores its workers compete for that domain's memory bandwidth. Arrays made with
these functions are spread over the domains PaRSEC's workers run on. Tiled Cholesky with
tiles of 256 on 64 cores of 2 × EPYC 7742 ran 2.2× faster on tiles copied this way.

`copy_tiles` returns an array of the same shape as `tiles` holding copies of its arrays.
`zeros_tiles` returns an array of size `dims` of zero-filled arrays of size `tilesize`:

```julia
A = [rand(nb, nb) for _ in 1:nt, _ in 1:nt]     # filled by this thread
L = PaRSEC.copy_tiles(ctx, A)                   # same values, memory spread over the workers
C = PaRSEC.zeros_tiles(ctx, Float64, (nb, nb), nt, nt)
```

Only arrays that get pages of their own benefit, which with glibc's allocator means arrays
of more than about 128 KB (a 128 × 128 `Float64` tile). Call them from the thread that
called [`PaRSEC.init`](@ref), outside any open taskpool.
"""
function copy_tiles(ctx::Context, tiles::AbstractArray{<:Array})
    out = map(similar, tiles)
    taskpool(ctx) do tp
        for i in eachindex(tiles, out)
            spawn(tp, copyto!, OUT(out[i]), IN(tiles[i]); name = "copy_tiles")
        end
    end
    return out
end

function zeros_tiles(ctx::Context, ::Type{T}, tilesize::Dims, dims::Integer...) where {T}
    isbitstype(T) || throw(ArgumentError("tiles need an isbits element type, got $T"))
    out = [Array{T}(undef, tilesize) for _ in CartesianIndices(map(Int, dims))]
    taskpool(ctx) do tp
        for t in out
            spawn(tp, fill!, OUT(t), zero(T); name = "zeros_tiles")
        end
    end
    return out
end

@doc (@doc copy_tiles) zeros_tiles
