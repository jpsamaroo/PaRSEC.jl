# Reference: LAPACK potrf from OpenBLAS with the same number of threads.
using LinearAlgebra, Printf
nth = parse(Int, ARGS[1]); n = length(ARGS) > 1 ? parse(Int, ARGS[2]) : 16384
BLAS.set_num_threads(nth)
M = let B = rand(n, n); B * B' + n * I end
LAPACK.potrf!('L', copy(M[1:512, 1:512]))
t = @elapsed LAPACK.potrf!('L', M)
@printf("RESULT lapack threads=%d n=%d wall=%.3f s gflops=%.1f\n", nth, n, t, n^3 / 3 / t / 1e9)
