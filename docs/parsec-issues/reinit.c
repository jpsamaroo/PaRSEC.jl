#include <mpi.h>
#include <stdio.h>
#include "parsec.h"
int main(int argc, char **argv) {
    int prov; MPI_Init_thread(&argc, &argv, MPI_THREAD_MULTIPLE, &prov);
    for (int r = 0; r < 3; r++) {
        parsec_context_t *ctx = parsec_init(2, &argc, &argv);
        printf("round %d init ok\n", r); fflush(stdout);
        parsec_fini(&ctx);
        printf("round %d fini ok\n", r); fflush(stdout);
    }
    MPI_Finalize(); return 0;
}
