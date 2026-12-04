/* parsec_init / parsec_fini repeated in one process, running a DTD taskpool each round. */
#include <mpi.h>
#include <stdio.h>
#include "parsec.h"
#include "parsec/data_distribution.h"
#include "parsec/mca/device/device.h"
#include "parsec/interfaces/dtd/insert_function.h"
static double val;
static parsec_data_t *data;
static uint32_t rank_of_key(parsec_data_collection_t *d, parsec_data_key_t k){ (void)k; return d->myrank; }  /* every rank owns its copy */
static int32_t vpid_of_key(parsec_data_collection_t *d, parsec_data_key_t k){ (void)d;(void)k; return 0; }
static parsec_data_t *data_of_key(parsec_data_collection_t *d, parsec_data_key_t k){ (void)d;(void)k; return data; }
static int body(parsec_execution_stream_t *es, parsec_task_t *t) { double *v; (void)es; parsec_dtd_unpack_args(t, &v); *v += 1; return PARSEC_HOOK_RETURN_DONE; }
int main(int argc, char **argv) {
    int prov, rounds = 3, with_dtd = argc > 1, nodes, rank;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_MULTIPLE, &prov);
    MPI_Comm_size(MPI_COMM_WORLD, &nodes); MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    for (int r = 0; r < rounds; r++) {
        parsec_context_t *ctx = parsec_init(2, &argc, &argv);
        if (with_dtd) {
            parsec_data_collection_t dc;
            parsec_data_collection_init(&dc, nodes, rank);
            dc.rank_of_key = rank_of_key; dc.vpid_of_key = vpid_of_key; dc.data_of_key = data_of_key;
            parsec_dtd_data_collection_init(&dc);
            val = 0; data = parsec_data_create_with_type(&dc, 0, &val, sizeof(double), MPI_BYTE);
            parsec_taskpool_t *tp = parsec_dtd_taskpool_new();
            parsec_context_add_taskpool(ctx, tp);
            parsec_context_start(ctx);
            for (int i = 0; i < 100; i++)
                parsec_dtd_insert_task(tp, body, 0, PARSEC_DEV_CPU, "inc", PASSED_BY_REF, parsec_dtd_tile_of(&dc, 0), PARSEC_INOUT | PARSEC_AFFINITY, PARSEC_DTD_ARG_END);
            parsec_dtd_data_flush_all(tp, &dc);
            parsec_taskpool_wait(tp);
            parsec_context_wait(ctx);
            parsec_taskpool_free(tp);
            parsec_dtd_data_collection_fini(&dc);
            parsec_data_destroy(data);
            parsec_data_collection_destroy(&dc);
        }
        parsec_fini(&ctx);
        printf("round %d ok%s\n", r, with_dtd ? (val == 100 ? " (dtd result correct)" : " (DTD RESULT WRONG)") : ""); fflush(stdout);
    }
    MPI_Finalize(); return 0;
}
