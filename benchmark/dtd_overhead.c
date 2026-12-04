/* C baseline for overhead.jl: empty DTD tasks with one INOUT flow on 64 tiles. */
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include "parsec.h"
#include "parsec/data_distribution.h"
#include "parsec/mca/device/device.h"
#include "parsec/interfaces/dtd/insert_function.h"
#define ND 64
static double vals[ND];
static parsec_data_t *datas[ND];
static uint32_t rank_of_key(parsec_data_collection_t *d, parsec_data_key_t k){ (void)d;(void)k; return 0; }
static int32_t vpid_of_key(parsec_data_collection_t *d, parsec_data_key_t k){ (void)d;(void)k; return 0; }
static parsec_data_t *data_of_key(parsec_data_collection_t *d, parsec_data_key_t k){ (void)d; return datas[k]; }
static int body(parsec_execution_stream_t *es, parsec_task_t *t) { (void)es; (void)t; return PARSEC_HOOK_RETURN_DONE; }
static double now(void){ struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return ts.tv_sec + 1e-9 * ts.tv_nsec; }
int main(int argc, char **argv) {
    int prov, nth = argc > 1 ? atoi(argv[1]) : 1, nflows = argc > 2 ? atoi(argv[2]) : 1; long N = 400000;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_MULTIPLE, &prov);
    parsec_context_t *ctx = parsec_init(nth, &argc, &argv);
    parsec_data_collection_t dc;
    parsec_data_collection_init(&dc, 1, 0);
    dc.rank_of_key = rank_of_key; dc.vpid_of_key = vpid_of_key; dc.data_of_key = data_of_key;
    parsec_dtd_data_collection_init(&dc);
    for (int i = 0; i < ND; i++) datas[i] = parsec_data_create_with_type(&dc, i, &vals[i], sizeof(double), MPI_BYTE);
    parsec_taskpool_t *tp = parsec_dtd_taskpool_new();
    parsec_context_add_taskpool(ctx, tp);
    parsec_context_start(ctx);
    double t0 = now();
    for (long i = 0; i < N; i++) {
        if (nflows == 1)
            parsec_dtd_insert_task(tp, body, 0, PARSEC_DEV_CPU, "nop", sizeof(long), &i, PARSEC_VALUE,
                PASSED_BY_REF, parsec_dtd_tile_of(&dc, i % ND), PARSEC_INOUT | PARSEC_AFFINITY, PARSEC_DTD_ARG_END);
        else
            parsec_dtd_insert_task(tp, body, 0, PARSEC_DEV_CPU, "nop3", sizeof(long), &i, PARSEC_VALUE,
                PASSED_BY_REF, parsec_dtd_tile_of(&dc, i % ND), PARSEC_INOUT | PARSEC_AFFINITY,
                PASSED_BY_REF, parsec_dtd_tile_of(&dc, (i + 21) % ND), PARSEC_INPUT,
                PASSED_BY_REF, parsec_dtd_tile_of(&dc, (i + 42) % ND), PARSEC_INPUT, PARSEC_DTD_ARG_END);
    }
    double t1 = now();
    parsec_dtd_data_flush_all(tp, &dc);
    parsec_taskpool_wait(tp);
    double t2 = now();
    printf("RESULT overhead C threads=%d %s total=%.2f us/task  insert=%.2f us/task\n", nth,
           nflows == 1 ? "1 INOUT (64 chains)   " : "1 INOUT + 2 IN        ", 1e6 * (t2 - t0) / N, 1e6 * (t1 - t0) / N);
    parsec_context_wait(ctx);
    parsec_taskpool_free(tp);
    parsec_fini(&ctx); MPI_Finalize(); return 0;
}
