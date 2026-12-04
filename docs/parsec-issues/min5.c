/* Pure C reproduction of the 5-task ordering failure, no Julia involved. */
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include "parsec.h"
#include "parsec/data_distribution.h"
#include "parsec/mca/device/device.h"
#include "parsec/interfaces/dtd/insert_function.h"

#define ND 6
static double vals[ND];
static parsec_data_t *datas[ND];
static uint32_t rank_of_key(parsec_data_collection_t *d, parsec_data_key_t k){ (void)d;(void)k; return 0; }
static int32_t vpid_of_key(parsec_data_collection_t *d, parsec_data_key_t k){ (void)d;(void)k; return 0; }
static parsec_data_t *data_of_key(parsec_data_collection_t *d, parsec_data_key_t k){ (void)d; return datas[k]; }

typedef struct { double c, a, b; } obs_t;
static obs_t obs[5];
static int body(parsec_execution_stream_t *es, parsec_task_t *t) {
    int idx; double *c, *a, *b; (void)es;
    parsec_dtd_unpack_args(t, &idx, &c, &a, &b);
    obs[idx].c = *c; obs[idx].a = *a; obs[idx].b = *b;
    volatile double s = 0; for (int j = 1; j < 3000; j++) s += sin(j);
    *c += 1;
    return PARSEC_HOOK_RETURN_DONE;
}
int main(int argc, char **argv) {
    int prov, legacy = argc > 2 && argv[2][0] == 'l', nth = argc > 1 ? atoi(argv[1]) : 2;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_MULTIPLE, &prov);
    parsec_context_t *ctx = parsec_init(nth, &argc, &argv);
    int prog[5][3] = {{5,2,1},{5,1,3},{4,3,2},{2,3,0},{3,1,0}};
    obs_t ref[5]; double v[ND] = {0};
    for (int i = 0; i < 5; i++) { ref[i].c = v[prog[i][0]]; ref[i].a = v[prog[i][1]]; ref[i].b = v[prog[i][2]]; v[prog[i][0]] += 1; }
    long bad = 0, trials = argc > 3 ? atol(argv[3]) : 3000;
    for (long trial = 0; trial < trials; trial++) {
        parsec_data_collection_t dc;
        parsec_data_collection_init(&dc, 1, 0);
        dc.rank_of_key = rank_of_key; dc.vpid_of_key = vpid_of_key; dc.data_of_key = data_of_key;
        parsec_dtd_data_collection_init(&dc);
        for (int i = 0; i < ND; i++) { vals[i] = 0; datas[i] = parsec_data_create_with_type(&dc, i, &vals[i], sizeof(double), MPI_BYTE); }
        parsec_taskpool_t *tp = parsec_dtd_taskpool_new();
        parsec_context_add_taskpool(ctx, tp);
        parsec_context_start(ctx);
        parsec_task_class_t *tc = NULL;
        if (!legacy) {
            tc = parsec_dtd_create_task_class(tp, "step", sizeof(int), PARSEC_VALUE,
                    PASSED_BY_REF, PARSEC_INOUT | PARSEC_AFFINITY, PASSED_BY_REF, PARSEC_INPUT, PASSED_BY_REF, PARSEC_INPUT, PARSEC_DTD_ARG_END);
            parsec_dtd_task_class_add_chore(tp, tc, PARSEC_DEV_CPU, body);
        }
        for (int i = 0; i < 5; i++) {
            if (legacy)
                parsec_dtd_insert_task(tp, body, 0, PARSEC_DEV_CPU, "step", sizeof(int), &i, PARSEC_VALUE,
                    PASSED_BY_REF, parsec_dtd_tile_of(&dc, prog[i][0]), PARSEC_INOUT | PARSEC_AFFINITY,
                    PASSED_BY_REF, parsec_dtd_tile_of(&dc, prog[i][1]), PARSEC_INPUT,
                    PASSED_BY_REF, parsec_dtd_tile_of(&dc, prog[i][2]), PARSEC_INPUT, PARSEC_DTD_ARG_END);
            else
                parsec_dtd_insert_task_with_task_class(tp, tc, 0, PARSEC_DEV_CPU, PARSEC_DTD_EMPTY_FLAG, &i,
                    PARSEC_DTD_EMPTY_FLAG, parsec_dtd_tile_of(&dc, prog[i][0]),
                    PARSEC_DTD_EMPTY_FLAG, parsec_dtd_tile_of(&dc, prog[i][1]),
                    PARSEC_DTD_EMPTY_FLAG, parsec_dtd_tile_of(&dc, prog[i][2]), PARSEC_DTD_ARG_END);
        }
        parsec_dtd_data_flush_all(tp, &dc);
        parsec_taskpool_wait(tp);
        parsec_context_wait(ctx);
        if (tc) parsec_dtd_task_class_release(tp, tc);
        parsec_taskpool_free(tp);
        for (int i = 0; i < 5; i++)
            if (obs[i].c != ref[i].c || obs[i].a != ref[i].a || obs[i].b != ref[i].b) {
                if (bad < 5) printf("trial %ld task %d observed (%g,%g,%g) expected (%g,%g,%g)\n", trial, i+1, obs[i].c, obs[i].a, obs[i].b, ref[i].c, ref[i].a, ref[i].b);
                bad++;
            }
        parsec_dtd_data_collection_fini(&dc);
        for (int i = 0; i < ND; i++) parsec_data_destroy(datas[i]);
        parsec_data_collection_destroy(&dc);
    }
    printf("%s path, %d threads: %ld wrong observations in %ld trials\n", legacy ? "legacy insert_task" : "task-class", nth, bad, trials);
    parsec_fini(&ctx);
    MPI_Finalize();
    return bad != 0;
}
