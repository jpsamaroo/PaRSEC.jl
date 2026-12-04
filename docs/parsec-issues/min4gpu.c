/* Multi-GPU DTD reproducer: a task reading on one GPU what another GPU wrote.
 *
 * Five small arrays, four GPU tasks (c is INOUT, a and b are INPUT):
 *   T1: c=1 a=3 b=4     T2: c=3 a=0 b=4     T3: c=2 a=1 b=4     T4: c=2 a=0 b=3
 * Every array holds a version number. A task records the versions it sees on the
 * device, then stores version+1 in c. T4 must see version 1 of array 3 (written by T2).
 */
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>
#include "parsec.h"
#include "parsec/data_distribution.h"
#include "parsec/mca/device/device.h"
#include "parsec/mca/device/device_gpu.h"
#include "parsec/mca/device/cuda/device_cuda.h"
#include "parsec/interfaces/dtd/insert_function.h"

#define ND 5
#define NT 4
#define LEN 8
static double vals[ND][LEN];
static parsec_data_t *datas[ND];
static uint32_t rank_of_key(parsec_data_collection_t *d, parsec_data_key_t k){ (void)d;(void)k; return 0; }
static int32_t vpid_of_key(parsec_data_collection_t *d, parsec_data_key_t k){ (void)d;(void)k; return 0; }
static parsec_data_t *data_of_key(parsec_data_collection_t *d, parsec_data_key_t k){ (void)d; return datas[k]; }

typedef struct { double c, a, b; int dev; } obs_t;
static obs_t obs[NT];

static int body(parsec_device_gpu_module_t *gpu_device, parsec_gpu_task_t *gpu_task, parsec_gpu_exec_stream_t *gpu_stream)
{
    parsec_task_t *this_task = gpu_task->ec;
    int idx; void *h0, *h1, *h2;
    double buf[LEN];
    (void)gpu_stream;
    parsec_dtd_unpack_args(this_task, &idx, &h0, &h1, &h2);
    double *c = parsec_dtd_get_dev_ptr(this_task, 0);
    double *a = parsec_dtd_get_dev_ptr(this_task, 1);
    double *b = parsec_dtd_get_dev_ptr(this_task, 2);
    cudaMemcpy(&obs[idx].a, a, sizeof(double), cudaMemcpyDeviceToHost);
    cudaMemcpy(&obs[idx].b, b, sizeof(double), cudaMemcpyDeviceToHost);
    cudaMemcpy(buf, c, LEN * sizeof(double), cudaMemcpyDeviceToHost);
    obs[idx].c = buf[0];
    obs[idx].dev = ((parsec_device_cuda_module_t*)gpu_device)->cuda_index;
    for (int i = 0; i < LEN; i++) buf[i] += 1;
    cudaMemcpy(c, buf, LEN * sizeof(double), cudaMemcpyHostToDevice);
    return PARSEC_HOOK_RETURN_DONE;
}

int main(int argc, char **argv) {
    int prov; long trials = argc > 1 ? atol(argv[1]) : 400;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_MULTIPLE, &prov);
    parsec_context_t *ctx = parsec_init(8, &argc, &argv);
    int prog[NT][3] = {{1,3,4},{3,0,4},{2,1,4},{2,0,3}};
    obs_t ref[NT]; double v[ND] = {0};
    for (int i = 0; i < NT; i++) { ref[i].c = v[prog[i][0]]; ref[i].a = v[prog[i][1]]; ref[i].b = v[prog[i][2]]; v[prog[i][0]] += 1; }
    long bad = 0, split = 0;
    for (long trial = 0; trial < trials; trial++) {
        parsec_data_collection_t dc;
        parsec_data_collection_init(&dc, 1, 0);
        dc.rank_of_key = rank_of_key; dc.vpid_of_key = vpid_of_key; dc.data_of_key = data_of_key;
        parsec_dtd_data_collection_init(&dc);
        for (int i = 0; i < ND; i++) {
            for (int j = 0; j < LEN; j++) vals[i][j] = 0;
            datas[i] = parsec_data_create_with_type(&dc, i, vals[i], LEN * sizeof(double), MPI_BYTE);
        }
        parsec_taskpool_t *tp = parsec_dtd_taskpool_new();
        parsec_context_add_taskpool(ctx, tp);
        parsec_context_start(ctx);
        parsec_task_class_t *tc = parsec_dtd_create_task_class(tp, "step", sizeof(int), PARSEC_VALUE,
                PASSED_BY_REF, PARSEC_INOUT | PARSEC_AFFINITY, PASSED_BY_REF, PARSEC_INPUT, PASSED_BY_REF, PARSEC_INPUT, PARSEC_DTD_ARG_END);
        parsec_dtd_task_class_add_chore(tp, tc, PARSEC_DEV_CUDA, body);
        for (int i = 0; i < NT; i++)
            parsec_dtd_insert_task_with_task_class(tp, tc, 0, PARSEC_DEV_CUDA, PARSEC_DTD_EMPTY_FLAG, &i,
                PARSEC_DTD_EMPTY_FLAG, parsec_dtd_tile_of(&dc, prog[i][0]),
                PARSEC_DTD_EMPTY_FLAG, parsec_dtd_tile_of(&dc, prog[i][1]),
                PARSEC_DTD_EMPTY_FLAG, parsec_dtd_tile_of(&dc, prog[i][2]), PARSEC_DTD_ARG_END);
        parsec_dtd_data_flush_all(tp, &dc);
        parsec_taskpool_wait(tp);
        parsec_context_wait(ctx);
        parsec_dtd_task_class_release(tp, tc);
        parsec_taskpool_free(tp);
        int same = 1; for (int i = 1; i < NT; i++) same &= (obs[i].dev == obs[0].dev);
        split += !same;
        for (int i = 0; i < NT; i++)
            if (obs[i].c != ref[i].c || obs[i].a != ref[i].a || obs[i].b != ref[i].b) {
                if (bad < 4) printf("trial %ld: T%d on GPU %d saw (c,a,b) = (%g,%g,%g), expected (%g,%g,%g); devices of T1..T4: %d %d %d %d\n",
                                    trial, i+1, obs[i].dev, obs[i].c, obs[i].a, obs[i].b, ref[i].c, ref[i].a, ref[i].b, obs[0].dev, obs[1].dev, obs[2].dev, obs[3].dev);
                bad++;
            }
        parsec_dtd_data_collection_fini(&dc);
        for (int i = 0; i < ND; i++) parsec_data_destroy(datas[i]);
        parsec_data_collection_destroy(&dc);
    }
    printf("%ld wrong observations in %ld trials (%ld trials used more than one GPU)\n", bad, trials, split);
    parsec_fini(&ctx);
    MPI_Finalize();
    return bad != 0;
}
