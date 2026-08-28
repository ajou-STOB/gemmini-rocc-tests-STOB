// See LICENSE for license details.

#include <stdint.h>
#include <stddef.h>
#include <assert.h>
#include <stdlib.h>
#include <stdio.h>
#ifndef BAREMETAL
#include <sys/mman.h>
#endif
#include "include/gemmini_testutils.h"

#define ACTIVATION NO_ACTIVATION

#define NO_BIAS 0
#define REPEATING_BIAS 1

#define A_TRANSPOSE 0
#define B_TRANSPOSE 0

#define EMPTY_STAMP_SAMPLES 9

#ifndef GEMMINI_STRONG_CORRECTNESS
#define GEMMINI_STRONG_CORRECTNESS 0
#endif

#ifndef BAREMETAL

#define MAT_DIM_I 128
#define MAT_DIM_K 512
#define MAT_DIM_J 256

#else

#define MAT_DIM_I 128
#define MAT_DIM_K 256
#define MAT_DIM_J 256

#endif

#if A_TRANSPOSE==0
#define A_STRIDE MAT_DIM_K
#else
#define A_STRIDE MAT_DIM_I
#endif

#if B_TRANSPOSE==0
#define B_STRIDE MAT_DIM_J
#else
#define B_STRIDE MAT_DIM_K
#endif

typedef struct {
    uint64_t cycles;
    uint64_t instret;
} perf_stamp_t;

static inline __attribute__((always_inline)) perf_stamp_t read_perf_stamp(void) {
    perf_stamp_t stamp;
    asm volatile (
        "rdcycle %0\n"
        "rdinstret %1"
        : "=r" (stamp.cycles), "=r" (stamp.instret)
        :
        : "memory");
    return stamp;
}

static void sort_samples(uint64_t samples[EMPTY_STAMP_SAMPLES]) {
    for (size_t i = 1; i < EMPTY_STAMP_SAMPLES; i++) {
        const uint64_t sample = samples[i];
        size_t j = i;

        while (j > 0 && samples[j - 1] > sample) {
            samples[j] = samples[j - 1];
            j--;
        }

        samples[j] = sample;
    }
}

int main() {
#ifndef BAREMETAL
    if (mlockall(MCL_CURRENT | MCL_FUTURE) != 0) {
      perror("mlockall failed");
      exit(1);
    }
#endif

    gemmini_flush(0);

#if A_TRANSPOSE==0
    static elem_t full_A[MAT_DIM_I][MAT_DIM_K] row_align(1);
#else
    static elem_t full_A[MAT_DIM_K][MAT_DIM_I] row_align(1);
#endif

#if B_TRANSPOSE==0
    static elem_t full_B[MAT_DIM_K][MAT_DIM_J] row_align(1);
#else
    static elem_t full_B[MAT_DIM_J][MAT_DIM_K] row_align(1);
#endif

    static elem_t full_C[MAT_DIM_I][MAT_DIM_J] row_align(1);
    static acc_t full_D[MAT_DIM_I][MAT_DIM_J] row_align_acc(1);

    static elem_t gold[MAT_DIM_I][MAT_DIM_J];

#if GEMMINI_STRONG_CORRECTNESS
    for (size_t i = 0; i < MAT_DIM_I; i++)
        for (size_t k = 0; k < MAT_DIM_K; k++)
            full_A[i][k] = 1;

    for (size_t k = 0; k < MAT_DIM_K; k++)
        for (size_t j = 0; j < MAT_DIM_J; j++)
            full_B[k][j] = (elem_t)((k + j) % 3) - 1;

    for (size_t j = 0; j < MAT_DIM_J; j++)
        full_D[0][j] = (acc_t)(j % 5) - 2;

    for (size_t j = 0; j < MAT_DIM_J; j++) {
        acc_t value = full_D[0][j];
        for (size_t k = 0; k < MAT_DIM_K; k++)
            value += full_B[k][j];
        value = value > 127 ? 127 : value;
        value = value < -128 ? -128 : value;
        for (size_t i = 0; i < MAT_DIM_I; i++)
            gold[i][j] = (elem_t)value;
    }
#endif

    uint64_t empty_cycles[EMPTY_STAMP_SAMPLES];
    uint64_t empty_instret[EMPTY_STAMP_SAMPLES];

    for (size_t i = 0; i < EMPTY_STAMP_SAMPLES; i++) {
        const perf_stamp_t before = read_perf_stamp();
        const perf_stamp_t after = read_perf_stamp();
        empty_cycles[i] = after.cycles - before.cycles;
        empty_instret[i] = after.instret - before.instret;
    }

    sort_samples(empty_cycles);
    sort_samples(empty_instret);

    printf("Starting gemmini matmul\n");
    printf("I: %d, J: %d, K: %d\n", MAT_DIM_I, MAT_DIM_J, MAT_DIM_K);
    printf("NO_BIAS: %d, REPEATING_BIAS: %d\n", NO_BIAS, REPEATING_BIAS);
    printf("A_TRANSPOSE: %d, B_TRANSPOSE: %d\n", A_TRANSPOSE, B_TRANSPOSE);

#if defined(GEMMINI_PERF_METRICS) && GEMMINI_PERF_METRICS
    counter_configure(0, RDMA_BYTES_REC);
    counter_configure(1, WDMA_BYTES_SENT);
    counter_reset();
    gemmini_fence();
#endif

    const perf_stamp_t b0 = read_perf_stamp();

    const uint64_t actual_tiling = tiled_matmul_auto(MAT_DIM_I, MAT_DIM_J, MAT_DIM_K,
            (elem_t*)full_A, (elem_t*)full_B, NO_BIAS ? NULL : &full_D[0][0], (elem_t*)full_C,
            A_STRIDE, B_STRIDE, MAT_DIM_J, MAT_DIM_J,
            MVIN_SCALE_IDENTITY, MVIN_SCALE_IDENTITY, MVIN_SCALE_IDENTITY,
            ACTIVATION, ACC_SCALE_IDENTITY, 0, REPEATING_BIAS,
            A_TRANSPOSE, B_TRANSPOSE,
            false, false,
            0,
            WS);

    const perf_stamp_t b1 = read_perf_stamp();
    gemmini_fence();
    const perf_stamp_t b2 = read_perf_stamp();

    const size_t actual_tile_I = actual_tiling & UINT64_C(0xffff);
    const size_t actual_tile_J = (actual_tiling >> 16) & UINT64_C(0xffff);
    const size_t actual_tile_K = (actual_tiling >> 32) & UINT64_C(0xffff);
    const size_t actual_I0 =
        (MAT_DIM_I + actual_tile_I * DIM - 1) / (actual_tile_I * DIM);
    const size_t actual_J0 =
        (MAT_DIM_J + actual_tile_J * DIM - 1) / (actual_tile_J * DIM);
    const size_t actual_K0 =
        (MAT_DIM_K + actual_tile_K * DIM - 1) / (actual_tile_K * DIM);

    if (actual_tile_I != 5 || actual_tile_J != 6 || actual_tile_K != 16 ||
        actual_I0 != 2 || actual_J0 != 3 || actual_K0 != 1) {
        printf(
            "Tiling check: FAIL tile=%u x %u x %u I0/J0/K0=%u/%u/%u\n",
            (unsigned)actual_tile_I, (unsigned)actual_tile_J,
            (unsigned)actual_tile_K, (unsigned)actual_I0,
            (unsigned)actual_J0, (unsigned)actual_K0);
        exit(1);
    }

#if defined(GEMMINI_PERF_METRICS) && GEMMINI_PERF_METRICS
    const uint32_t rdma_bytes = counter_read(0);
    const uint32_t wdma_bytes = counter_read(1);

    printf("Tiling: tile=5 x 6 x 16 I0/J0/K0=2/3/1\n");
    printf("Tiling check: PASS\n");
    printf("RDMA total bytes: %u\n", rdma_bytes);
    printf("WDMA total bytes: %u\n", wdma_bytes);
#endif

    const uint64_t pre_fence_cycles = b1.cycles - b0.cycles;
    const uint64_t pre_fence_instret = b1.instret - b0.instret;
    const uint64_t drain_cycles = b2.cycles - b1.cycles;
    const uint64_t drain_instret = b2.instret - b1.instret;
    const uint64_t e2e_cycles = b2.cycles - b0.cycles;
    const uint64_t e2e_instret = b2.instret - b0.instret;

    printf("Empty stamp cycles min/median: %llu/%llu\n",
            (unsigned long long)empty_cycles[0],
            (unsigned long long)empty_cycles[EMPTY_STAMP_SAMPLES / 2]);
    printf("Empty stamp instret min/median: %llu/%llu\n",
            (unsigned long long)empty_instret[0],
            (unsigned long long)empty_instret[EMPTY_STAMP_SAMPLES / 2]);
    printf("API-complete cycles, instret: %llu, %llu\n",
            (unsigned long long)pre_fence_cycles,
            (unsigned long long)pre_fence_instret);
    printf("Outer fence cycles, instret: %llu, %llu\n",
            (unsigned long long)drain_cycles,
            (unsigned long long)drain_instret);
    printf("E2E cycles, instret: %llu, %llu\n",
            (unsigned long long)e2e_cycles,
            (unsigned long long)e2e_instret);

    const uint64_t total_macs = MAT_DIM_I * MAT_DIM_J * MAT_DIM_K;
    const uint64_t ideal_cycles = total_macs / (DIM * DIM);
    const uint64_t utilization = 100 * ideal_cycles / e2e_cycles;
    printf("Total macs: %llu\n", total_macs);
    printf("Ideal cycles: %llu\n", ideal_cycles);
    printf("Utilization: %llu%%\n", utilization);

    if (!MAT_IS_EQUAL(MAT_DIM_I, MAT_DIM_J, full_C, gold)) {
        printf("Correctness: FAIL\n");
        exit(1);
    }

    printf("Correctness: PASS\n");

  exit(0);
}

