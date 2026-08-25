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

    const perf_stamp_t b0 = read_perf_stamp();

    tiled_matmul_auto(MAT_DIM_I, MAT_DIM_J, MAT_DIM_K,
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
    printf("Host/pre-fence cycles, instret: %llu, %llu\n",
            (unsigned long long)pre_fence_cycles,
            (unsigned long long)pre_fence_instret);
    printf("Drain cycles, instret: %llu, %llu\n",
            (unsigned long long)drain_cycles,
            (unsigned long long)drain_instret);
    printf("Accelerator E2E cycles, instret: %llu, %llu\n",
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

