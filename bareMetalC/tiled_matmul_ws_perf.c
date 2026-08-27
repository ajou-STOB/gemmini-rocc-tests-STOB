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

#define GEMMINI_DIAG_TRAFFIC 0
#define GEMMINI_DIAG_PHASES 1
#define GEMMINI_DIAG_FRONTEND_WAITS 2
#define GEMMINI_DIAG_OPERAND_WAITS 3
#define GEMMINI_DIAG_EXECUTE 4
#define GEMMINI_DIAG_REUSE_POLICY 5

#ifndef GEMMINI_DIAG_PASS
#define GEMMINI_DIAG_PASS GEMMINI_DIAG_TRAFFIC
#endif

#ifndef GEMMINI_DIAGNOSTICS
#define GEMMINI_DIAGNOSTICS 1
#endif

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

#if GEMMINI_DIAGNOSTICS
static void configure_diagnostic_counters(void) {
#if GEMMINI_DIAG_PASS == GEMMINI_DIAG_TRAFFIC
    static const size_t counter_codes[8] = {
        RDMA_A_BYTES, RDMA_B_BYTES, RDMA_D_BYTES, RDMA_OTHER_BYTES,
        WDMA_BYTES_SENT, LOAD2_ALLOCATED,
        REUSE_CONFIG_ACCEPTED, REUSE_ACTIVE,
    };
#elif GEMMINI_DIAG_PASS == GEMMINI_DIAG_PHASES
    static const size_t counter_codes[8] = {
        MAIN_LD_CYCLES, MAIN_ST_CYCLES, MAIN_EX_CYCLES,
        MAIN_LD_ST_CYCLES, MAIN_LD_EX_CYCLES, MAIN_ST_EX_CYCLES,
        MAIN_LD_ST_EX_CYCLES, EXE_ACTIVE_CYCLE,
    };
#elif GEMMINI_DIAG_PASS == GEMMINI_DIAG_FRONTEND_WAITS
    static const size_t counter_codes[8] = {
        LOAD_DMA_WAIT_CYCLE, LOAD_SCRATCHPAD_WAIT_CYCLE,
        STORE_DMA_WAIT_CYCLE, STORE_SCRATCHPAD_WAIT_CYCLE,
        RDMA_TLB_WAIT_CYCLES, RDMA_TL_WAIT_CYCLES,
        WDMA_TLB_WAIT_CYCLES, WDMA_TL_WAIT_CYCLES,
    };
#elif GEMMINI_DIAG_PASS == GEMMINI_DIAG_OPERAND_WAITS
    static const size_t counter_codes[8] = {
        SCRATCHPAD_A_WAIT_CYCLE, SCRATCHPAD_B_WAIT_CYCLE,
        SCRATCHPAD_D_WAIT_CYCLE, ACC_A_WAIT_CYCLE,
        ACC_B_WAIT_CYCLE, ACC_D_WAIT_CYCLE,
        EXE_CONTROL_Q_BLOCK_CYCLE, RESERVATION_STATION_FULL_CYCLES,
    };
#elif GEMMINI_DIAG_PASS == GEMMINI_DIAG_EXECUTE
    static const size_t counter_codes[8] = {
        EXE_PRELOAD_HAZ_CYCLE, EXE_OVERLAP_HAZ_CYCLE,
        RESERVATION_STATION_ACTIVE_CYCLES, LOOP_MATMUL_ACTIVE_CYCLES,
        A_GARBAGE_CYCLES, B_GARBAGE_CYCLES, D_GARBAGE_CYCLES,
        EXE_FLUSH_CYCLE,
    };
#elif GEMMINI_DIAG_PASS == GEMMINI_DIAG_REUSE_POLICY
    static const size_t counter_codes[8] = {
        REUSE_CONFIG_RECEIVED, REUSE_CONFIG_ACCEPTED, REUSE_CONFIG_REJECTED,
        REUSE_FIRST_CONSUMER, REUSE_SECOND_CONSUMER,
        REUSE_DESCRIPTOR_MISMATCH_ABORT, REUSE_UNSUPPORTED_ABORT,
        REUSE_AUTO_CLEAR,
    };
#else
#error Unsupported GEMMINI_DIAG_PASS
#endif

    for (size_t i = 0; i < 8; i++)
        counter_configure(i, counter_codes[i]);
}

static void print_diagnostic_counters(void) {
#if GEMMINI_DIAG_PASS == GEMMINI_DIAG_TRAFFIC
    static const char *counter_names[8] = {
        "A useful RDMA bytes", "B useful RDMA bytes",
        "D useful RDMA bytes", "other useful RDMA bytes",
        "WDMA bytes", "LOAD2 allocated",
        "reuse config accepted", "final reuse active",
    };
#elif GEMMINI_DIAG_PASS == GEMMINI_DIAG_PHASES
    static const char *counter_names[8] = {
        "load-only cycles", "store-only cycles", "execute-only cycles",
        "load-store cycles", "load-execute cycles", "store-execute cycles",
        "load-store-execute cycles", "execute active cycles",
    };
#elif GEMMINI_DIAG_PASS == GEMMINI_DIAG_FRONTEND_WAITS
    static const char *counter_names[8] = {
        "load DMA wait cycles", "load scratchpad wait cycles",
        "store DMA wait cycles", "store scratchpad wait cycles",
        "RDMA TLB wait cycles", "RDMA TL wait cycles",
        "WDMA TLB wait cycles", "WDMA TL wait cycles",
    };
#elif GEMMINI_DIAG_PASS == GEMMINI_DIAG_OPERAND_WAITS
    static const char *counter_names[8] = {
        "scratchpad A wait cycles", "scratchpad B wait cycles",
        "scratchpad D wait cycles", "accumulator A wait cycles",
        "accumulator B wait cycles", "accumulator D wait cycles",
        "execute control queue blocked cycles", "reservation station full cycles",
    };
#elif GEMMINI_DIAG_PASS == GEMMINI_DIAG_EXECUTE
    static const char *counter_names[8] = {
        "execute preload hazard cycles", "execute overlap hazard cycles",
        "reservation station active cycles", "loop matmul active cycles",
        "A garbage cycles", "B garbage cycles", "D garbage cycles",
        "execute flush cycles",
    };
#elif GEMMINI_DIAG_PASS == GEMMINI_DIAG_REUSE_POLICY
    static const char *counter_names[8] = {
        "reuse config received", "reuse config accepted",
        "reuse config rejected", "reuse first consumer",
        "reuse second consumer", "reuse descriptor mismatch abort",
        "reuse unsupported abort", "reuse auto-clear",
    };
#endif

    printf("Diagnostic pass: %d\n", GEMMINI_DIAG_PASS);
    for (size_t i = 0; i < 8; i++)
        printf("Diagnostic %s: %u\n", counter_names[i], counter_read(i));
}
#endif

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

#if GEMMINI_DIAGNOSTICS
    configure_diagnostic_counters();
    counter_reset();
    gemmini_fence();
#endif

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

#if GEMMINI_DIAGNOSTICS
    counter_snapshot_take();
    gemmini_fence();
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
#if GEMMINI_DIAGNOSTICS
    print_diagnostic_counters();
#endif

  exit(0);
}

