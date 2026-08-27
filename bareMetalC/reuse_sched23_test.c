// See LICENSE for license details.

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include "include/gemmini_testutils.h"

#define MAX_CONSUMERS 6
#define POLICY_COUNTERS 8

#ifndef GEMMINI_REUSE23_RTL_CHECKS
#define GEMMINI_REUSE23_RTL_CHECKS 1
#endif

#define gemmini_loop_ws_config_reuse_raw(rs1, rs2) \
  ROCC_INSTRUCTION_RS1_RS2(XCUSTOM_ACC, rs1, rs2, k_LOOP_WS_CONFIG_REUSE)

static elem_t inputs[MAX_CONSUMERS][DIM][DIM] row_align(1);
static elem_t weights[2][DIM][DIM] row_align(1);
static acc_t bias[DIM][DIM] row_align_acc(1);
static elem_t outputs[MAX_CONSUMERS][DIM][DIM] row_align(1);
static elem_t gold[MAX_CONSUMERS][DIM][DIM];

static const size_t base_policy_events[6] = {
    REUSE_CONFIG_RECEIVED,
    REUSE_CONFIG_ACCEPTED,
    REUSE_CONFIG_REJECTED,
    REUSE_FIRST_CONSUMER,
    REUSE_SECOND_CONSUMER,
    REUSE_AUTO_CLEAR,
};

static void initialize_data(void) {
  for (size_t n = 0; n < MAX_CONSUMERS; n++) {
    for (size_t i = 0; i < DIM; i++) {
      for (size_t j = 0; j < DIM; j++) {
        inputs[n][i][j] = (elem_t)((n + i + 2 * j) % 3) - 1;
        outputs[n][i][j] = 0;
      }
    }
  }

  for (size_t w = 0; w < 2; w++) {
    for (size_t i = 0; i < DIM; i++) {
      for (size_t j = 0; j < DIM; j++)
        weights[w][i][j] = (elem_t)((w + 2 * i + j) % 3) - 1;
    }
  }

  for (size_t i = 0; i < DIM; i++) {
    for (size_t j = 0; j < DIM; j++)
      bias[i][j] = (acc_t)((i + j) % 5) - 2;
  }
}

static void prepare_result(size_t consumer, size_t weight) {
  for (size_t i = 0; i < DIM; i++) {
    for (size_t j = 0; j < DIM; j++) {
      acc_t value = bias[i][j];
      outputs[consumer][i][j] = 0;
      for (size_t k = 0; k < DIM; k++)
        value += inputs[consumer][i][k] * weights[weight][k][j];
      value = value > elem_t_max ? elem_t_max : value;
      value = value < elem_t_min ? elem_t_min : value;
      gold[consumer][i][j] = (elem_t)value;
    }
  }
}

static void issue_consumer(size_t consumer, size_t weight, int a_slot) {
  gemmini_loop_ws(
      1, 1, 1, 0, 0, 0,
      inputs[consumer], weights[weight], bias, outputs[consumer],
      DIM, DIM, DIM, DIM,
      false, false, false, false, true, NO_ACTIVATION,
      a_slot, 0, false);
}

static bool outputs_match(size_t count) {
  for (size_t consumer = 0; consumer < count; consumer++) {
    if (!is_equal(outputs[consumer], gold[consumer])) {
      printf("consumer %u output mismatch\n", (unsigned)consumer);
      for (size_t i = 0; i < DIM; i++) {
        for (size_t j = 0; j < DIM; j++) {
          if (outputs[consumer][i][j] != gold[consumer][i][j]) {
            printf(
                "first mismatch row=%u col=%u actual=%d expected=%d\n",
                (unsigned)i, (unsigned)j,
                outputs[consumer][i][j], gold[consumer][i][j]);
            return false;
          }
        }
      }
      return false;
    }
  }
  return true;
}

static void configure_policy_counters(size_t extra_6, size_t extra_7) {
  for (size_t i = 0; i < 6; i++)
    counter_configure(i, base_policy_events[i]);
  counter_configure(6, extra_6);
  counter_configure(7, extra_7);
  counter_reset();
}

static bool policy_counts_match(
    const char *name,
    const uint32_t expected[POLICY_COUNTERS]) {
#if GEMMINI_REUSE23_RTL_CHECKS
  uint32_t actual[POLICY_COUNTERS];
  bool match = true;

  for (size_t i = 0; i < POLICY_COUNTERS; i++) {
    actual[i] = counter_read(i);
    if (actual[i] != expected[i])
      match = false;
  }

  counter_configure(7, REUSE_ACTIVE);
  const uint32_t final_active = counter_read(7);
  if (final_active != 0)
    match = false;

  printf(
      "%s counters received=%u accepted=%u rejected=%u first=%u second=%u "
      "auto-clear=%u extra6=%u extra7=%u final-active=%u\n",
      name,
      actual[0], actual[1], actual[2], actual[3], actual[4],
      actual[5], actual[6], actual[7], final_active);
  return match;
#else
  (void)expected;
  printf("%s policy counters skipped in functional model\n", name);
  return true;
#endif
}

static void begin_case(size_t extra_6, size_t extra_7) {
  gemmini_flush(0);
  gemmini_fence();
  gemmini_extended_config_ex(
      WEIGHT_STATIONARY, NO_ACTIVATION, 0, 1, false, false);
  gemmini_extended_config_st(
      DIM * sizeof(elem_t), NO_ACTIVATION, ACC_SCALE_IDENTITY);
  gemmini_extended3_config_ld(
      DIM * sizeof(elem_t), MVIN_SCALE_IDENTITY, false, 0);
  gemmini_extended3_config_ld(
      DIM * sizeof(elem_t), MVIN_SCALE_IDENTITY, false, 1);
  gemmini_extended3_config_ld(
      DIM * sizeof(acc_t), MVIN_SCALE_IDENTITY, false, 2);
#if GEMMINI_REUSE23_RTL_CHECKS
  configure_policy_counters(extra_6, extra_7);
#else
  (void)extra_6;
  (void)extra_7;
#endif
}

static bool test_t0(void) {
  static const uint32_t expected[POLICY_COUNTERS] = {0, 0, 0, 0, 0, 0, 0, 0};
  begin_case(REUSE_DESCRIPTOR_MISMATCH_ABORT, REUSE_UNSUPPORTED_ABORT);
  prepare_result(0, 0);
  issue_consumer(0, 0, 1);
  gemmini_fence();
  return outputs_match(1) && policy_counts_match("T0", expected);
}

static bool test_t1(void) {
  static const uint32_t expected[POLICY_COUNTERS] = {1, 1, 0, 1, 1, 1, 0, 0};
  begin_case(REUSE_EXPLICIT_CLEAR, REUSE_FLUSH_CLEAR);
  gemmini_loop_ws_config_reuse(1);
  for (size_t n = 0; n < 2; n++) {
    prepare_result(n, 0);
    issue_consumer(n, 0, (n & 1) + 1);
  }
  gemmini_fence();
  return outputs_match(2) && policy_counts_match("T1", expected);
}

static bool test_t2(void) {
  static const uint32_t expected[POLICY_COUNTERS] = {1, 1, 0, 3, 3, 1, 0, 0};
  begin_case(REUSE_DESCRIPTOR_MISMATCH_ABORT, REUSE_UNSUPPORTED_ABORT);
  gemmini_loop_ws_config_reuse(3);
  for (size_t n = 0; n < MAX_CONSUMERS; n++) {
    prepare_result(n, 0);
    issue_consumer(n, 0, (n & 1) + 1);
  }
  gemmini_fence();
  return outputs_match(MAX_CONSUMERS) &&
      policy_counts_match("T2", expected);
}

static bool test_t3(void) {
  static const uint32_t expected[POLICY_COUNTERS] = {2, 2, 0, 2, 2, 2, 0, 0};
  begin_case(REUSE_DESCRIPTOR_MISMATCH_ABORT, REUSE_UNSUPPORTED_ABORT);
  for (size_t pair = 0; pair < 2; pair++) {
    gemmini_loop_ws_config_reuse(1);
    for (size_t phase = 0; phase < 2; phase++) {
      const size_t n = 2 * pair + phase;
      prepare_result(n, 0);
      issue_consumer(n, 0, phase + 1);
    }
    if (pair == 0)
      gemmini_fence();
  }
  gemmini_fence();
  return outputs_match(4) && policy_counts_match("T3", expected);
}

static bool test_t4(void) {
  static const uint32_t expected[POLICY_COUNTERS] = {2, 1, 0, 1, 0, 0, 1, 0};
  begin_case(REUSE_EXPLICIT_CLEAR, REUSE_DESCRIPTOR_MISMATCH_ABORT);
  gemmini_loop_ws_config_reuse(1);
  prepare_result(0, 0);
  issue_consumer(0, 0, 1);
  gemmini_loop_ws_config_reuse(0);
  prepare_result(1, 0);
  issue_consumer(1, 0, 1);
  gemmini_fence();
  return outputs_match(2) && policy_counts_match("T4", expected);
}

static bool test_t5(void) {
  static const uint32_t expected[POLICY_COUNTERS] = {1, 1, 0, 1, 0, 0, 1, 0};
  begin_case(REUSE_DESCRIPTOR_MISMATCH_ABORT, REUSE_UNSUPPORTED_ABORT);
  gemmini_loop_ws_config_reuse(1);
  prepare_result(0, 0);
  issue_consumer(0, 0, 1);
  prepare_result(1, 1);
  issue_consumer(1, 1, 2);
  gemmini_fence();
  return outputs_match(2) && policy_counts_match("T5", expected);
}

static bool test_t6(void) {
  static const uint32_t expected[POLICY_COUNTERS] = {1, 0, 1, 0, 0, 0, 0, 0};
  begin_case(REUSE_DESCRIPTOR_MISMATCH_ABORT, REUSE_UNSUPPORTED_ABORT);
  gemmini_loop_ws_config_reuse_raw((1ULL << 8) | 1, 0);
  prepare_result(0, 0);
  issue_consumer(0, 0, 1);
  gemmini_fence();
  return outputs_match(1) && policy_counts_match("T6", expected);
}

static bool test_t7(void) {
  static const uint32_t expected[POLICY_COUNTERS] = {1, 1, 0, 1, 0, 0, 1, 0};
  begin_case(REUSE_FLUSH_CLEAR, REUSE_UNSUPPORTED_ABORT);
  gemmini_loop_ws_config_reuse(1);
  prepare_result(0, 0);
  issue_consumer(0, 0, 1);
  gemmini_flush(0);
  prepare_result(1, 0);
  issue_consumer(1, 0, 1);
  gemmini_fence();
  return outputs_match(2) && policy_counts_match("T7", expected);
}

int main(void) {
  initialize_data();

  bool (*const tests[])(void) = {
      test_t0, test_t1, test_t2, test_t3,
      test_t4, test_t5, test_t6, test_t7,
  };

  for (size_t i = 0; i < sizeof(tests) / sizeof(tests[0]); i++) {
    const bool passed = tests[i]();
    printf("T%u: %s\n", (unsigned)i, passed ? "PASS" : "FAIL");
    if (!passed)
      return 1;
  }

  return 0;
}
