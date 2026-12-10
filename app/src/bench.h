/**
 * @file bench.h
 * @author Renilson Almeida
 * @brief Header of the cycle measurement of the policy (#10).
 * @version 1.0
 * @date 29/11/2026
 *
 */

#ifndef BENCH_H_
#define BENCH_H_

#include <stdint.h>

/**
 * @brief Quantity of measured executions. Multiple of the 32 observations of reference.h,
 * so all of them have the same weight.
 *
 */
#define BENCH_SAMPLES 1024

/**
 * @brief Quantity of warm-up executions, not measured.
 *
 */
#define BENCH_DISCARD 100

/**
 * @brief Result of the measurement, in cycles.
 *
 */
typedef struct bench_result {
    uint32_t median;
    uint32_t min;
    uint32_t max;
    uint32_t p99;
    float deviation;
    uint32_t clock_hz;
} bench_result_t;

/**
 * @brief Measures the policy.
 *
 * @param result[out] Result of the measurement.
 */
void bench_run(bench_result_t *result);

#endif /* BENCH_H_ */
