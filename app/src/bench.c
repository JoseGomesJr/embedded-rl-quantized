/**
 * @file bench.c
 * @author Renilson Almeida
 * @brief Cycle measurement of the policy (#10).
 * @version 1.0
 * @date 29/11/2026
 *
 */

#include "bench.h"

#include <math.h>
#include <stdlib.h>
#include <zephyr/kernel.h>
#include <zephyr/timing/timing.h>

#include "policy.h"

static struct {
    uint32_t cycles[BENCH_SAMPLES];
} self;

static int bench_compare(const void *a, const void *b)
{
    uint32_t first  = *(const uint32_t *) a;
    uint32_t second = *(const uint32_t *) b;

    if (first < second) {
        return -1;
    }
    if (first > second) {
        return 1;
    }
    return 0;
}

static uint32_t bench_measure(void)
{
    unsigned int key = irq_lock();
    timing_t start   = timing_counter_get();
    policy_evaluate();
    timing_t end = timing_counter_get();
    irq_unlock(key);

    return (uint32_t) timing_cycles_get(&start, &end);
}

static float bench_deviation(void)
{
    double mean = 0;
    double sum  = 0;

    for (int i = 0; i < BENCH_SAMPLES; i++) {
        mean += (double) self.cycles[i] / BENCH_SAMPLES;
    }

    for (int i = 0; i < BENCH_SAMPLES; i++) {
        double diff = self.cycles[i] - mean;
        sum += diff * diff;
    }

    return (float) sqrt(sum / BENCH_SAMPLES);
}

void bench_run(bench_result_t *result)
{
    if (result == NULL) {
        return;
    }

    timing_init();
    timing_start();

    for (int i = 0; i < BENCH_DISCARD; i++) {
        policy_set_pair(i % policy_selftest_num_pairs());
        bench_measure();
    }

    for (int i = 0; i < BENCH_SAMPLES; i++) {
        policy_set_pair(i % policy_selftest_num_pairs());
        self.cycles[i] = bench_measure();
    }

    result->clock_hz = (uint32_t) timing_freq_get();
    timing_stop();

    qsort(self.cycles, BENCH_SAMPLES, sizeof(self.cycles[0]), bench_compare);
    result->min = self.cycles[0];
    result->median =
        (self.cycles[BENCH_SAMPLES / 2 - 1] + self.cycles[BENCH_SAMPLES / 2]) / 2;
    result->p99       = self.cycles[(BENCH_SAMPLES * 99) / 100 - 1];
    result->max       = self.cycles[BENCH_SAMPLES - 1];
    result->deviation = bench_deviation();
}
