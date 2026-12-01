/*
 * Self-test da política RLtools na WeAct MiniSTM32H743.
 *
 * Prova que o checkpoint.h do ator TD3 do balancer, exportado no treino (host
 * x86-64), reproduz no Cortex-M7 as ações que produziu no treino, sobre
 * observações reais de um episódio do BalancerEnv (reference.h).
 *
 * Console: USB CDC ACM. O board.dts já inclui
 * boards/common/usb/cdc_acm_serial.dtsi e o Kconfig.defconfig do board liga
 * USB_DEVICE_STACK_NEXT + CDC_ACM_SERIAL_INITIALIZE_AT_BOOT -- não é preciso
 * chamar usb_enable() aqui. Em compensação, a enumeração leva ~2 s: o que for
 * impresso antes disso se perde, daí a espera e a repetição do relatório.
 */

#include <zephyr/kernel.h>
#include <zephyr/sys/printk.h>

#include "bench.h"
#include "policy.h"

/* Mesmo critério de src/rl/zoo/load_checkpoint_code.cpp no RLtools. */
#define SELFTEST_THRESHOLD 1e-5f

#define USB_ENUMERATION_GRACE K_SECONDS(3)
#define REPORT_REPEATS        3

static void report(float abs_diff, float max_abs_diff, bool pass)
{
	printk("\n");
	printk("=== RLtools policy self-test =========================\n");
	printk("board          : %s\n", CONFIG_BOARD_TARGET);
	printk("checkpoint     : %s\n", policy_checkpoint_name());
	printk("artifact       : %s\n", policy_artifact_name());
	printk("exportado por  : rltools pip %s\n", policy_rltools_version());
	printk("policy         : %u -> %u\n", policy_input_dim(), policy_output_dim());
	printk("reference      : %u pares, %u valores\n", policy_selftest_num_pairs(),
	       policy_selftest_num_values());
	printk("abs_diff       : %e  (limiar %e)\n", (double)abs_diff,
	       (double)SELFTEST_THRESHOLD);
	printk("max |diff|     : %e\n", (double)max_abs_diff);
	printk("result         : %s\n", pass ? "PASS" : "FAIL");
	printk("======================================================\n");
}

#ifdef CONFIG_TIMING_FUNCTIONS
static void report_bench(const bench_result_t *result)
{
	printk("=== Ciclos por inferência ============================\n");
	printk("clock_hz       : %u\n", result->clock_hz);
	printk("sys_clock      : %u\n", sys_clock_hw_cycles_per_sec());
	printk("n / descartadas: %u / %u\n", BENCH_SAMPLES, BENCH_DISCARD);
	printk("mediana        : %u\n", result->median);
	printk("min            : %u\n", result->min);
	printk("max            : %u\n", result->max);
	printk("p99            : %u\n", result->p99);
	printk("desvio         : %f\n", (double)result->deviation);
	printk("jitter         : %u\n", result->max - result->min);
	printk("======================================================\n");
}
#endif

int main(void)
{
	float max_abs_diff = 0.0f;
	float abs_diff = policy_selftest(&max_abs_diff);
	bool pass = (abs_diff < SELFTEST_THRESHOLD);

#ifdef CONFIG_TIMING_FUNCTIONS
	bench_result_t bench;

	bench_run(&bench);
#endif

	k_sleep(USB_ENUMERATION_GRACE);

	for (int i = 0; i < REPORT_REPEATS; i++) {
		report(abs_diff, max_abs_diff, pass);
#ifdef CONFIG_TIMING_FUNCTIONS
		report_bench(&bench);
#endif
		k_sleep(K_SECONDS(2));
	}

	return pass ? 0 : 1;
}
