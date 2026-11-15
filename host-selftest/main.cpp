/*
 * Verificador de host da MESMA política que está gravada na MiniSTM32H743.
 *
 * Inclui app/src/checkpoint.h e reference.h diretamente -- não uma
 * cópia, não outro run. É isso que torna a comparação host<->alvo válida:
 * qualquer troca de política no firmware muda este teste junto.
 *
 * Política: ator TD3 do robô balancer (sim/balancer, namespace `policy`,
 * sequential(mlp, td3_sampling)). O par de referência são N observações reais
 * de um episódio do BalancerEnv e as ações que a política deu no treino.
 * Mesmos includes de app/src/policy.cpp, trocando o device ARM
 * pelo de CPU.
 *
 *   g++ -std=c++17 -O3 -I rl-tools/include host-selftest/main.cpp -o hs
 *   g++ -std=c++17 -O3 -ffast-math -I rl-tools/include ... -o hs_fastmath
 *   g++ -std=c++17 -O3 -ffast-math -DHOST_ARM_OPT -I rl-tools/include ... -o hs_armopt
 *
 * -DHOST_ARM_OPT troca a camada densa pela mesma que o firmware usa
 * (devices::arm::OPT + operations_arm/opt.h). Esse kernel é aritmética de
 * ponteiro portável, então compila em x86-64: rodando as duas variantes com as
 * mesmas flags, a única diferença que sobra em relação ao alvo é a ISA.
 *
 * Além da média e do máximo que o firmware imprime, este binário reporta o
 * erro relativo em ULP de float32 e o par em que o máximo ocorre.
 */

#ifdef HOST_ARM_OPT
#include <rl_tools/operations/arm.h>
#include <rl_tools/nn/layers/dense/operations_arm/opt.h>
#else
#include <rl_tools/operations/cpu.h>
#include <rl_tools/nn/layers/dense/operations_cpu.h>
#endif
#include <rl_tools/nn/layers/td3_sampling/operations_generic.h>
#include <rl_tools/nn_models/mlp/operations_generic.h>
#include <rl_tools/nn_models/sequential/operations_generic.h>

#ifndef RL_TOOLS_NAMESPACE_WRAPPER
#define RL_TOOLS_NAMESPACE_WRAPPER
#endif

#include "../app/src/checkpoint.h"
#include "../app/src/reference.h"

#include <cmath>
#include <cstdio>
#include <limits>

namespace rlt = rl_tools;
namespace ref = balancer_reference;

#ifdef HOST_ARM_OPT
using DEVICE = rlt::devices::arm::OPT<rlt::devices::DefaultARMSpecification>;
#define DEVICE_LABEL "arm::OPT (kernel do firmware, rodando em x86-64)"
#else
using DEVICE = rlt::devices::DefaultCPU;
#define DEVICE_LABEL "DefaultCPU"
#endif
using TI     = typename DEVICE::index_t;
using RNG    = typename DEVICE::SPEC::RANDOM::ENGINE<>;

using ACTOR = policy::TYPE;
using T     = typename ACTOR::SPEC::TYPE_POLICY::DEFAULT;

static_assert(ACTOR::INPUT_SHAPE::LAST == ref::OBS_DIM, "dimensão da observação");
static_assert(ACTOR::OUTPUT_SHAPE::LAST == ref::ACTION_DIM, "dimensão da ação");

int main()
{
	DEVICE device;
	RNG rng;
	ACTOR::template Buffer<false> buffer;
	rlt::Tensor<rlt::tensor::Specification<T, TI, ACTOR::INPUT_SHAPE, false>>  input;
	rlt::Tensor<rlt::tensor::Specification<T, TI, ACTOR::OUTPUT_SHAPE, false>> output;

	rlt::init(device, rng, /*seed=*/0);
	rlt::malloc(device, buffer);
	rlt::malloc(device, input);
	rlt::malloc(device, output);

	rlt::Mode<rlt::mode::Evaluation<>> mode;

	constexpr TI SIZE = ref::N * ref::ACTION_DIM;
	T sum = 0, max_abs_diff = 0, sum_abs_y = 0;
	TI max_at = 0;
	T max_expected = 0, max_actual = 0;
	for (TI n = 0; n < ref::N; n++) {
		for (TI i = 0; i < ref::OBS_DIM; i++) {
			rlt::set(device, input, ref::input[n * ref::OBS_DIM + i], 0, 0, i);
		}
		rlt::evaluate(device, policy::module, input, output, buffer, rng, mode);
		for (TI j = 0; j < ref::ACTION_DIM; j++) {
			const T expected = ref::output[n * ref::ACTION_DIM + j];
			const T actual = rlt::get(device, output, 0, 0, j);
			/* Mesma métrica do firmware: soma dos |diff| dividida pelo número de valores. */
			const T d = std::fabs(expected - actual);
			sum += d;
			sum_abs_y += std::fabs(expected);
			if (d > max_abs_diff) {
				max_abs_diff = d;
				max_at = n;
				max_expected = expected;
				max_actual = actual;
			}
		}
	}
	const T mean_abs_diff = sum / (T)SIZE;
	const T mean_abs_y = sum_abs_y / (T)SIZE;
	const T eps = std::numeric_limits<T>::epsilon();

	std::printf("=== RLtools policy self-test (host) ==================\n");
	std::printf("checkpoint     : %s\n", ref::run);
	std::printf("exportado por  : rltools pip %s\n", ref::rltools_version);
	std::printf("device         : %s\n", DEVICE_LABEL);
	std::printf("policy         : %u -> %u\n",
		    (unsigned)ACTOR::INPUT_SHAPE::LAST, (unsigned)ACTOR::OUTPUT_SHAPE::LAST);
	std::printf("reference      : %u pares, %u valores,  |y| medio = %.6f\n",
		    (unsigned)ref::N, (unsigned)SIZE, (double)mean_abs_y);
	std::printf("abs_diff       : %e  (limiar %e)\n", (double)mean_abs_diff, 1e-5);
	std::printf("  relativo     : %e  = %.2f ULP de float32\n",
		    (double)(mean_abs_diff / mean_abs_y),
		    (double)(mean_abs_diff / (mean_abs_y * eps)));
	std::printf("max |diff|     : %e  no par %u  (esperado %.7f, obtido %.7f)\n",
		    (double)max_abs_diff, (unsigned)max_at,
		    (double)max_expected, (double)max_actual);
	std::printf("result         : %s\n", mean_abs_diff < 1e-5 ? "PASS" : "FAIL");
	std::printf("======================================================\n");

	rlt::free(device, buffer);
	rlt::free(device, input);
	rlt::free(device, output);
	return mean_abs_diff < 1e-5 ? 0 : 1;
}
