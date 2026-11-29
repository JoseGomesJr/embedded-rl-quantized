/*
 * Confere se o checkpoint.h exportado pelo rltools (pip) compila contra o FORK do RLtools
 * usado no firmware e reproduz as ações gravadas no reference.h.
 *
 * Do topdir do workspace (~/mestrado):
 *   RUN=sim/balancer_s2/out/<run>
 *   g++ -std=c++17 -O3 -I rl-tools/include -I $RUN sim/balancer_s2/tools/check_checkpoint.cpp -o build/cc && build/cc
 *   g++ -std=c++17 -O3 -ffast-math -DHOST_ARM_OPT -I rl-tools/include -I $RUN ... -o build/cc_arm && build/cc_arm
 *
 * -DHOST_ARM_OPT usa o mesmo kernel denso do firmware (devices::arm::OPT + operations_arm/opt.h).
 *
 * Diferenças em relação ao ator PPO que o app/ embarca hoje:
 *   - namespace `policy` (save_code(..., "policy")) em vez de rl_tools::checkpoint::actor
 *   - modelo sequential(mlp, td3_sampling); sem camada standardize (a escala da observação é
 *     fixa, em sim/balancer_s2/balancer/interface.py)
 *   - não há rl_tools::checkpoint::example nem meta: o par de referência vem do reference.h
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

#include "checkpoint.h"
#include "reference.h"

#include <cmath>
#include <cstdio>

namespace rlt = rl_tools;

#ifdef HOST_ARM_OPT
using DEVICE = rlt::devices::arm::OPT<rlt::devices::DefaultARMSpecification>;
#define DEVICE_LABEL "arm::OPT (kernel do firmware, em x86-64)"
#else
using DEVICE = rlt::devices::DefaultCPU;
#define DEVICE_LABEL "DefaultCPU"
#endif
using TI = typename DEVICE::index_t;
using RNG = typename DEVICE::SPEC::RANDOM::ENGINE<>;

using ACTOR = policy::TYPE;
using T = typename ACTOR::SPEC::TYPE_POLICY::DEFAULT;

static_assert(ACTOR::INPUT_SHAPE::LAST == balancer_reference::OBS_DIM, "dimensão da observação");
static_assert(ACTOR::OUTPUT_SHAPE::LAST == balancer_reference::ACTION_DIM, "dimensão da ação");

int main()
{
	DEVICE device;
	RNG rng;
	ACTOR::template Buffer<false> buffer;
	rlt::Tensor<rlt::tensor::Specification<T, TI, ACTOR::INPUT_SHAPE, false>> input;
	rlt::Tensor<rlt::tensor::Specification<T, TI, ACTOR::OUTPUT_SHAPE, false>> output;

	rlt::init(device, rng, 0);
	rlt::malloc(device, buffer);
	rlt::malloc(device, input);
	rlt::malloc(device, output);
	rlt::Mode<rlt::mode::Evaluation<>> mode;

	constexpr TI N = balancer_reference::N;
	constexpr TI OD = balancer_reference::OBS_DIM;
	constexpr TI AD = balancer_reference::ACTION_DIM;
	double sum = 0, max_d = 0;
	TI max_at = 0;
	for (TI n = 0; n < N; n++) {
		for (TI i = 0; i < OD; i++) {
			rlt::set(device, input, balancer_reference::input[n * OD + i], 0, 0, i);
		}
		rlt::evaluate(device, policy::module, input, output, buffer, rng, mode);
		for (TI j = 0; j < AD; j++) {
			double d = std::fabs((double)rlt::get(device, output, 0, 0, j) -
					     (double)balancer_reference::output[n * AD + j]);
			sum += d;
			if (d > max_d) {
				max_d = d;
				max_at = n;
			}
		}
	}
	const double mean = sum / (N * AD);
	const bool pass = mean < 1e-5;
	std::printf("=== checkpoint TD3 do balancer x fork do RLtools ===\n");
	std::printf("device     : %s\n", DEVICE_LABEL);
	std::printf("policy     : %u -> %u\n", (unsigned)ACTOR::INPUT_SHAPE::LAST,
		    (unsigned)ACTOR::OUTPUT_SHAPE::LAST);
	std::printf("pares      : %u\n", (unsigned)N);
	std::printf("abs_diff   : %e  (limiar 1e-5)\n", mean);
	std::printf("max |diff| : %e  no par %u\n", max_d, (unsigned)max_at);
	std::printf("result     : %s\n", pass ? "PASS" : "FAIL");
	return pass ? 0 : 1;
}
