/*
 * Ponte entre o RLtools (C++17, header-only) e a aplicação Zephyr.
 *
 * Este é o único arquivo do projeto que inclui o RLtools. Ele expõe a ABI C
 * declarada em policy.h.
 *
 * Política: ator TD3 do robô balancer (sim/balancer, run td3_s1_40k), modelo
 * sequential(mlp 8 -> 32 -> 32 -> 1, td3_sampling). Não há camada standardize:
 * a escala da observação é fixa e fica a cargo de quem monta a observação
 * (sim/balancer/balancer/interface.py).
 *
 * Ordem dos includes: operations/arm.h primeiro (traz os grupos 1-3: math,
 * logging, random, containers para o device ARM), depois as camadas, depois o
 * checkpoint gerado no treino.
 */

#include <rl_tools/operations/arm.h>

/*
 * Caminho rápido da camada densa em ARM (implementação "optimized" do paper:
 * laço desenrolado à mão, sem CMSIS-DSP).
 *
 * Ela se especializa em devices::arm::OPT e recebe Matrix, não Tensor. O
 * evaluate do nn_models::sequential passa Tensor, mas
 * nn/layers/dense/operations_generic.h converte com matrix_view() e chama a
 * sobrecarga de Matrix -- que é justamente esta. Ou seja: incluir opt.h
 * realmente troca a implementação usada.
 */
#ifdef POLICY_W8A32
#include <rl_tools/nn/layers/dense/operations_w8a32.h>
#else
#include <rl_tools/nn/layers/dense/operations_arm/opt.h>
#endif

/* Demais camadas do ator TD3. */
#include <rl_tools/nn/layers/td3_sampling/operations_generic.h>
#include <rl_tools/nn_models/mlp/operations_generic.h>
#include <rl_tools/nn_models/sequential/operations_generic.h>

/* O checkpoint exportado pelo pip rltools usa este wrapper; fora dele, é vazio. */
#ifndef RL_TOOLS_NAMESPACE_WRAPPER
#define RL_TOOLS_NAMESPACE_WRAPPER
#endif

/* Política treinada: tipos e pesos como constexpr (vai para .rodata/Flash). */
#include <checkpoint.h>
/* Pares observação -> ação de referência, da mesma run. */
#include <reference.h>

#include "policy.h"

namespace rlt = rl_tools;
namespace ref = balancer_reference;

/*
 * arm::OPT é o device recomendado para Cortex-M: não exige CMSIS-DSP, ao
 * contrário de arm::DSP. (arm::Generic é o laço portável, mais lento.)
 */
using DEVICE = rlt::devices::arm::OPT<rlt::devices::DefaultARMSpecification>;
using TI     = typename DEVICE::index_t;
using RNG    = typename DEVICE::SPEC::RANDOM::ENGINE<>;

using ACTOR = policy::TYPE;
using T     = typename ACTOR::SPEC::TYPE_POLICY::DEFAULT;

static_assert(ACTOR::INPUT_SHAPE::LAST == ref::OBS_DIM, "dimensão da observação");
static_assert(ACTOR::OUTPUT_SHAPE::LAST == ref::ACTION_DIM, "dimensão da ação");

/*
 * Tudo estático de escopo de arquivo: nada em heap, nada na pilha da thread.
 * Buffer<false> = alocação estática (o array vive dentro do próprio objeto).
 */
static DEVICE device;
static RNG    rng;
static ACTOR::template Buffer<false> buffer;
static rlt::Tensor<rlt::tensor::Specification<T, TI, ACTOR::INPUT_SHAPE, false>>  input;
static rlt::Tensor<rlt::tensor::Specification<T, TI, ACTOR::OUTPUT_SHAPE, false>> output;

extern "C" unsigned int policy_input_dim(void)
{
	return (unsigned int)ACTOR::INPUT_SHAPE::LAST;
}

extern "C" unsigned int policy_output_dim(void)
{
	return (unsigned int)ACTOR::OUTPUT_SHAPE::LAST;
}

extern "C" const char *policy_checkpoint_name(void)
{
	return ref::run;
}

extern "C" const char *policy_artifact_name(void)
{
	return ref::artifact;
}

extern "C" const char *policy_rltools_version(void)
{
	return ref::rltools_version;
}

extern "C" unsigned int policy_selftest_num_pairs(void)
{
	return ref::N;
}

extern "C" unsigned int policy_selftest_num_values(void)
{
	return ref::N * ref::ACTION_DIM;
}

extern "C" void policy_set_pair(unsigned int n)
{
	for (TI i = 0; i < ref::OBS_DIM; i++) {
		rlt::set(device, input, (T)ref::input[n * ref::OBS_DIM + i], 0, 0, i);
	}
}

extern "C" __attribute__((noinline)) void policy_evaluate(void)
{
	rlt::Mode<rlt::mode::Evaluation<>> mode;

	rlt::evaluate(device, policy::module, input, output, buffer, rng, mode);
}

extern "C" float policy_selftest(float *max_abs_diff)
{
	rlt::init(device, rng, /*seed=*/0);
	/* No-ops com alocação estática, mas mantidos pela simetria da API. */
	rlt::malloc(device, buffer);
	rlt::malloc(device, input);
	rlt::malloc(device, output);

	T sum = 0;
	T max_d = 0;
	for (TI n = 0; n < ref::N; n++) {
		policy_set_pair(n);
		policy_evaluate();
		for (TI j = 0; j < ref::ACTION_DIM; j++) {
			T d = rlt::get(device, output, 0, 0, j) - (T)ref::output[n * ref::ACTION_DIM + j];
			d = d < 0 ? -d : d;
			sum += d;
			if (d > max_d) {
				max_d = d;
			}
		}
	}

	if (max_abs_diff != nullptr) {
		*max_abs_diff = (float)max_d;
	}
	return (float)(sum / (T)(ref::N * ref::ACTION_DIM));
}
