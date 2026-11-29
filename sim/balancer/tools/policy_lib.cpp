/*
 * Biblioteca compartilhada com a política TD3 de um checkpoint.h, compilada contra o FORK do
 * RLtools (o mesmo código do firmware). O evaluate.py a carrega via ctypes.
 *
 * Por que não rltools.load_checkpoint: a interface de inferência do pip 2.2.1
 * (rltools/interface/inference/inference.cpp) chama rlt::evaluate sem Mode<Evaluation>, e a
 * camada td3_sampling então soma ruído N(0, 0,1²) à ação.
 *
 *   g++ -std=c++17 -O3 -shared -fPIC -I rl-tools/include -I out/<run> tools/policy_lib.cpp -o policy.so
 *   (com -DHOST_ARM_OPT -ffast-math: o kernel denso do firmware; com -DPOLICY_W8A32: checkpoint W8A32)
 */

#ifdef HOST_ARM_OPT
#include <rl_tools/operations/arm.h>
#include <rl_tools/nn/layers/dense/operations_arm/opt.h>
#else
#include <rl_tools/operations/cpu.h>
#include <rl_tools/nn/layers/dense/operations_cpu.h>
#endif
#ifdef POLICY_W8A32  /* densa com pesos int8 (QuantizedW8A32); convive com o opt.h pelo overload arm::OPT */
#include <rl_tools/nn/layers/dense/operations_w8a32.h>
#endif
#include <rl_tools/nn/layers/td3_sampling/operations_generic.h>
#include <rl_tools/nn_models/mlp/operations_generic.h>
#include <rl_tools/nn_models/sequential/operations_generic.h>

#ifndef RL_TOOLS_NAMESPACE_WRAPPER
#define RL_TOOLS_NAMESPACE_WRAPPER
#endif

#include "checkpoint.h"

namespace rlt = rl_tools;

#ifdef HOST_ARM_OPT
using DEVICE = rlt::devices::arm::OPT<rlt::devices::DefaultARMSpecification>;
#else
using DEVICE = rlt::devices::DefaultCPU;
#endif
using TI = typename DEVICE::index_t;
using RNG = typename DEVICE::SPEC::RANDOM::ENGINE<>;
using ACTOR = policy::TYPE;
using T = typename ACTOR::SPEC::TYPE_POLICY::DEFAULT;

static DEVICE device;
static RNG rng;
static ACTOR::template Buffer<false> buffer;
static rlt::Tensor<rlt::tensor::Specification<T, TI, ACTOR::INPUT_SHAPE, false>> input;
static rlt::Tensor<rlt::tensor::Specification<T, TI, ACTOR::OUTPUT_SHAPE, false>> output;
static bool ready = false;

extern "C" unsigned policy_input_dim() { return (unsigned)ACTOR::INPUT_SHAPE::LAST; }
extern "C" unsigned policy_output_dim() { return (unsigned)ACTOR::OUTPUT_SHAPE::LAST; }

extern "C" void policy_evaluate(const float *obs, float *action)
{
	if (!ready) {
		rlt::init(device, rng, 0);
		rlt::malloc(device, buffer);
		rlt::malloc(device, input);
		rlt::malloc(device, output);
		ready = true;
	}
	for (TI i = 0; i < ACTOR::INPUT_SHAPE::LAST; i++) {
		rlt::set(device, input, (T)obs[i], 0, 0, i);
	}
	rlt::Mode<rlt::mode::Evaluation<>> mode;
	rlt::evaluate(device, policy::module, input, output, buffer, rng, mode);
	for (TI j = 0; j < ACTOR::OUTPUT_SHAPE::LAST; j++) {
		action[j] = (float)rlt::get(device, output, 0, 0, j);
	}
}
