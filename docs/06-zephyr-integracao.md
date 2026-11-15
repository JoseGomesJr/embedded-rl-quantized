# 6. Integração com Zephyr (STM32 Cortex-M)

> **Nota (embedded-rl-quantized):** documento herdado do repo [embedded-rl](https://github.com/JoseGomesJr/embedded-rl). Neste repo o RLtools é submódulo em `rl-tools/` e o setup é o do [README](../README.md); os passos de `git clone`/`west init` abaixo são do repo original.

Este é o documento central. Ele descreve o caminho completo do `checkpoint.h` até uma
política rodando numa thread de controle em Zephyr.

> **Não existe integração oficial RLtools ↔ Zephyr.** O README do RLtools aponta para um
> repositório irmão `rl-tools/embedded_platforms` (Teensy, ESP32, Crazyflie, PX4, iOS)
> que hoje retorna 404 e não está vendorizado neste workspace. O caminho abaixo foi
> derivado do código da biblioteca e do exemplo canônico
> `rl-tools/tests/src/inference/executor/l2f_c_interface.cpp`, que é o molde real de
> uso embarcado.

> ## ✅ Implementação de referência neste workspace
>
> Os passos 2, 3, 6, 7, 9 e 10 deste documento estão **implementados, compilando e
> validados no alvo** para a WeAct MiniSTM32H743:
>
> - `rltools-module/` — o módulo Zephyr (passo 2, opção A)
> - `app/` — aplicação de self-test numérico, com
>   [README próprio](../app/README.md)
> - `boards/weact/mini_stm32h743/` — board extension que acrescenta o runner
>   openocd (ST-Link), já que a placa upstream só tem `dfu-util` e `jlink`
>
> `west build -b mini_stm32h743 app` → **FLASH 71040 B (3,39%), RAM 27556 B (5,26%)**.
> Gravado por ST-Link em 2026-09-05: self-test **`PASS`, `abs_diff = 3,496042e-07`** no
> Cortex-M7 (limiar `1e-5`). Use-os como ponto de partida em vez de recomeçar do zero. A
> seção [6.11](#611-particularidades-da-ministm32h743) traz o que é específico dessa
> placa, incluindo a gravação por ST-Link.

## Visão geral em 10 passos

```
 1. preparar o workspace west          6. escrever o arquivo de ponte (.cpp)
 2. expor o rl-tools como módulo       7. eliminar o heap
 3. configurar o prj.conf              8. montar a thread de controle
 4. escolher o device (arm::OPT)       9. validar numericamente no alvo
 5. entender a camada inference/      10. ajustar flags de compilação
```

---

## Passo 1 — Preparar o workspace west

Neste workspace isso **já está feito**: `west update` rodou (`zephyr/`,
`modules/hal/`, `rl-tools/` presentes) e as dependências Python de build foram instaladas na
venv. Para reproduzir do zero, ou em outra máquina:

```bash
cd ~/mestrado
python3 -m venv .venv
.venv/bin/pip install west

git clone git@github.com:JoseGomesJr/embedded-rl.git embedded-rl/embedded-rl
cd embedded-rl
../.venv/bin/west init -l embedded-rl
../.venv/bin/west update        # baixa zephyr, hal_stm32, cmsis e rl-tools (demorado na 1ª vez)
../.venv/bin/pip install -r zephyr/scripts/requirements-base.txt
../.venv/bin/west zephyr-export

export ZEPHYR_SDK_INSTALL_DIR=~/zephyr-sdk-1.0.1
export ZEPHYR_TOOLCHAIN_VARIANT=zephyr
```

> **`pip install west` sozinho não basta.** O build do Zephyr precisa de `pyelftools`,
> `anytree`, `intelhex`, `jsonschema`, `ply` e `pyserial` — daí o
> `requirements-base.txt`. Sem eles o `west build` falha na geração do devicetree ou das
> tabelas de ISR.

O SDK precisa casar com `zephyr/SDK_VERSION` (aqui: `1.0.1`, gcc 14.3.0). Havendo mais de
um SDK registrado em `~/.cmake/packages/Zephyr-sdk/`, o Zephyr escolhe pelo `SDK_VERSION`
— fixe com `ZEPHYR_SDK_INSTALL_DIR` se quiser garantir.

`west update` com o `zephyr/west.yml` de upstream baixa *todos* os 82 módulos. Se quiser
enxugar, adote o padrão de `~/zephyr-template/west.yml`: um manifesto próprio com
`import: name-allowlist:` listando só o necessário (`cmsis`, `cmsis_6`, `hal_stm32`,
`hal_st`) — e opcionalmente `cmsis-dsp`, se você for usar `arm::DSP` (passo 4).
**`picolibc` não precisa entrar na lista**: ele vem do Zephyr SDK
(`lib/libc/Kconfig`: *"otherwise picolibc is expected to be provided by the toolchain"*).

### Layout do repositório

`~/zephyr-template/` já é o layout T3 (*workspace application*) que recomendamos aqui:
o repositório da aplicação é ele próprio um módulo Zephyr (`zephyr/module.yml` na raiz),
com `app/`, `drivers/`, `lib/`, `boards/`, `dts/`. Estrutura alvo:

```
embedded-rl/
├── .west/config
├── zephyr/                     # o Zephyr (gerenciado pelo west)
├── modules/
│   └── rltools/                # módulo wrapper — passo 2
│       ├── zephyr/module.yml
│       ├── CMakeLists.txt
│       └── Kconfig
└── app/
    ├── CMakeLists.txt
    ├── prj.conf
    └── src/
        ├── main.c              # aplicação (C puro, se preferir)
        ├── policy.cpp          # arquivo de ponte — passo 6
        ├── policy.h            # ABI C — passo 6
        └── checkpoint.h        # copiado do treino — doc 05
```

---

## Passo 2 — Expor o RLtools como módulo Zephyr

O RLtools é header-only: o módulo só precisa acrescentar `rl-tools/include` ao caminho
de include. Duas opções.

### (A) Módulo wrapper — recomendado

`modules/rltools/zephyr/module.yml`:

```yaml
name: rltools
build:
  cmake: .
  kconfig: Kconfig
```

(Formato documentado em `zephyr/doc/develop/modules.rst`, seção
*"Module yaml file description"*. Ambos os campos têm default — `cmake: zephyr` e
`kconfig: zephyr/Kconfig` — então declará-los explicitamente é o que permite pôr os
arquivos na raiz do módulo.)

`modules/rltools/Kconfig`:

```
config RLTOOLS
	bool "RLtools deep RL inference library"
	depends on CPP
	select REQUIRES_FULL_LIBCPP
	help
	  Header-only C++17 library. Adds rl-tools/include to the include path.
```

`modules/rltools/CMakeLists.txt`:

```cmake
if(CONFIG_RLTOOLS)
  set(RLTOOLS_DIR "${CMAKE_CURRENT_LIST_DIR}/../../../rl-tools" CACHE PATH "raiz do rl-tools")
  zephyr_include_directories(${RLTOOLS_DIR}/include)
endif()
```

Esse é o mesmo padrão de `~/zephyr-template/lib/example_lib/CMakeLists.txt`
(`zephyr_library()` + `zephyr_include_directories(include)`), que você já usa.

Registre o módulo no `CMakeLists.txt` da própria aplicação, **antes** do
`find_package(Zephyr)` — é o que a implementação de referência faz, e dispensa variável
de ambiente e edição do `west.yml`:

```cmake
list(APPEND ZEPHYR_EXTRA_MODULES ${CMAKE_CURRENT_LIST_DIR}/../rltools-module)
find_package(Zephyr REQUIRED HINTS $ENV{ZEPHYR_BASE})
```

Alternativas: `west build ... -- -DZEPHYR_EXTRA_MODULES=<caminho>` (ad hoc), ou declarar
o módulo como `project` no seu próprio `west.yml`.

> Prefira **fora** de `modules/`: aquele diretório é gerenciado pelo west a
> partir do manifesto. Na implementação de referência o módulo mora em
> `rltools-module/`.

O nome `rltools` no `module.yml` faz o build system definir
`ZEPHYR_RLTOOLS_MODULE_DIR` (maiúsculas, não-alfanuméricos viram `_`), útil se você
precisar referenciar o módulo de outro CMakeLists.

### (B) Atalho, para provar o conceito

No `app/CMakeLists.txt`:

```cmake
target_include_directories(app PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../../rl-tools/include)
```

Funciona, compila, e serve para o primeiro `west build`. Não escala para múltiplas
aplicações nem para Kconfig — migre para (A) assim que funcionar.

> **Nunca** faça `add_subdirectory(rl-tools)` nem use o alvo `RLtools::RLtools`.
> O `CMakeLists.txt` de topo do RLtools chama `find_package(HDF5/ZLIB/BLAS)`,
> `FetchContent` e aplica `-march=native` — tudo incompatível com cross-compilação.
> Do RLtools, no firmware, **só o diretório `include/` é usado.**

---

## Passo 3 — `prj.conf`

```ini
# --- C++ ---
CONFIG_CPP=y
CONFIG_STD_CPP17=y             # RLtools exige C++17; o default do Zephyr é STD_CPP11
CONFIG_REQUIRES_FULL_LIBCPP=y  # precisa de <cmath> (ver nota abaixo)
CONFIG_CPP_EXCEPTIONS=n
CONFIG_CPP_RTTI=n

# --- libc ---
CONFIG_PICOLIBC=y              # ou CONFIG_NEWLIB_LIBC=y

# --- FPU (essencial em F4/H7) ---
CONFIG_FPU=y
CONFIG_FPU_SHARING=y           # se mais de uma thread usar ponto flutuante

# --- otimização ---
CONFIG_SPEED_OPTIMIZATIONS=y   # -O2/-Ofast em vez do -Os padrão

# --- pilha ---
CONFIG_MAIN_STACK_SIZE=8192
```

### Por que `REQUIRES_FULL_LIBCPP`

`rl-tools/include/rl_tools/math/operations_arm.h` inclui `<cmath>` e chama
`std::sqrt/tanh/exp/sin/cos/acos`. A implementação C++ default do Zephyr é
`MINIMAL_LIBCPP` (`zephyr/lib/cpp/Kconfig`), que **não tem STL nem `<cmath>`**.
A cadeia necessária é:

```
CONFIG_REQUIRES_FULL_LIBCPP=y
  └─ select REQUIRES_FULL_LIBC
  └─ escolhe LIBCPP_IMPLEMENTATION = GLIBCXX_LIBCPP
       └─ depends on NEWLIB_LIBC || PICOLIBC   ← por isso o CONFIG_PICOLIBC=y
```

Sem isso o build falha em `fatal error: cmath: No such file or directory`.

Referências de sample no próprio Zephyr: `samples/cpp/hello_world/prj.conf`
(`CONFIG_CPP=y` + `CONFIG_REQUIRES_FULL_LIBCPP=y`) e `samples/cpp/cpp_synchronization/`.

### Exceções e RTTI

O RLtools não lança exceções no caminho de inferência (o `try/catch` está apenas no
código de checkpoint, que é de host). Deixe `CONFIG_CPP_EXCEPTIONS=n` e
`CONFIG_CPP_RTTI=n` — economiza dezenas de KB de Flash e evita dependências de
`__cxa_*`.

---

## Passo 4 — Escolher o device

`rl-tools/include/rl_tools/devices/arm.h` define:

| Tipo | Implementação da camada densa | Dependência |
|---|---|---|
| `devices::arm::Generic<SPEC>` | `operations_generic.h` (laço simples) | nenhuma |
| `devices::arm::OPT<SPEC>` | `operations_arm/opt.h` — desenrolado à mão, ponteiro cru | **nenhuma** |
| `devices::arm::DSP<SPEC>` | `operations_arm/dsp.h` | CMSIS-DSP (`arm_math.h`) |

E o atalho `devices::DefaultARM = arm::OPT<DefaultARMSpecification>`, onde
`DefaultARMSpecification = arm::Specification<math::ARM, random::ARM, logging::ARM>`.

**Use `arm::OPT`.** É o "optimized implementation" medido no paper (293 µs vs 743 µs no
STM32F405; 53 µs vs 133 µs no STM32H743) e não exige adicionar `cmsis-dsp` ao manifesto.
`arm::DSP` fica como caminho alternativo se você já tiver CMSIS-DSP no projeto.

```cpp
using DEVICE = rlt::devices::arm::OPT<rlt::devices::DefaultARMSpecification>;
using TI     = typename DEVICE::index_t;          // size_t
using RNG    = typename DEVICE::SPEC::RANDOM::ENGINE<>;
```

O RNG do ARM é um LCG de um `size_t` — barato, e usado só porque a assinatura de
`evaluate`/`control` exige um; em `Mode<mode::Evaluation<>>` a política é determinística.

---

## Passo 5 — Entender a camada `inference/`

`rl-tools/include/rl_tools/inference/` é a camada de deploy: **sem gradiente, sem
otimizador, sem replay buffer, sem simulação de ambiente**. Duas responsabilidades.

### (a) Forward pass

Sobre um `nn_models::sequential` já treinado.

### (b) Escalonamento temporal — `Executor`

O problema real: o sensor entrega observações a 500 Hz, mas a política foi treinada a
100 Hz. Rodar uma GRU a 500 Hz a coloca fora da distribuição de treino. O
`inference::Executor<SPEC>` (`inference/executor/executor.h`) resolve:

- acumula/media observações entre passos nativos (ótimo sob ruído aditivo gaussiano);
- avança o estado recorrente **só** na frequência nativa (`CONTROL_INTERVAL_NATIVE_NS`);
- pode emitir ações intermediárias na frequência rápida (`CONTROL_INTERVAL_INTERMEDIATE_NS`);
- mede jitter e viés de temporização e reporta no `Status`.

API (`inference/executor/operations_generic.h`):

```cpp
template <typename DEVICE, typename SPEC> void malloc(DEVICE&, inference::Executor<SPEC>&);
template <typename DEVICE, typename SPEC> void free  (DEVICE&, inference::Executor<SPEC>&);

template <typename DEVICE, typename SPEC, typename POLICY, typename RNG>
void reset(DEVICE&, inference::Executor<SPEC>&, POLICY&, RNG&);

template <typename DEVICE, typename SPEC, typename POLICY, typename OBS_SPEC, typename ACTION_SPEC, typename RNG>
inference::executor::Status<SPEC>
control(DEVICE&, inference::Executor<SPEC>&, typename SPEC::TIMESTAMP nanoseconds,
        POLICY&, Tensor<OBS_SPEC>& observation, Tensor<ACTION_SPEC>& action, RNG&);
```

`Status<SPEC>` traz `OK`, `TIMESTAMP_INVALID`, `source` (`OBSERVATION`|`CONTROL`),
`step_type` (`INTERMEDIATE`|`NATIVE`), `control_reasons_*` e
`timing_jitter`/`timing_bias` (cada um com `OK` e `MAGNITUDE`). A ação já sai
saturada em `[-1, 1]`.

### (c) ABI C

`inference/executor/c_interface.h` + `c_backend.h` expõem espelhos `extern "C"` dos
structs (sem templates) e `rl_tools_inference_executor_status_message(status, buf, n)`,
que formata o status **sem `printf`** (usa helpers próprios em `executor/helper.h`).
Isso permite que o resto da aplicação Zephyr seja C puro.

### (d) `applications/l2f/` — o molde

`inference/applications/l2f/` é uma aplicação pronta para quadrotor (observação =
posição, quaternion, velocidades linear e angular, histórico de ações) construída sobre
o `Executor`, com ABI C completa:

```c
void  rl_tools_inference_applications_l2f_init(void);
void  rl_tools_inference_applications_l2f_reset(void);
float rl_tools_inference_applications_l2f_test(RLtoolsInferenceApplicationsL2FAction*);
RLtoolsInferenceExecutorStatus rl_tools_inference_applications_l2f_control(
        uint64_t nanoseconds,
        RLtoolsInferenceApplicationsL2FObservation*,
        RLtoolsInferenceApplicationsL2FAction*);
const char* rl_tools_inference_applications_l2f_checkpoint_name(void);
```

O padrão de uso: **você define a struct de configuração `RL_TOOLS_INFERENCE_APPLICATIONS_L2F_CONFIG`
antes de incluir `c_backend.h`**, e o backend se instancia em cima dela. Se o seu problema
é um quadrotor, use isso direto. Se não, siga o passo 6 e escreva a sua própria ponte
sobre o `Executor` — é o mesmo padrão, sem a parte específica de quadrotor.

---

## Passo 6 — O arquivo de ponte

> **Atenção: isto é o desenho de malha fechada, não o código atual.** O `app/` implementado
> hoje ([`app/src/policy.h`](../app/src/policy.h), [`app/src/policy.cpp`](../app/src/policy.cpp))
> expõe só o self-test: `policy_input_dim/output_dim`, `policy_checkpoint_name/commit`,
> `policy_selftest()` e `policy_selftest_num_values()`. Ele chama `rlt::evaluate` direto
> sobre `checkpoint::actor::module` (batch 13), **sem** `Executor`, `c_interface.h`,
> `policy_init/reset/control` nem `CHANGE_BATCH_SIZE`. O que está abaixo é o alvo para
> fechar a malha (ver [doc 00 §0.10](https://github.com/JoseGomesJr/embedded-rl/blob/quant-estudo/docs/00-ponta-a-ponta.md#010-do-self-test-à-malha-fechada-o-que-ainda-falta))
> e ainda não foi compilado neste repo.

Um único `.cpp` na aplicação. Todo o C++ do RLtools fica confinado nele; o resto da
aplicação vê apenas uma ABI C. Molde de referência:
`rl-tools/tests/src/inference/executor/l2f_c_interface.cpp`.

### `app/src/policy.h` — a ABI C

```c
#ifndef POLICY_H
#define POLICY_H
#include <stdint.h>
#include <stdbool.h>
#include <rl_tools/inference/executor/c_interface.h>

#ifdef __cplusplus
extern "C" {
#endif

#define POLICY_OBS_DIM     3    // = ENVIRONMENT::OBSERVATION_DIM
#define POLICY_ACTION_DIM  1    // = ENVIRONMENT::ACTION_DIM

void        policy_init(void);
void        policy_reset(void);
float       policy_selftest(void);              // abs_diff vs. o exemplo do checkpoint
const char* policy_checkpoint_name(void);

RLtoolsInferenceExecutorStatus policy_control(uint64_t nanoseconds,
                                              const float* observation,   // [POLICY_OBS_DIM]
                                              float* action);             // [POLICY_ACTION_DIM]
#ifdef __cplusplus
}
#endif
#endif
```

### `app/src/policy.cpp` — a implementação

A ordem dos includes importa: `operations/arm.h` primeiro (grupos 1–3), depois as
camadas, depois o executor, depois o checkpoint.

```cpp
#include <rl_tools/operations/arm.h>

// escolha explícita da implementação otimizada da camada densa
#include <rl_tools/nn/layers/dense/operations_arm/opt.h>
// as demais camadas usam a implementação genérica
#include <rl_tools/nn/layers/standardize/operations_generic.h>       // se NORMALIZE_OBSERVATIONS
#include <rl_tools/nn/layers/sample_and_squash/operations_generic.h> // SAC/TD3
#include <rl_tools/nn/layers/gru/operations_generic.h>               // políticas recorrentes
#include <rl_tools/nn_models/mlp/operations_generic.h>
#include <rl_tools/nn_models/sequential/operations_generic.h>

#include <rl_tools/inference/executor/operations_generic.h>

#include "checkpoint.h"   // gerado no treino (doc 05)
#include "policy.h"

namespace rlt = rl_tools;

using DEVICE = rlt::devices::arm::OPT<rlt::devices::DefaultARMSpecification>;
using TI     = typename DEVICE::index_t;
using RNG    = typename DEVICE::SPEC::RANDOM::ENGINE<>;

// O tipo salvo carrega o batch/sequence do TREINO. No firmware é 1 e 1.
using POLICY = rlt::checkpoint::actor::TYPE
                 ::template CHANGE_BATCH_SIZE<TI, 1>
                 ::template CHANGE_SEQUENCE_LENGTH<TI, 1>;
using TYPE_POLICY = typename POLICY::SPEC::TYPE_POLICY;
using T = typename TYPE_POLICY::DEFAULT;

static constexpr uint64_t NS = 1000ull * 1000ull;

using EXEC_SPEC = rlt::inference::executor::Specification<
    TYPE_POLICY, TI,
    uint64_t,                       // TIMESTAMP: precisa ter >= 8 bytes (static_assert)
    POLICY,
    /* CONTROL_INTERVAL_INTERMEDIATE_NS */  2 * NS,    // 500 Hz: taxa dos sensores
    /* CONTROL_INTERVAL_NATIVE_NS       */ 10 * NS,    // 100 Hz: taxa do TREINO
    /* FORCE_SYNC_INTERMEDIATE          */ true,
    /* FORCE_SYNC_NATIVE                */ 0,
    /* FORCE_SYNC_NATIVE_RUNTIME        */ false,
    rlt::inference::executor::WarningLevelsDefault<TYPE_POLICY>,
    /* DYNAMIC_ALLOCATION               */ false>;     // <<< sem heap

// tudo estático: vai para .bss, nada em stack de thread, nada em heap
static DEVICE device;
static RNG    rng;
static rlt::inference::Executor<EXEC_SPEC> executor;
static rlt::Tensor<rlt::tensor::Specification<T, TI,
        rlt::tensor::Shape<TI, 1, POLICY_OBS_DIM>,    false>> obs_tensor;
static rlt::Tensor<rlt::tensor::Specification<T, TI,
        rlt::tensor::Shape<TI, 1, POLICY_ACTION_DIM>, false>> act_tensor;

extern "C" void policy_init(void){
    rlt::init(device, rng, /*seed=*/0);
    rlt::malloc(device, executor);      // no-op com DYNAMIC_ALLOCATION=false
    rlt::malloc(device, obs_tensor);
    rlt::malloc(device, act_tensor);
    policy_reset();
}

extern "C" void policy_reset(void){
    rlt::reset(device, executor, rlt::checkpoint::actor::module, rng);
}

extern "C" const char* policy_checkpoint_name(void){
    return rlt::checkpoint::meta::name;
}

extern "C" RLtoolsInferenceExecutorStatus
policy_control(uint64_t nanoseconds, const float* observation, float* action){
    for(TI i = 0; i < POLICY_OBS_DIM; i++){
        rlt::set(device, obs_tensor, observation[i], 0, i);
    }
    auto status = rlt::control(device, executor, nanoseconds,
                               rlt::checkpoint::actor::module,
                               obs_tensor, act_tensor, rng);
    for(TI i = 0; i < POLICY_ACTION_DIM; i++){
        action[i] = rlt::get(device, act_tensor, 0, i);
    }
    return rlt::convert(status);   // Status<SPEC> -> RLtoolsInferenceExecutorStatus
}
```

`rlt::convert()` e `rl_tools_inference_executor_status_message()` vivem em
`inference/executor/c_backend.h`; inclua-o se for usar a ABI C do status:

```cpp
#include <rl_tools/inference/executor/c_backend.h>
```

### Escolhendo os dois intervalos

- `CONTROL_INTERVAL_NATIVE_NS` = **a frequência em que a política foi treinada**.
  É o `DT` do seu ambiente ([doc 03](https://github.com/JoseGomesJr/embedded-rl/blob/main/docs/03-ambiente-customizado.md)). `DT = 0.05` ⇒
  20 Hz ⇒ `50'000'000`.
- `CONTROL_INTERVAL_INTERMEDIATE_NS` = a frequência em que você quer emitir comandos.
  Se for igual à nativa, use o mesmo valor e `FORCE_SYNC_INTERMEDIATE = true`.

Para uma MLP puramente feed-forward (sem GRU) o executor é opcional — dá para chamar
`rlt::evaluate(...)` direto. Mas mesmo aí ele vale pelos diagnósticos de temporização.

---

## Passo 7 — Eliminar o heap

Três camadas de defesa:

1. **`DYNAMIC_ALLOCATION = false`** em todo `Specification` (executor e tensores).
   É o mecanismo principal: o container passa a carregar um array embutido em vez de
   um ponteiro. `rlt::malloc()` continua sendo chamado — vira no-op.
2. **`-DRL_TOOLS_DISABLE_DYNAMIC_MEMORY_ALLOCATIONS`** como rede de segurança: remove as
   sobrecargas de `malloc` para `MatrixDynamic` (`containers/matrix/operations_generic.h:51`).
   Se algo ainda tentasse alocar, vira erro de compilação em vez de falha em runtime.
   Relacionada: `RL_TOOLS_DISABLE_ALIGNED_MEMORY_ALLOCATIONS`.
3. **Objetos `static` em escopo de arquivo**, nunca em stack de thread. Um
   `Executor` com GRU carrega o estado recorrente e os buffers inteiros — pode passar
   facilmente de vários KB e estourar a pilha da thread.

No `app/CMakeLists.txt`:

```cmake
zephyr_compile_definitions(RL_TOOLS_DISABLE_DYNAMIC_MEMORY_ALLOCATIONS)
```

---

## Passo 8 — A thread de controle

O `Specification` do executor tem `static_assert(sizeof(TIMESTAMP) >= 8)`. Não é
capricho: em nanossegundos, um `uint32_t` estoura em ~4,3 segundos. Use `uint64_t` e
converta o tempo do Zephyr para ns:

```c
#include <zephyr/kernel.h>
#include "policy.h"

#define CTRL_PERIOD_MS 10       /* 100 Hz */
#define CTRL_STACK     4096
#define CTRL_PRIO      K_PRIO_COOP(4)

static void control_thread(void *a, void *b, void *c){
    ARG_UNUSED(a); ARG_UNUSED(b); ARG_UNUSED(c);

    policy_init();
    printk("policy: %s\n", policy_checkpoint_name());
    printk("selftest abs_diff: %e\n", (double)policy_selftest());

    float obs[POLICY_OBS_DIM];
    float act[POLICY_ACTION_DIM];

    while (1) {
        uint64_t t_ns = k_ticks_to_ns_floor64(k_uptime_ticks());

        sensors_read(obs);                                  /* seu código */
        RLtoolsInferenceExecutorStatus st = policy_control(t_ns, obs, act);

        if (st.OK) {
            actuators_write(act);                           /* seu código */
        } else {
            char msg[96];
            rl_tools_inference_executor_status_message(st, msg, sizeof(msg));
            printk("policy problem: %s\n", msg);
            actuators_safe();                               /* seu código */
        }
        k_msleep(CTRL_PERIOD_MS);
    }
}

K_THREAD_DEFINE(ctrl_tid, CTRL_STACK, control_thread, NULL, NULL, NULL,
                CTRL_PRIO, 0, 0);
```

Notas de tempo real:

- `k_ticks_to_ns_floor64` e `k_uptime_ticks` estão em
  `zephyr/include/zephyr/sys/time_units.h` e `zephyr/include/zephyr/kernel.h`.
- Prefira **prioridade cooperativa** (`K_PRIO_COOP`) para a thread de controle.
- Para um período estável, troque `k_msleep` por um `k_timer` ou por
  `k_sleep(K_TIMEOUT_ABS_MS(...))`. Jitter no `t_ns` aparece direto em
  `status.timing_jitter.MAGNITUDE`.
- `timing_jitter`/`timing_bias` fora de `[0.8, 1.2]` (limiares em
  `WarningLevelsDefault`) indicam que a malha não está fechando no ritmo esperado —
  é o seu canário de perda de deadline.
- `rl_tools_inference_executor_status_message()` não usa `printf` da libc; é seguro
  chamá-lo de contextos restritos.

---

## Passo 9 — Validar numericamente no alvo

**Faça isto antes de fechar a malha com atuadores reais.** O `checkpoint.h` traz o par
`example::{input, output}` justamente para isso: se o firmware reproduz a saída
registrada no treino, o export e o toolchain estão corretos.

Em `policy.cpp`:

```cpp
static rlt::checkpoint::actor::TYPE::template Buffer<false> test_buffer;
static rlt::checkpoint::actor::TYPE::template State<false>  test_state;
static rlt::Tensor<rlt::tensor::Specification<T, TI,
        rlt::checkpoint::example::output::SHAPE, false>> test_output;

extern "C" float policy_selftest(void){
    rlt::malloc(device, test_buffer);
    rlt::malloc(device, test_output);
    rlt::Mode<rlt::mode::Evaluation<>> mode;
    rlt::evaluate(device, rlt::checkpoint::actor::module,
                  rlt::checkpoint::example::input::container,
                  test_output, test_buffer, rng, mode);
    return rlt::abs_diff(device, rlt::checkpoint::example::output::container, test_output)
         / rlt::checkpoint::example::output::SPEC::SIZE;
}
```

Esperado: `abs_diff < 1e-5` (o mesmo critério de
`rl-tools/src/rl/zoo/load_checkpoint_code.cpp` e de
`rl_tools_inference_applications_l2f_test()`).

Sequência recomendada de validação, do mais barato ao mais caro:

1. **Host**, com o `checkpoint.h` (seção 5.5) — isola problemas do export.
2. **`native_sim`** — valida a integração Zephyr (Kconfig, CMake, ABI C) sem hardware.
3. **`qemu_cortex_m3`** — valida a cross-compilação ARM e o `arm::OPT`.
   Sem FPU: útil para compilar, inútil para medir tempo.
4. **Placa real** (`nucleo_h743zi`, `nucleo_f429zi`, …) — mede tempo de verdade.
5. **Malha fechada.**

O `test_buffer` da política em batch de treino pode ser grande; se a RAM apertar,
compile o selftest sob um `#ifdef` e remova-o do build de produção (o RLtools usa
`RL_TOOLS_DISABLE_TEST` para o mesmo fim no backend do L2F).

---

## Passo 10 — Flags de compilação

```cmake
# app/CMakeLists.txt
cmake_minimum_required(VERSION 3.20.0)
find_package(Zephyr REQUIRED HINTS $ENV{ZEPHYR_BASE})
project(rl_policy)

target_sources(app PRIVATE src/main.c src/policy.cpp)

zephyr_compile_definitions(RL_TOOLS_DISABLE_DYNAMIC_MEMORY_ALLOCATIONS)

# otimização só do arquivo de ponte (o resto do firmware segue CONFIG_SPEED_OPTIMIZATIONS)
set_source_files_properties(src/policy.cpp PROPERTIES COMPILE_OPTIONS "-O3;-ffast-math")
```

O que **não** fazer:

- Não defina `RL_TOOLS_ENABLE_HDF5`, `RL_TOOLS_ENABLE_ZLIB`, `RL_TOOLS_ENABLE_JSON`,
  `RL_TOOLS_ENABLE_TENSORBOARD` — são todos de host e puxam dependências inexistentes.
- Não defina nenhum `RL_TOOLS_BACKEND_*` (OpenBLAS/MKL/Accelerate/CUDA).
- Não passe `-march=native` (cross-compilação). As flags de arquitetura e FPU vêm do
  board Zephyr.
- Não inclua nenhum `operations_cpu.h` do RLtools — todos dependem de
  `<iostream>`/`<filesystem>`.

### Opcional: colocar a inferência em RAM rápida

O RLtools respeita a macro `RL_TOOLS_FUNCTION_PLACEMENT` (definida vazia se você não
definir). Em STM32H7, definir isso como um atributo de seção permite mover o forward
pass para ITCM:

```cmake
zephyr_compile_definitions(RL_TOOLS_FUNCTION_PLACEMENT=__attribute__\(\(section\(\".itcm\"\)\)\))
```

Só vale a pena depois de medir ([doc 07](07-desempenho-e-troubleshooting.md)), e exige
uma seção `.itcm` no linker script do board.

---

## 6.11 Particularidades da MiniSTM32H743

O que muda ao usar `-b mini_stm32h743` (WeAct Studio MiniSTM32H743 Core Board):

| Item | Valor | Onde está definido |
|---|---|---|
| SoC | STM32H743VI, Cortex-M7, FPU dupla precisão, I/D-cache | `soc/st/stm32/stm32h7x/Kconfig` |
| Clock | a placa roda a 480 MHz, mas o DTS de placa do Zephyr configura **240 MHz** (`&pll mul-n = <96>`, `&rcc clock-frequency = DT_FREQ_M(240)`); 480 MHz exige overlay (ver `quantizacao/ATIVIDADES-CMSIS-NN.md`, B3) | `mini_stm32h743.dts` |
| RAM | 512 KB (`sram0`, AXI @ `0x24000000`) + SRAM1/2/3, ITCM 64 KB, DTCM 128 KB | `dts/arm/st/h7/stm32h743.dtsi` |
| Flash | 2 MB | `mini_stm32h743.yaml` |
| Console | **USB CDC ACM**, automático | `mini_stm32h743.dts:165` + `Kconfig.defconfig` |
| Runners | `dfu-util`, `jlink` (`--device=STM32H743VI`) | `board.cmake` do Zephyr |
| Runner extra | `openocd` (ST-Link/SWD) | `boards/weact/mini_stm32h743/` |

**O console não precisa de código.** O board DTS inclui
`boards/common/usb/cdc_acm_serial.dtsi` (que define `zephyr,console = &board_cdc_acm_uart`)
e o `Kconfig.defconfig` do board faz source de
`boards/common/usb/Kconfig.cdc_acm_serial.defconfig`, que já liga
`USB_DEVICE_STACK_NEXT=y` e `CDC_ACM_SERIAL_INITIALIZE_AT_BOOT=y`. Nada de `usb_enable()`
na aplicação.

O preço é a **corrida de enumeração**: o dispositivo só aparece como `/dev/ttyACM*` ~2 s
depois do boot, e tudo que for impresso antes se perde. Duas saídas:

1. Dormir `K_SECONDS(3)` no início do `main()` e repetir o relatório algumas vezes
   (o que a app de referência faz).
2. Usar RTT, já que o módulo `segger` está no workspace — imune ao problema:
   ```bash
   west build -b mini_stm32h743 app -S rtt-console --pristine
   ```
   Custo medido: +760 B de Flash, +1280 B de RAM.

### Gravando com ST-Link

O `board.cmake` upstream da placa registra só `dfu-util` e `jlink` — com um ST-Link,
`west flash --runner openocd` falharia com *"runner openocd is not configured"*. A
solução aqui é uma **board extension** (Zephyr ≥ 3.7,
`zephyr/doc/hardware/porting/board_porting.rst`, seção *Board extensions*): um diretório
de placa fora da árvore cujo `board.yml` traz apenas `extend: <placa existente>`. O
`board.cmake` dele é incluído **junto** com o original — `kernel.cmake` itera sobre
`BOARD_DIRECTORIES` — então os runners somam em vez de substituir, e um `west update`
não desfaz nada.

```
boards/weact/mini_stm32h743/
├── board.yml                 # board: { extend: mini_stm32h743 }
├── board.cmake               # board_runner_args(openocd ...) + openocd.board.cmake
└── support/openocd.cfg       # interface/stlink.cfg + target/stm32h7x_dual_bank.cfg
```

O board root é registrado pelo próprio `app/CMakeLists.txt`
(`list(APPEND BOARD_ROOT ${CMAKE_CURRENT_LIST_DIR}/..)`, antes do `find_package`), no
mesmo espírito do `ZEPHYR_EXTRA_MODULES` do passo 2 — sem `-DBOARD_ROOT=` na linha de
comando.

Dois detalhes do `board.cmake` que não são óbvios:

- `--target-handle=_CHIPNAME.cpu0`: `target/stm32h7x.cfg` cria o alvo como
  `$_CHIPNAME.cpu0` e nunca define `_TARGETNAME`, que é o default do runner. Sem isso,
  todo `reset halt` do runner erra o alvo. Mesmo argumento em
  `zephyr/boards/st/nucleo_h743zi/board.cmake`.
- O `.cfg` entra por `--cmd-pre-init=source <path>`, não por `--config`. Com `--config`,
  `runners/openocd.py:95` faz `path.samefile(dirname(cfg), <board_dir>/support)` sem
  antes checar se esse diretório existe; `board_dir` no `runners.yaml` continua sendo o
  diretório upstream da placa, que nunca teve `support/`, e o runner morre com
  `FileNotFoundError` antes de invocar o openocd. É bug do Zephyr, não da extensão. Como
  `source <path absoluto>` equivale a `-f <path>` e os comandos de `--cmd-pre-init`
  também são emitidos antes do `init`, o resultado é idêntico.

O `openocd.cfg` é o da `nucleo_h743zi` **sem** `connect_assert_srst`: o header SWD da
WeAct pode não trazer NRST, e um `srst` exigido e ausente trava o `init`. Sem
`reset_config`, o reset sai por `SYSRESETREQ` pelo próprio SWD.

Ligação: 3V3, SWDIO, SWCLK, GND no header SWD (conferir a serigrafia). Se a placa já
estiver alimentada pelo USB, **não** ligar o 3V3 do probe. BOOT0 solto (nível baixo) —
o passe BOOT0+RESET só existe para o caminho DFU.

```bash
west build -b mini_stm32h743 app --pristine
sed -n '/^runners:/,/^$/p' build/zephyr/runners.yaml   # dfu-util, jlink, openocd
west flash --runner openocd
```

Sem depender do build system (Arch/CachyOS já traz as regras udev `49-stlinkv2*.rules`,
com `uaccess` — não precisa de sudo):

```bash
openocd -f interface/stlink.cfg -f target/stm32h7x.cfg \
        -c "program build/zephyr/zephyr.hex verify reset exit"
st-flash --reset write build/zephyr/zephyr.bin 0x08000000
```

Bônus: `west debug --runner openocd` passa a funcionar. O `doc/index.rst` da placa diz
*"This current Zephyr port does not support debugging"* — isso vale para o caminho DFU,
que de fato não tem como parar o núcleo.

**Desempenho esperado.** O paper mede 53 µs por inferência de uma rede [64,64] num
STM32H743 a 460 MHz. A 240 MHz, escalando linearmente, isso vira ~100 µs; a política do
`example/` é [32,32] (≈4× menos MACs), então a ordem de grandeza esperada é **20–30 µs**.
Número não medido aqui — medir com `k_cycle_get_32()` e descartar as primeiras iterações
por causa da I/D-cache do M7. O que já foi medido na placa é a **correção numérica**
(`abs_diff = 3,496042e-07`), não o tempo: a app de self-test não instrumenta latência.

## Resumo do fluxo

```
example/src/main.cpp  ──(+ step de checkpoint)──▶  experiments/.../steps/N/checkpoint.h
                                                                  │  cp
                                                                  ▼
                                                       app/src/checkpoint.h
                                                                  │  #include
                                                                  ▼
   rltools-module ──(zephyr_include_directories)──▶  app/src/policy.cpp
                                                                  │  extern "C"
                                                                  ▼
                                                       app/src/main.c
```

Implementação viva desse diagrama: [`app/`](../app/README.md).
