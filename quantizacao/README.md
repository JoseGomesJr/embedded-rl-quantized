# Quantização da política no RLtools: W8A32 e W8A8

Proposta do que fazer para rodar a política com pesos int8 (W8A32) e depois com pesos e
ativações int8 (W8A8) no STM32H743, como validar cada passo e o que estudar. As tarefas
estão em dois arquivos: [fase 1, W8A32 e W8A8 com CMSIS-NN](ATIVIDADES-CMSIS-NN.md), para dois
desenvolvedores, e [fase 2, kernel W8A8 próprio](ATIVIDADES-KERNEL-PROPRIO.md), para um.

> **Plano operacional:** [`w8a32/README.md`](w8a32/README.md) (W8A32 no RLtools, atividades para dois devs). Próximo passo (trabalho futuro): [`w8a8/README.md`](w8a8/README.md). Substituem o corte em `ATIVIDADES-CMSIS-NN.md`.

Este documento substitui a [doc 10](../docs/10-quantizacao-rltools.md) como plano operacional.
A doc 10 continua valendo como motivação; as correções a ela estão no §7.

Caminhos do RLtools são relativos a `rl-tools/include/rl_tools/`, no fork `b32d998`.

## 1. Objetivo e o que esperar

**Política de referência:** o ator TD3 do balancer que a app embarca hoje
(`app/src/checkpoint.h`, run `td3_s0`). É uma MLP 8 → 32 → 32 → 1, com `FAST_TANH` nas ocultas,
`TANH` na saída e a camada `td3_sampling` no fim (só um `clamp` em `Mode<Evaluation>`).

| | Float32 (hoje) | W8A32 | W8A8 |
|---|---|---|---|
| Pesos | 1312 × 4 B | 1312 × 1 B + 65 escalas | 1312 × 1 B + 65 escalas |
| Bias | 65 × 4 B | 65 × 4 B (float) | 65 × 4 B (int32) |
| Total de parâmetros | **5508 B** | **≈ 1832 B (≈ 3×)** | ≈ 1832 B + parâmetros de requantização e LUTs |
| Aritmética | FMA float | int8 → float, FMA float | int8 × int8 → int32 |

A conta é por camada: 8·32 + 32·32 + 32·1 = 1312 pesos e 32 + 32 + 1 = 65 bias. A redução é de
≈ 3×, não 4×, porque bias e escalas continuam com 4 bytes. São ≈ 1,4 mil MAC por inferência.

**Expectativa honesta para o Cortex-M7 desta placa, a 480 MHz (estimativa, a medir):**

- **W8A32 não deve acelerar e pode ficar mais lento.** Cada peso precisa de load com extensão
  de sinal, conversão para float (`VCVT`) e só então a FMA. O ganho é de memória: blob A/B menor
  ([doc 09](https://github.com/JoseGomesJr/embedded-rl/blob/main/docs/09-estudo-rltools-swap-ab.md)), menos setores de Flash e redes maiores no
  mesmo espaço.
- **W8A8 pode ganhar até ~2× em latência**, se ganhar. O caminho DSP do CMSIS-NN faz 4 MAC int8
  com 2× `SXTAB16` + 2× `SMLAD`, mas o M7 já faz ~1 FMA float por ciclo. O ganho de 4,6× do paper
  do CMSIS-NN é contra ponto fixo do CMSIS-DSP, **não contra float**.
- Com 1,4 mil MAC, o overhead (tanh, chamadas, requantização por saída) pesa tanto quanto o
  produto matriz-vetor. Só a medição com DWT decide. É esse overhead que o kernel próprio da
  fase 2 ataca ([KERNEL-PROPRIO.md](KERNEL-PROPRIO.md)).

## 2. Matemática

### W8A32 (só pesos)

Quantização simétrica por linha (canal de saída), com escala em float:

$$
s_r = \frac{\max_c |W_{rc}|}{127},\qquad q_{rc} = \mathrm{round}(W_{rc}/s_r) \in [-127, 127]
$$

$$
y_r = \mathrm{act}\Big(s_r \sum_c q_{rc}\,x_c + b_r\Big)
$$

A escala entra **uma vez por saída**, depois do acumulador, e o bias continua float. É o mesmo
esquema do *int8 weight-only* do torchao e da *dynamic range quantization* do TFLite. Não existe
kernel W8A32 pronto para MCU, então ele será escrito.

### W8A8 (pesos e ativações)

Segue a especificação int8 do LiteRT/TFLite e Jacob et al. (2018):

- Representação: $r = S\,(q - Z)$.
- Pesos: simétricos, por canal, $Z_w = 0$, $q \in [-127, 127]$.
- Ativações: assimétricas, por tensor, $q \in [-128, 127]$.
- Bias: int32, com $S_b = S_x S_w$ e $Z_b = 0$, somado direto no acumulador.
- Requantização: $q_y = Z_y + M \sum (q_x - Z_x)\,q_w$ com $M = S_x S_w / S_y = M_0 \cdot 2^{-n}$.
  $M_0$ fica em Q31 e a conta é *doubling high multiply* + shift com arredondamento, que é o
  `arm_nn_requantize` do CMSIS-NN.
- `tanh`: saída fixa em $S = 1/128$, $Z = 0$. A entrada int8 tem 256 valores possíveis, então
  cada camada ganha uma LUT de 256 entradas, montada no conversor. Só as **pré-ativações**
  precisam de calibração; as saídas do tanh têm escala fixa. A LUT é decisão nossa: o TFLM
  calcula o tanh int8 em ponto fixo e o CMSIS-NN não tem tanh s8 (a LUT de 8 bits existe no
  TFLite de desktop).
- Fronteiras: a observação float é quantizada na entrada da 1ª camada, e a última camada
  desquantiza para float, porque a `td3_sampling` trabalha em float.

**Calibração:** rodar a política float em rollouts do `BalancerEnv` e registrar as
pré-ativações de cada camada. Comparar min/max e percentil 99,9. A observação já sai com escalas
fixas de `sim/balancer/balancer/interface.py`, então começar com escala por tensor na entrada;
escala por feature só se a calibração mostrar faixas muito diferentes.

## 3. O que o RLtools tem e o que falta

Não há nenhum código de quantização no RLtools hoje (nada de escala, zero-point ou int8 nas
camadas), nem issues ou documentação sobre o assunto. O que existe e o que impede:

| Ponto | Onde | Situação |
|---|---|---|
| Precisão mista por categoria | `numeric_types/policy.h:10-34` | `Policy<float, UseCase<categories::Parameter, int8_t>>` compila, mas **não serve**: o bias também vira int8 (`nn/parameters/parameters.h:49`), `init_weights` trunca, o persist falha e o `evaluate` genérico fica silenciosamente errado (abaixo). É preciso um tipo de parâmetro novo, não só trocar o tipo |
| `evaluate` genérico da densa | `nn/layers/dense/operations_generic.h:93-110` | Só exige um membro `.parameters`. Com pesos int8 ele compila e multiplica `int8 × float` **sem escala**. Por isso o membro int8 do tipo novo terá outro nome |
| Capability | `nn/capability/capability.h:30-38` | `Forward` fixa `PARAMETER_TYPE = Plain`. Uma capability nova `QuantizedForward` resolve, e `CHANGE_CAPABILITY` (`nn_models/sequential/model.h:270-271`) a propaga a todas as camadas **sem tocar em `dense/layer.h`** |
| Kernel do firmware | `nn/layers/dense/operations_arm/opt.h:18-23` | `static_assert` de mesmo tipo em peso, bias, entrada e saída. Não será usado no caminho quantizado (§4) |
| Persistência | `containers/matrix/persist_code.h:16-24`, `containers/tensor/persist_code.h:49` | Já aceita `char`, `unsigned char`, `short`, `int`…, mas não `signed char` (= `int8_t`). E `data_ss << value` imprimiria um `signed char` como caractere, não como número |
| Exportação | `rl/loop/steps/checkpoint/operations_cpu.h:118-180` | O checkpoint do balancer vem do **pip** `rltools` (`state.export_policy()`), não do fork. O fork tem o molde para o conversor: `CHANGE_CAPABILITY` → `copy` → `save_code` |
| `td3_sampling` | `nn/layers/td3_sampling/` | Sem parâmetros; em `Mode<Evaluation>` só faz `clamp`. Fica float. O bug do `persist_code.h:36` ainda está no fork (o `train_td3.py` contorna) |
| Linguagem | `app/prj.conf` | C++17: sem *concepts*; a escolha de overload depende de ordenação parcial de templates |

## 4. O que escrever em C++

**Decisão de desenho (a mais simples que funciona):** no ator TD3, **todas** as camadas densas
ficam quantizadas. Então o `policy.cpp` quantizado não inclui o `opt.h`, não há overload float
concorrendo com o quantizado, e **um único kernel W8A32 genérico** roda no host e no ARM. Se um
dia houver camadas float e int8 misturadas, será preciso um overload específico para `arm::OPT`,
porque o do `opt.h:13` e um genérico quantizado ficariam ambíguos.

### No fork do RLtools

| Arquivo novo | Conteúdo |
|---|---|
| `nn/parameters/quantized/parameters.h` | `Quantized::Specification` com a mesma assinatura de 7 argumentos de `Plain` (`dense/layer.h` a instancia assim). Especializado por categoria: **Weights** = tensor int8 (`values`) + tensor float de escalas `[OUTPUT_DIM]`; **Biases** = herda `Plain::Instance` (float) |
| `nn/parameters/quantized/operations_generic.h` | `malloc`, `free` e `copy(Plain → Quantized)`, que é o quantizador (absmax por linha). Uma sobrecarga cobre fontes `Plain`, `Gradient` e Adam, por herança |
| `nn/parameters/quantized/persist_code.h` | `save_code_split` emitindo `values_memory` (int8), `scales_memory` (float) e um objeto chamado `parameters`, que é o nome que `dense/persist_code.h:51` referencia |
| `nn/capability/` | `QuantizedForward<DYNAMIC_ALLOCATION, CONST>` com `TAG = Forward`, `PARAMETER_TYPE = Quantized`, `CHANGE_PARAMETERS` e o `to_string` do persist |
| `nn/layers/dense/operations_quantized_generic.h` | `evaluate` W8A32: acumula `(float)q · x` por linha, aplica `s_r` e o bias no fim, depois a ativação. Selecionado por ordenação parcial (mais especializado no 2º argumento que o genérico float) |

| Arquivo alterado | Mudança |
|---|---|
| `containers/matrix/persist_code.h` | aceitar `signed char` em `get_type_string` |
| `containers/tensor/persist_code.h:49` | imprimir inteiros com `(int)value`, sem sufixo `f` |

### No projeto

| Arquivo | Conteúdo |
|---|---|
| `quantizacao/tools/quantize_checkpoint.cpp` (novo) | Compilado contra o fork no host. Lê `app/src/checkpoint.h`, faz `policy::TYPE::CHANGE_CAPABILITY<QuantizedForward<true, false>>`, `copy` (quantiza) e `save_code` → `checkpoint_q.h` |
| `app/src/policy.cpp` | Trocar `dense/operations_arm/opt.h` pelo kernel quantizado e incluir `checkpoint_q.h` |

### W8A8, em cima do mesmo tipo

- O `Quantized` de Weights ganha escala e zero-point da entrada, multiplicadores $M_0$/shift
  por canal e a LUT do tanh; o de Biases passa a int32. Tudo continua dentro de `weights` e
  `biases`, então `dense/layer.h` segue intocado.
- Kernel genérico inteiro em C++ (referência no host, bit-exato).
- No ARM, **fase 1 (checkpoint CK):** CMSIS-NN, `arm_fully_connected_per_channel_s8`. O Zephyr já tem o módulo (`modules/lib/cmsis-nn`, `CONFIG_CMSIS_NN` +
  `CONFIG_CMSIS_NN_FULLYCONNECTED`). Como `CMSIS_NN` faz `select CMSIS_DSP`, o allowlist do
  nosso `west.yml` precisa de `cmsis-nn` **e** `cmsis-dsp`. O CMSIS-NN não tem tanh s8, então a
  LUT continua nossa.
- No ARM, **fase 2:** kernel próprio especializado em tempo de compilação (rede fundida numa
  função, entrada expandida uma vez por camada, zero-point no bias, pesos em int16, epílogo com
  `SSAT` e LUT encadeada), bit-exato com o CK. Estudo e estimativas em
  [KERNEL-PROPRIO.md](KERNEL-PROPRIO.md).

## 5. Testes de validação

Cada teste tem um critério numérico. Os vetores dourados (V0) são o contrato entre as duas
vertentes: o C++ é validado contra eles, não contra si mesmo.

| ID | Teste | Onde | Critério de aceite |
|---|---|---|---|
| **V0** | Referência dourada: PTQ simulada em NumPy sobre os pesos do checkpoint, gerando saídas W8A32 (float) e W8A8 (inteiras, bit-exatas) para ~10 mil observações de rollouts + os 32 pares do `app/src/reference.h` | Python | — (é a referência) |
| **V1** | Kernel: `evaluate` quantizado contra V0, com `DefaultCPU` e com `arm::OPT` em x86 (`-DHOST_ARM_OPT`), em GTest no padrão de `rl-tools/tests/src/nn/arm.cpp` | host | W8A32: $\lvert\Delta\rvert \le 10^{-6}$; W8A8: igual bit a bit |
| **V2** | Round-trip: conversor → `checkpoint_q.h` → recompilar → mesmas saídas do V1 | host | idêntico ao V1 |
| **V3** | Erro local contra a política float, no mesmo dataset | host | reportar média, máximo e P99 de $\lvert\Delta a\rvert$ (sem limiar: alimenta a decisão) |
| **V4** | Malha fechada: `sim/balancer/evaluate.py`, 100 episódios randomizados, seeds 10000–10099, política quantizada em NumPy passada como controlador (`reset()`/`__call__`, a mesma interface do controlador TD3 do `evaluate.py`); varredura 8/6/4 bits só na PTQ simulada | Python | Δsucesso ≤ 2 p.p. e Δretorno ≤ 2 % contra o float (0,88 / 854,6 no `td3_s0`) |
| **V5** | Firmware: self-test quantizado em `native_sim` e na placa, contra as saídas esperadas do host | alvo | W8A32: `abs_diff` < 1e-5; W8A8: bit-exato |
| **V6** | Métricas: Flash/RAM (`rom_report`/`ram_report`) e ciclos DWT do `evaluate` (média, máximo, desvio, descartando aquecimento) — float × W8A32 × W8A8 | placa | sem limiar: é o resultado da pesquisa |

O V4 vem **antes** de qualquer C++: se 8 bits não preservarem o retorno em malha fechada, o
plano muda antes de investir nos templates.

## 6. Riscos

| Risco | Mitigação |
|---|---|
| `evaluate` float genérico aceitar pesos int8 sem escala | membro int8 com nome diferente de `parameters` → erro de compilação |
| Ambiguidade de overload se camadas float e int8 coexistirem | não incluir `opt.h` no TU quantizado; documentado no §4 |
| Templates C++17 e `static_assert` em cadeia (`malloc`, `copy`, persist, capability) | começar pelo GTest V1 no host, com mensagens de erro curtas |
| W8A32 mais lento que float no M7 | é esperado; o resultado vale por memória e blob (V6) |
| `RL_TOOLS_DISABLE_DYNAMIC_MEMORY_ALLOCATIONS` no firmware | o `checkpoint_q.h` precisa sair com tensores `CONST` (`QuantizedForward<true, true>` no export) |
| Doc 12 cita `host-selftest/ptq.cpp`, que não existe no repositório | a PTQ simulada recomeça em Python (V0) |

## 7. Correções à doc 10

1. A rede é **8** → 32 → 32 → 1 (balancer), não 3 → 32 → 32 → 1; a redução é ≈ 3×, não 4×.
2. O persist já aceita vários inteiros; falta `signed char` e a impressão numérica. As linhas
   certas são `containers/matrix/persist_code.h:16-24` e `containers/tensor/persist_code.h:49`.
3. O bf16 × bf16 → f32 de `operations_cpu_blas.h` está no `forward` (`:106`), não no `evaluate`,
   cujos `static_assert` recusam tipos mistos.
4. O `PARAMETER_TYPE` **não** é configurável na capability `Forward` (fixa `Plain`): é preciso
   uma capability nova.
5. O `log_std` do PPO (`mlp_unconditional_stddev/network.h:19`) seria quantizado junto. Não
   afeta o TD3, que não tem essa camada.
6. A LUT int8 do tanh depende das escalas de cada camada, então mora no kernel, não em
   `nn/activation_functions.h`.
7. O CMSIS-NN não está no `west.yml` do projeto; entra com `cmsis-nn` e `cmsis-dsp`.

## 8. Referências

- Jacob et al., *Quantization and Training of Neural Networks for Efficient
  Integer-Arithmetic-Only Inference* (2018) — <https://arxiv.org/abs/1712.05877>
- Especificação int8 do LiteRT — <https://ai.google.dev/edge/litert/models/quantization_spec>
- gemmlowp, `doc/quantization.md` e `fixedpoint/` — <https://github.com/google/gemmlowp>
- CMSIS-NN — <https://github.com/ARM-software/CMSIS-NN> (`Include/arm_nnfunctions.h`,
  `Include/arm_nnsupportfunctions.h`, `Source/NNSupportFunctions/arm_nn_vec_mat_mult_t_s8.c`)
- Kconfig do CMSIS-NN no Zephyr — <https://github.com/zephyrproject-rtos/zephyr/blob/main/modules/cmsis-nn/Kconfig>
- Lai et al., *CMSIS-NN* (2018) — <https://arxiv.org/abs/1801.06601>
- torchao (int8 weight-only) — <https://github.com/pytorch/ao>
- XNNPACK, quantização dinâmica — <https://blog.tensorflow.org/2024/04/faster-dynamically-quantized-inference-with-xnnpack.html>
- Krishnan et al., *QuaRL* (TMLR 2022) — <https://arxiv.org/abs/1910.01055>,
  código <https://github.com/harvard-edge/QuaRL>
- Krishnamoorthi, *Quantizing deep convolutional networks for efficient inference* (2018) —
  <https://arxiv.org/abs/1806.08342>
- Eschmann et al., *RLtools* (JMLR 2024) — <https://arxiv.org/abs/2306.03530>
