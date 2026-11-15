# 10. Norte de estudo: quantização de políticas no RLtools

Como trazer quantização para o RLtools, o que ela pode render nesta pesquisa e por onde
estudar. Nada aqui está implementado: este documento é o mapa, não o resultado. Segue a
mesma linha da [doc 09](https://github.com/JoseGomesJr/embedded-rl/blob/main/docs/09-estudo-rltools-swap-ab.md), com a qual se conecta diretamente
(§10.3).

## 10.1 O que significa quantizar aqui

| Esquema | Pesos | Ativações | Onde faz sentido |
|---|---|---|---|
| **W8A32** (*weight-only*) | int8 + escala por canal | float32 | M7 com FPU: reduz memória e tamanho do blob; aritmética continua em float |
| **W8A8** (inteiro puro) | int8 + escala | int8 + escala/zero-point | Núcleos sem FPU ou com SIMD inteiro (SMLAD); kernels CMSIS-NN |
| **fp16 / bf16** | 16 bits | 16 bits ou float32 | O Cortex-M7 só **converte** fp16, não faz aritmética nesse formato; no RLtools, bf16 só existe no caminho MKL do CPU |

Para o STM32H743 (Cortex-M7 com FPU de precisão dupla), o ponto de partida natural é
**W8A32**. O ganho principal é memória e tamanho de transferência, não velocidade.
**W8A8** é a etapa seguinte, quando o objetivo passar a ser latência e energia.

## 10.2 O que o RLtools já tem (e o que falta)

**Já existe — a infraestrutura de precisão mista:**

- `numeric_types/policy.h`: `Policy<DEFAULT, UseCase<TAG, TYPE>...>` com `GET<TAG>`
  devolve um tipo por **categoria** numérica. As categorias estão em
  `numeric_types/categories.h`: `Parameter`, `Accumulator`, `Activation`, `Buffer`,
  `Input`, `Gradient`, `OptimizerState`. O checkpoint atual usa `Policy<float>` (tudo
  float).
- `nn/parameters/parameters.h:49`: `Plain::Instance` resolve o tipo do peso com
  `GET<numeric_types::categories::Parameter>`, ou seja, o tipo do peso **já é
  configurável** sem mexer nas camadas.
- `nn/capability/capability.h`: o `PARAMETER_TYPE` (`Plain`, `Gradient`) vem da
  capability. É o ponto de extensão para um novo tipo de parâmetro.
- Um precedente de precisão mista: `numeric_types/bf16.h` e
  `nn/layers/dense/operations_cpu_blas.h:27`, que faz bf16 × bf16 → f32 via MKL.

**Falta:**

- Qualquer noção de **escala / zero-point**. Um `int8_t` puro no lugar de `float` não é
  quantização: sem a escala, o valor não representa o peso.
- Tipos inteiros em `containers/matrix/persist_code.h` (só float, double e bf16 viram
  string), então o `checkpoint.h` não sabe emitir int8.
- Um kernel denso de tipos mistos no ARM: `nn/layers/dense/operations_arm/opt.h` faz
  `static_assert` de que peso, bias, entrada e saída têm **o mesmo tipo**.
- Calibração de ativações (para W8A8) e um conversor float → quantizado.

## 10.3 Vantagens — com honestidade

1. **Pesos 4× menores.** Nesta política (3 → 32 → 32 → 1): ~4,7 KB de float32 viram
   ~1,2 KB de int8 mais algumas dezenas de escalas. O ganho absoluto é pequeno aqui, mas
   cresce linearmente com a rede, e é o que viabiliza redes maiores na mesma Flash/RAM.
2. **Liga direto com a troca A/B (doc 09).** Blob 4× menor significa menos tempo de
   transmissão, menos setores do banco 2 para apagar e gravar, e uma janela de troca mais
   curta. Também cabem mais políticas candidatas armazenadas.
3. **Velocidade e energia (W8A8).** Com ativações int8, o kernel pode usar SIMD inteiro
   (SMLAD faz duas multiplicações-acumulações de 16 bits por instrução), que é a base do
   CMSIS-NN. O paper do CMSIS-NN reporta ganhos agregados de 4,6× em throughput e 4,9× em
   eficiência energética, mas não isola int8 × float no M7: **isso precisa ser medido**.
4. **A literatura de RL apoia.** O QuaRL (Krishnan et al.) mostra políticas de PPO, A2C,
   DDPG e DQN quantizadas para 6–8 bits sem perda de retorno, e que o treino com
   quantização simulada (QAT) supera a pós-quantização (PTQ), às vezes até o float.

**Contras a assumir:**

- No M7 com FPU, **W8A32 pode não acelerar nada**: cada peso precisa ser convertido para
  float antes da FMA. O ganho é memória, não tempo.
- Erro de quantização se acumula em **malha fechada**. O `abs_diff` no par de referência
  não basta: a métrica que importa é o retorno da política no ambiente.
- `standardize` (mean/precision) e a saída final são sensíveis; devem continuar em float.

## 10.4 Desenho proposto (incremental)

**Etapa 1 — PTQ W8A32, só no host.**

- Novo `PARAMETER_TYPE` `nn::parameters::Quantized` ao lado de `Plain`, em
  `nn/parameters/parameters.h`: um tensor int8 e uma escala float por canal de saída
  (por linha de `WEIGHTS_SHAPE = [OUTPUT_DIM][INPUT_DIM]`).
- Nova sobrecarga de `evaluate` da camada densa para `Quantized`, genérica primeiro,
  acumulando no tipo `GET<categories::Accumulator>` e aplicando a escala uma vez por
  saída (`acc * escala + bias`), não a cada multiplicação.
- Conversor `Plain → Quantized` com quantização simétrica por linha:
  `escala = max|w| / 127`, `q = round(w / escala)`.
- `persist_code` emitindo os arrays int8 e as escalas.
- `standardize` e `log_std` continuam `Plain` (float).

**Etapa 2 — W8A8 no alvo.**

- Ativações int8 com escala/zero-point calibrados num conjunto de observações coletado
  no treino.
- Kernel via CMSIS-NN `arm_fully_connected_s8`, num novo *device tag* (ex.: `arm::NN`
  em `devices/arm.h`), pelo mesmo *static dispatch* que hoje escolhe o `opt.h`.
- `tanh` por tabela (LUT) em int8.

**Etapa 3 (opcional) — QAT.** Quantização simulada (*fake-quant*) no forward do ator
durante o treino PPO do `example/`.

## 10.5 Roteiro de estudo no RLtools

Caminhos relativos a `rl-tools/include/rl_tools/`.

1. **`numeric_types/policy.h`, `categories.h`, `bf16.h`, `persist_code.h`** — como um
   tipo é escolhido por categoria e como vira string no checkpoint.
   *Pergunta:* como declarar uma `Policy` com parâmetro int8 e acumulador float?
2. **`nn/parameters/parameters.h`** — `Plain` e `Gradient` (que acrescenta gradiente ao
   lado do valor) são o modelo exato para um `Quantized` (que acrescentaria a escala).
   *Pergunta:* quais funções (`malloc`, `copy`, `get`, `persist_code`) um novo
   `PARAMETER_TYPE` precisa implementar?
3. **`nn/capability/capability.h`** — de onde a camada tira o `PARAMETER_TYPE`.
   *Pergunta:* como criar um `Forward` com `Quantized` sem alterar `dense/layer.h`?
4. **`nn/layers/dense/operations_generic.h:95`** — o `evaluate` genérico: acumula no
   tipo da saída e aplica a ativação.
   *Pergunta:* onde entra a escala, e qual tipo acumula?
5. **`nn/layers/dense/operations_cpu_blas.h:27`** — o caso bf16 × bf16 → f32: exemplo
   real de kernel de tipos mistos dentro do RLtools.
6. **`nn/layers/dense/operations_arm/opt.h`** — os `static_assert` de tipo e o laço
   desenrolado.
   *Pergunta:* o que muda no laço para ler int8 e converter para float?
7. **`containers/matrix/persist_code.h:19`** — onde o tipo do elemento vira texto no
   `checkpoint.h`.
8. **`nn/activation_functions.h`** — onde uma `tanh` por LUT entraria.

## 10.6 Experimentos de estudo

Sempre no `host-selftest/` primeiro.

1. **PTQ manual do checkpoint atual.** Quantizar os pesos de `checkpoint.h` por linha,
   desquantizar e rodar o `evaluate` float: mede **só o erro de quantização**, sem
   escrever kernel nenhum. Reportar `abs_diff` médio e máximo.
2. **Malha fechada.** Rodar a política desquantizada no `MyPendulum` (mesmo ambiente do
   treino) e comparar o retorno médio com a política float.
3. **Varredura de bits.** Repetir 1 e 2 com 8, 6 e 4 bits e achar onde o retorno começa
   a cair.
4. Só então implementar `Quantized` + kernel, conferir que bate com o experimento 1, e
   portar para o alvo medindo Flash, RAM e latência.

## 10.7 Métricas

| Métrica | Por quê |
|---|---|
| Tamanho dos pesos / do blob A/B | ganho direto; alimenta o tempo de troca da doc 09 |
| Flash e RAM (`rom_report` / `ram_report`) | custo real no firmware, incluindo as escalas e o kernel novo |
| Latência e jitter do `evaluate` | W8A32 pode ficar igual ou pior; W8A8 deve melhorar |
| `abs_diff` médio e máximo vs. float | erro numérico local |
| Retorno médio em malha fechada | a métrica que decide se a quantização é aceitável |
| Tempo de troca A/B com blob quantizado | conecta as duas linhas da pesquisa |

## 10.8 Referências

- Krishnan et al., *QuaRL: Quantization for Fast and Environmentally Sustainable
  Reinforcement Learning*, TMLR 2022 — <https://arxiv.org/abs/1910.01055>;
  resumo: <https://research.google/blog/quantization-for-fast-and-environmentally-sustainable-reinforcement-learning/>
- Lai et al., *CMSIS-NN: Efficient Neural Network Kernels for Arm Cortex-M CPUs* —
  <https://arxiv.org/abs/1801.06601>
- CMSIS-NN, funções *fully connected* — <https://www.keil.com/pack/doc/cmsis/NN/html/group__FC.html>
- Eschmann et al., *RLtools*, JMLR 25 (2024) — <https://www.jmlr.org/beta/papers/v25/24-0248.html>
