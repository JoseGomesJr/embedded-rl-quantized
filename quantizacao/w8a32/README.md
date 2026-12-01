# W8A32 no RLtools — atividades para dois devs em paralelo

**Pergunta da pesquisa:** quais os impactos de quantizar uma política de RL treinada com o RLtools,
que só trabalha com float? Esta etapa quantiza **os pesos** para int8 (W8A32). Ativações em int8
(W8A8) são o [próximo passo](../w8a8/README.md).

**Princípio:** a única variável é a quantização. Float e W8A32 rodam no RLtools pelo mesmo caminho
(`rlt::evaluate` → sequential → MLP → densa), no mesmo device (`arm::OPT`) e com o mesmo formato de
laço do kernel float atual (`nn/layers/dense/operations_arm/opt.h`). Os dois passam pelo mesmo fluxo
de validação.

**Divisão:**
- **Dev A — quantização:** quantiza os pesos, emite os checkpoints e implementa o tipo e o kernel W8A32 no RLtools.
- **Dev B — ambiente de validação:** mede o impacto de qualquer política (controle, execução e memória). Começa pela float; depois roda o mesmo fluxo nas políticas do Dev A.

**Como cada tarefa foi feita (teoria e implementação):** [`IMPLEMENTACAO.md`](IMPLEMENTACAO.md).

**Política:** ator TD3 `td3_s1_40k` (até 28/11/2026, `td3_s0`; [`app/src/checkpoint.h`](../../app/src/checkpoint.h)), MLP
8→32→32→1 (FAST_TANH, FAST_TANH, TANH) + `td3_sampling` (clamp). 1312 pesos e 65 bias.

**Esquema W8A32:** por linha (canal de saída), simétrico,
$s_r = \max_c |W_{rc}| / 127$, $q_{rc} = \mathrm{round}(W_{rc}/s_r) \in [-127, 127]$,
$y_r = \mathrm{act}\big(s_r \sum_c q_{rc} x_c + b_r\big)$. O bias continua float.

**Fora do escopo:** W8A8, CMSIS-NN, persistência/conversor em C++ no RLtools, kernel com SIMD, QAT,
troca A/B quantizada, medição por camada e com cache fria.

Caminhos do RLtools são relativos a `rl-tools/include/rl_tools/` (fork `b32d998`).

## Ambientes

| ID | Ambiente | Para quê |
|---|---|---|
| H1 | host Python: [`quantizacao/ptq/`](../ptq/), `.venv`, pytest, `BalancerEnv`, [`sim/balancer/evaluate.py`](../../sim/balancer/evaluate.py) | Dev A: quantização e emissão. Dev B: V3/V4 chamando o RLtools via `CheckpointPolicy` |
| H2 | host C++: [`host-selftest/`](../../host-selftest/) e os testes do kernel, com `DefaultCPU` e `-DHOST_ARM_OPT` | kernel e self-test sem placa |
| Z1 | `native_sim/native/64` com a [`app/`](../../app/) | o firmware compila e acerta |
| Z2 | MiniSTM32H743 a 480 MHz ou ESP32-S3 DevKitC-1U a 240 MHz, mesma `app/` | mesmo resultado na placa, ciclos, memória |

## Labels

`dev-a` · `dev-b` · `ambos` · `quantizacao` · `validacao` · `rltools` · `alvo` · `marco`

## Atividades

### #1 Contrato do artefato de política — `dev-a` `marco` (S1)
Definido em [`CONTRATO.md`](../CONTRATO.md) e encaminhado ao Dev B.
- [x] **Artefato de política** = diretório `quantizacao/artefatos/<id>/` com `checkpoint.h`, `artefato.json` (manifesto, com o define do kernel) e `reference.h` (gerado pelo Dev B). Ids: `float`, `deq_b8_{row,tensor}` e `w8a32_b8_row`
- [x] Campos do tipo `QuantizedW8A32`: Weights `values` int8 `[OUT,IN]` + `scales` float `[OUT]`; Biases iguais ao `Plain` (`parameters` float)
- [x] Estrutura do `checkpoint.h` W8A32: a mesma da origem; muda só o bloco `weights` das 3 densas e todas as `capability::Forward<true, true>` → `Forward<true, true, nn::parameters::QuantizedW8A32>`
- [x] Esquema de quantização, referência, consumo pelo ambiente, critérios e formato dos resultados
- [x] Seeds: avaliação 10000+, referência 20000

**Aceite:** o Dev B confirma que consegue consumir os artefatos no #6/#7. **Bloqueia:** todas.

---

## Dev A — quantização

### #2 Quantizador e emissor — `dev-a` `quantizacao` `marco` (S2a)
`ptq/w8a32.py`, sobre o `load_checkpoint` do `ptq/weights.py`.
- [x] quantização por linha e por tensor, em int8 (q em [−127, 127])
- [x] `--emit-deq`: gera os artefatos `deq_b8_{row,tensor}` (o `checkpoint.h` com W = s·q) e o artefato `float` (cópia da origem), cada um com o seu `artefato.json`
- [x] `--emit`: gera o artefato `w8a32_b8_row` por transformação de texto do `checkpoint.h` ([contrato §4](../CONTRATO.md#4-formato-do-checkpointh))
- [x] pytest:
  - \|W − s·q\| ≤ s/2 em todo elemento;
  - o `_deq.h` relido com `load_checkpoint` devolve s·q;
  - `weights.forward` no `_deq.h` difere do float só pelo erro de quantização;
  - o `checkpoint.h` do `w8a32_b8_row` relido devolve os mesmos q e s
- [x] refinamento `gptq_bc` (GPTQ + bias correction, [contrato §5](../CONTRATO.md#5-esquema-de-quantização)), calibrado nas seeds 30000–30009: artefatos `deq_b8_row_gptq` e `w8a32_b8_row_gptq`; o método `max` continua como linha de base
- [x] pytest do refinamento: o GPTQ + BC erra menos na saída de cada camada que o `max`; a bias correction zera o erro médio nas entradas de calibração

**Depende:** #1. **Desbloqueia:** #8 (as variantes `_deq` já são avaliáveis), #9.

### #3 Tipo `QuantizedW8A32` no fork — `dev-a` `rltools`
- [x] `nn/capability/capability.h`: `Forward<DYN, CONST, PARAMETER_TYPE = nn::parameters::Plain>`, com o `CHANGE_PARAMETERS` preservando o tipo
- [x] `nn/parameters/quantized_w8a32.h` (novo): `Specification` = alias do `Plain::Specification`; `Instance` = `Plain::Instance` para Biases e struct `{values int8, scales float}` para Weights
- [x] o `checkpoint.h` do `w8a32_b8_row` (#2) compila no host (`DefaultCPU` e `-DHOST_ARM_OPT`) e no Zephyr (Z1), com `RL_TOOLS_DISABLE_DYNAMIC_MEMORY_ALLOCATIONS`
- [x] o build float atual continua PASS

**Depende:** #1 (#2 para o header real; antes disso, um trecho escrito à mão).

### #4 `evaluate` W8A32 no fork — `dev-a` `rltools`
`nn/layers/dense/operations_w8a32.h` (novo).
- [x] dois overloads com o mesmo corpo: `DEVICE&` genérico e `devices::arm::OPT&`, ambos para `LayerForward` com `QuantizedW8A32`
- [x] corpo = laço do `opt.h` (mesma ordem, desenrolado 4×, sem intrínsecas) com `acc += (float)q · x`, depois `acc = acc · scale[r] + bias[r]` e a mesma ativação
- [x] **oráculo (H2):** `rlt::evaluate` de cada `w8a32_*` contra o `opt.h` no `deq` do mesmo método (`w8a32_b8_row` × `deq_b8_row`, `w8a32_b8_row_gptq` × `deq_b8_row_gptq`), max \|Δ\| ≤ 1e-5, com `DefaultCPU` e com `-DHOST_ARM_OPT -ffast-math`, nas obs do `reference.h` e em 1000 obs aleatórias

**Depende:** #3.

### #5 Entrega da política W8A32 — `dev-a` `quantizacao` `marco` (S2)
- [x] o artefato `w8a32_b8_row` + o kernel compilam no fluxo do Dev B (`policy_lib.cpp` e `app/` com `POLICY_W8A32`)

**Depende:** #2, #4, #7.

---

## Dev B — ambiente de validação

### #6 Avaliação de controle, genérica, com a linha de base float — `dev-b` `validacao`
`quantizacao/validacao/controle.py`: recebe um artefato de política e devolve as métricas.
- [x] V4: `evaluate.evaluate` com `CheckpointPolicy(..., arm_opt=True)` (as mesmas flags do firmware), 100 episódios, seeds 10000–10099: sucesso, retorno, RMS θ, \|x\| final, \|a\| médio
- [x] V3: guarda as obs desses rollouts e compara a ação do artefato com a do float nas mesmas obs: \|Δa\| médio, máximo, P99
- [x] saída em JSON + linha na tabela do `quantizacao/RESULTADOS.md`
- [x] float: rodar e registrar (esperado ≈ 0,98 / 945,9); rodar duas vezes e conferir que o resultado se repete

**Depende:** #1.

### #7 `policy_lib.cpp` e referência para qualquer artefato — `dev-b` `validacao`
- [x] `sim/balancer/tools/policy_lib.cpp`: com `POLICY_W8A32`, inclui `operations_w8a32.h`; o `CheckpointPolicy` repassa o define
- [x] `gen_reference`: gera o `reference.h` dentro do diretório do artefato ([contrato §6](../CONTRATO.md#6-referência-referenceh-dev-b)), reaproveitando o `write_reference` do `train_td3.py`
- [x] float: o `reference.h` gerado bate com o atual (`app/src/reference.h`)

**Depende:** #1.

### #8 Impacto no controle do W8A32 — `dev-b` `validacao` `marco` (S3)
Feito sobre as variantes `_deq` do #2: é exato e não depende do kernel.
- [x] #6 nos 3 artefatos `deq_b8_{row,tensor}` e `deq_b8_row_gptq`
- [x] tabela no `RESULTADOS.md`: o impacto de cada variante, e o que o `gptq_bc` muda em relação ao `max`

**Aceite S3:** `deq_b8_row` com Δsucesso ≤ 2 p.p. e Δretorno ≤ 2 % contra o float (piso de
ruído 1 p.p.; entre 1 e 2 p.p., rodar 300 episódios). **Depende:** #2, #6.

### #9 Self-test genérico (V5) — `dev-b` `validacao` `alvo`
- [x] `app/src/policy.cpp` e `host-selftest/main.cpp` escolhem o artefato pelo diretório (`POLICY_ARTIFACT`, [contrato §7](../CONTRATO.md#7-como-o-ambiente-consome-um-artefato)); mesmo `rlt::evaluate`, mesmo device
- [x] float: PASS em H2, Z1 e Z2 (Z2: ESP32-S3; STM32 ainda não rodada)

**Aceite:** média de \|Δ\| < 1e-5 contra a referência do #7. **Depende:** #7.

### #10 Desempenho no alvo: ciclos, jitter e memória — `dev-b` `validacao` `alvo`
Escolha a placa do Z2 e siga os requisitos dela; os comuns valem para as duas.

**Se STM32 (MiniSTM32H743):**
- [ ] harness: `CONFIG_TIMING_FUNCTIONS`, DWT, IRQs desligadas, N ≥ 1000 execuções quentes, descarte do aquecimento; mediana, mínimo, máximo, P99 e jitter no relatório
- [ ] `app/boards/mini_stm32h743.overlay` com o PLL a 480 MHz (molde `zephyr/boards/st/nucleo_h743zi/nucleo_h743zi.dts`); conferir a revisão do silício; imprimir `sys_clock_hw_cycles_per_sec()`

**Se ESP32-S3 (DevKitC-1U):**
- [x] harness: `CONFIG_TIMING_FUNCTIONS`, CCOUNT, IRQs desligadas, N ≥ 1000 execuções quentes, descarte do aquecimento; mediana, mínimo, máximo, P99 e jitter no relatório
- [x] clock a 240 MHz (padrão da placa, sem overlay de PLL); conferir a revisão do silício; imprimir `sys_clock_hw_cycles_per_sec()`
- [x] `CONFIG_FPU` ligado só para esta placa; repetir o self-test do #9 antes de medir

**Comuns:**
- [x] Flash/RAM com `rom_report`/`ram_report`, isolando os símbolos da política
- [x] float: coluna completa no `RESULTADOS.md`
- [x] na leitura, considerar que em modelo pequeno o kernel pesa pouco no total (TFLite Micro, David et al., MLSys 2021, §5.2: CMSIS-NN dá > 4× num modelo de visão e só 25 % no Hotword); como no TFLM, reportar ciclos sem a inicialização

**Aceite:** se STM32, Z2 mostra 480 MHz; se o overlay não fechar, medir a 240 MHz e reportar em ciclos.
Se ESP32-S3, Z2 mostra 240 MHz. **Depende:** #9.

### #11 Mesmo fluxo na política W8A32 — `dev-b` `validacao`
- [x] #6 com o kernel real (`w8a32_b8_row` e `w8a32_b8_row_gptq`): mesma taxa de sucesso do `deq` do mesmo método e retorno dentro de 0,5 %
- [x] #7 (referência), #9 (self-test em H2, Z1 e Z2) e #10 (ciclos, jitter e memória) (Z2: ESP32-S3)

**Depende:** #5, #8, #9, #10.

---

### #12 Tabela de impactos — `ambos` `marco` (S4)
- [x] `RESULTADOS.md`: float × W8A32 em controle (#8, #11), latência/jitter (#10, #11) e memória (#10, #11), com o método (clock, N, descarte, seeds, flags)

**Depende:** #11.

## Ordem

```
Dev A: #1 ─ #2(S2a) ─ #3 ─ #4 ─ #5(S2) ─────────────┐
Dev B: #1 ─ #6 ─ #7 ─ #8(S3, com o _deq do #2) ─ #9 ─ #10 ─┴─ #11 ─ #12(S4)
```
O Dev B valida o fluxo em float e, assim que o #2 sai, já mede o impacto no controle com os
`_deq`. O kernel (#4) entra para execução e memória.

## Trabalho futuro

W8A8 (pesos e ativações int8): ver o [plano W8A8](../w8a8/README.md) e a
[avaliação de esforço](../w8a8/ESFORCO.md). Reaproveita daqui:
- a capability com `PARAMETER_TYPE`;
- o padrão de tipo por categoria;
- os dois overloads;
- o emissor por transformação de texto;
- todo o ambiente de validação do Dev B.

