# W8A8 no RLtools — atividades para dois devs em paralelo

> **Trabalho futuro.** O plano operacional atual é o [W8A32](../w8a32/README.md); este documento fica como o próximo passo.

**Pergunta da pesquisa:** quais os impactos de quantizar para W8A8 uma política de RL treinada com
o RLtools, que só trabalha com float?

**Princípio:** a única variável é a quantização. Float e W8A8 rodam no RLtools pelo mesmo caminho
(`rlt::evaluate` → sequential → MLP → densa), no mesmo device (`arm::OPT`) e com o mesmo formato de
laço do kernel float atual (`nn/layers/dense/operations_arm/opt.h`). Os dois passam **pelo mesmo
fluxo de validação**.

**Divisão:**
- **Dev A — quantização:** produz a política W8A8: calibração, emissão do checkpoint, tipo e kernel no RLtools.
- **Dev B — ambiente de validação:** mede o impacto de qualquer política (controle, execução e memória). Começa pela float; quando a W8A8 chega, roda o mesmo fluxo e compara.

**Política:** ator TD3 `td3_s0` ([`app/src/checkpoint.h`](../../app/src/checkpoint.h)), MLP
8→32→32→1 (FAST_TANH, FAST_TANH, TANH) + `td3_sampling` (clamp).

**Fora do escopo:** CMSIS-NN (no máximo como coluna de referência externa), persistência/conversor
em C++ no RLtools, W8A32, kernel com SIMD (`SMLAD`), QAT, troca A/B quantizada, medição por camada e
com cache fria.

Caminhos do RLtools são relativos a `rl-tools/include/rl_tools/` (fork `b32d998`).

## Ambientes

| ID | Ambiente | Para quê |
|---|---|---|
| H1 | host Python: [`quantizacao/ptq/`](../ptq/), `.venv`, pytest, `BalancerEnv`, [`sim/balancer/evaluate.py`](../../sim/balancer/evaluate.py) | Dev A: coleta, calibração, emissão. Dev B: V3/V4 chamando o kernel do RLtools via `CheckpointPolicy` |
| H2 | host C++: [`host-selftest/`](../../host-selftest/) e os testes do kernel, com `DefaultCPU` e `-DHOST_ARM_OPT` | kernel e self-test sem placa |
| Z1 | `native_sim/native/64` com a [`app/`](../../app/) | o firmware compila e acerta |
| Z2 | MiniSTM32H743 a 480 MHz, mesma `app/` | mesmo resultado no M7, ciclos, memória |

## Labels

`dev-a` · `dev-b` · `ambos` · `quantizacao` · `validacao` · `rltools` · `alvo` · `marco`

## Atividades

### #1 Contrato do artefato de política — `ambos` `marco` (S1)
Fixar em `quantizacao/CONTRATO.md` o que o Dev A entrega e o ambiente do Dev B consome.
- [ ] **Artefato de política** = header do checkpoint (`app/src/checkpoint.h` ou `app/src/checkpoint_w8a8.h`) + define que escolhe o kernel (`POLICY_W8A8` → inclui `nn/layers/dense/operations_w8a8.h` em vez do `opt.h`) + header de referência gerado pelo ambiente (`reference.h` / `reference_w8a8.h`)
- [ ] Campos do tipo `QuantizedW8A8`. Weights: `values` int8 `[OUT,IN]`, `multiplier`/`shift` int32 `[OUT]`, `input_zero_point`, `input_inv_scale` (só na 1ª camada), `output_scale` float `[OUT]` (só na última), `lut[256]` int8. Biases: `values` int32 `[OUT]`
- [ ] Estrutura do `checkpoint_w8a8.h`: a mesma do `checkpoint.h`, com `Forward<true, true, QuantizedW8A8>` nas 3 densas e `Policy<float, UseCase<nn_models::mlp::BuffersTag, int8_t>>` no MLP
- [ ] Aritmética: requantização gemmlowp double rounding (a do `arm_nn_requantize` padrão); quantização da entrada `round(x · inv_scale) + Z` com saturação
- [ ] Seeds: calibração 30000+ (Dev A); avaliação 10000+ (Dev B); nunca misturar

**Aceite:** revisado pelos dois. **Bloqueia:** todas.

---

## Dev A — quantização

### #2 Coletor do dataset de calibração — `dev-a` `quantizacao`
`ptq/collect.py`: ~10 mil obs, seeds 30000+, 20 % dos episódios com ruído na ação, usando `weights.forward`.
- [ ] grava `data/dataset.npz`: `obs[N,8]`, `a_float[N,1]`, `pre_l0[N,32]`, `pre_l1[N,32]`, `pre_l2[N,1]`
- [ ] pytest: as pré-ativações reproduzem `a_float`; nenhuma feature constante

**Depende:** #1.

### #3 Calibração e emissor do `checkpoint_w8a8.h` — `dev-a` `quantizacao`
`ptq/w8a8.py`: só parâmetros, sem forward int8.
- [ ] pesos por canal, simétricos, em [−127, 127]; bias int32 com S_x·S_w
- [ ] calibração min/max e P99,9 das pré-ativações; S/Z por tensor; `multiplier`/`shift` por canal (Q31)
- [ ] ativações como no LiteRT/PyTorch (int8 assimétrica por tensor); avaliar simétrica após a `FAST_TANH`, cuja saída é [−1, 1]
- [ ] LUT encadeada, feita com `fast_tanh` nas ocultas (não `np.tanh`)
- [ ] `--emit --calib {minmax,p999}` gera o `app/src/checkpoint_w8a8.h`
- [ ] fake-quant (opcional): V4 preliminar em NumPy, para ter uma ideia antes do kernel
- [ ] pytest: `multiplier`/`shift` reconstroem M com erro < 2⁻³¹·M; erro de desquantizar W ≤ s/2; LUT monotônica

**Depende:** #2.

### #4 Tipo `QuantizedW8A8` no fork — `dev-a` `rltools`
- [ ] `nn/capability/capability.h`: `Forward<DYN, CONST, PARAMETER_TYPE = nn::parameters::Plain>`, com o `CHANGE_PARAMETERS` preservando o tipo
- [ ] `nn/parameters/quantized.h` (novo): `QuantizedW8A8::Specification` com 7 argumentos (a mesma assinatura do `Plain`); `Instance` especializado por `CATEGORY_TAG` com os campos do #1. O membro se chama `values`, então o `evaluate` float não compila com ele por engano
- [ ] um `checkpoint_w8a8.h` mínimo escrito à mão compila no host
- [ ] o build float atual continua PASS

**Depende:** #1.

### #5 `evaluate` W8A8 no fork — `dev-a` `rltools`
`nn/layers/dense/operations_w8a8.h` (novo).
- [ ] dois overloads com o mesmo corpo: `DEVICE&` genérico e `devices::arm::OPT&`, ambos para `LayerForward` com `QuantizedW8A8` (o segundo evita a ambiguidade com o `opt.h`)
- [ ] corpo espelhando o laço do `opt.h` (mesma ordem, desenrolado 4×, sem intrínsecas): acumulação int32 a partir do bias, requantização do #1, LUT
- [ ] fronteiras por tipo (`if constexpr`): entrada float → quantiza; saída float → desquantiza com `output_scale` + ativação float
- [ ] testes C++ (H2): requantize contra casos de referência do gemmlowp/TFLite fixados no teste; quantizar/desquantizar nas bordas; `DefaultCPU` e `arm::OPT` dão o mesmo resultado

**Depende:** #4.

### #6 Entrega da política W8A8 — `dev-a` `quantizacao` `marco` (S2)
- [ ] o `checkpoint_w8a8.h` emitido pelo #3 compila com o kernel do #5 no fluxo do Dev B (`policy_lib.cpp` e `app/` com `POLICY_W8A8`)
- [ ] entregar as duas variantes de calibração (min/max e P99,9) para o Dev B medir

**Depende:** #3, #5, #8.

---

## Dev B — ambiente de validação

### #7 Avaliação de controle, genérica e com a linha de base float — `dev-b` `validacao`
`quantizacao/validacao/controle.py`: recebe um artefato de política e devolve as métricas.
- [ ] V4: `evaluate.evaluate` com `CheckpointPolicy(..., arm_opt=True)` (as mesmas flags do firmware), 100 episódios, seeds 10000–10099: sucesso, retorno, RMS θ, \|x\| final, \|a\| médio
- [ ] V3: guarda as obs desses rollouts e compara a ação do artefato com a do float nas mesmas obs: \|Δa\| médio, máximo, P99
- [ ] saída em JSON + linha na tabela do `quantizacao/RESULTADOS.md`
- [ ] float: rodar e registrar (esperado ≈ 0,88 / 854,5); rodar duas vezes e conferir que o resultado se repete

**Depende:** #1.

### #8 `policy_lib.cpp` e geração de referência para qualquer artefato — `dev-b` `validacao`
- [ ] `sim/balancer/tools/policy_lib.cpp`: com `POLICY_W8A8`, inclui `operations_w8a8.h`; o `CheckpointPolicy` repassa o define
- [ ] `gen_reference`: gera `app/src/reference*.h` com as saídas do artefato no host (`arm_opt=True`), reaproveitando o `write_reference` do `train_td3.py`
- [ ] float: o `reference.h` gerado bate com o atual (mesma run, mesmas seeds)

**Depende:** #1.

### #9 Self-test genérico (V5) — `dev-b` `validacao` `alvo`
- [ ] `app/src/policy.cpp` e `host-selftest/main.cpp` escolhem checkpoint, kernel e referência pelo define do #1; mesmo `rlt::evaluate`, mesmo device
- [ ] float: PASS em H2, Z1 e Z2 (já existe, só passa a usar o fluxo genérico)

**Aceite:** `abs_diff` ≤ 1e-6 contra a referência gerada no #8. **Depende:** #8.

### #10 Desempenho no alvo: ciclos, jitter e memória — `dev-b` `validacao` `alvo`
- [ ] harness: `CONFIG_TIMING_FUNCTIONS`, DWT, IRQs desligadas, N ≥ 1000 execuções quentes, descarte do aquecimento; mediana, mínimo, máximo, P99 e jitter no relatório
- [ ] `app/boards/mini_stm32h743.overlay` com o PLL a 480 MHz (molde `zephyr/boards/st/nucleo_h743zi/nucleo_h743zi.dts`); conferir a revisão do silício; imprimir `sys_clock_hw_cycles_per_sec()`
- [ ] Flash/RAM com `rom_report`/`ram_report`
- [ ] float: coluna completa no `RESULTADOS.md`

**Aceite:** Z2 mostra 480 MHz. Se o overlay não fechar, medir a 240 MHz e reportar em ciclos.
**Depende:** #9.

### #11 Mesmo fluxo na política W8A8 — `dev-b` `validacao` `marco` (S3)
- [ ] rodar o #7 nas duas variantes do #6 e decidir com o Dev A. **Aceite S3:** Δsucesso ≤ 2 p.p. e Δretorno ≤ 2 % contra o float (piso de ruído 1 p.p.; entre 1 e 2 p.p., rodar 300 episódios). **Plano B:** última camada em float
- [ ] com a variante escolhida: #8 (referência), #9 (self-test em H2, Z1 e Z2) e #10 (ciclos, jitter e memória)

**Depende:** #6, #7, #8, #9, #10.

---

### #12 Tabela de impactos — `ambos` `marco` (S4)
- [ ] `RESULTADOS.md`: float × W8A8 em controle (#7), latência/jitter (#10) e memória (#10), com o método (clock, N, descarte, seeds, flags)

**Depende:** #11.

## Ordem

```
Dev A: #1 ─ #2 ─ #3 ─┐
            #4 ─ #5 ─┴─ #6(S2) ──────────────┐
Dev B: #1 ─ #7 ─ #8 ─ #9 ─ #10 (tudo em float) ─┴─ #11(S3) ─ #12(S4)
```
Até a S2, o Dev B valida o fluxo inteiro com a política float. Depois da S2, o mesmo fluxo roda na
W8A8.


## Trabalho futuro

- **W8A8 dinâmico** (o *dynamic range* do LiteRT e o *dynamic PTQ* do PyTorch): pesos int8 estáticos,
  como no W8A32, e ativações quantizadas em tempo de execução pela faixa de cada entrada; a conta é em
  int8 e a saída volta para float. Fica entre o W8A32 e o W8A8 e dispensa a calibração das ativações
  (#2 e o S/Z do #3). No M7 sem SIMD o ganho de latência é duvidoso: cada inferência paga o máximo e
  a quantização da entrada de cada camada.
