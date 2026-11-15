# Atividades, fase 1: W8A32 e W8A8 com CMSIS-NN (dois desenvolvedores)

Divisão da fase 1 do [plano de quantização](README.md) entre dois desenvolvedores. A fase 1
termina no checkpoint **CK** (W8A8 com CMSIS-NN na placa). A fase 2, o kernel W8A8 próprio, é de
um desenvolvedor só e está em [ATIVIDADES-KERNEL-PROPRIO.md](ATIVIDADES-KERNEL-PROPRIO.md).

- **Dev A — W8A32.** É dono da infraestrutura comum no RLtools: o tipo `Quantized`, a
  capability, a persistência e o conversor.
- **Dev B — W8A8.** Começa pelo que não depende dessa infraestrutura (dados, calibração, PTQ
  inteira, medição no alvo) e depois estende o tipo do Dev A.

Cada atividade tem objetivo, passos, arquivos, critério de "pronto" e armadilhas conhecidas. Os
testes V0–V6 estão no [README §5](README.md#5-testes-de-validação). A ordem é dada pelas
dependências e pelos pontos de sincronização (S1–S4). O prazo de 09/12/2026, com um
desenvolvedor só, segue o [corte abaixo](#escopo-até-09122026-corte).

## Escopo até 09/12/2026 (corte)

Registrado em 13/11/2026 e revisto no mesmo dia: **o W8A8 na placa é a entrega obrigatória**,
porque sem ele o projeto não se justifica. A fase 1 completa custa ~37–56 h e foi escrita para dois
desenvolvedores. O tempo disponível até 09/12 é de ~26–47 h (um desenvolvedor só, 4 fins de semana
e trabalho esporádico nos dias úteis, com ajuda do Claude Code). O corte abaixo põe o W8A8 na
placa pelo caminho mais curto (~21–33 h) e deixa o W8A32 e a integração no RLtools para depois.

**Caminho do W8A8 (obrigatório):**

| Atividade | O que entra no corte | Horas |
|---|---|---|
| Pré-requisito | Build Zephyr do TD3 atual e self-test PASS na placa | 2–4 |
| C3 | Contrato e formato do `dataset.npz` (C1/C2 viram leitura sob demanda) | 1 |
| A1 (parcial) | Só o `ptq/weights.py` e o forward float em NumPy que reproduz o `reference.h`. É a base da B1/B2 | 1–2 |
| B1 | Coletor, igual ao plano | 1–2 |
| B2 | W8A8 bit-exato em NumPy, V4 em malha fechada, decisão **S3**. O mesmo script roda o W8A32 (só pesos quantizados) como ablação, quase de graça, e **emite `app/src/checkpoint_w8a8.h`** (pesos int8, bias int32, M0/shift, LUT de tanh) e os vetores V0 | 6–9 |
| B3 | Overlay de 480 MHz, harness de ciclos com DWT, float medido | 3–5 |
| CK (reduzido) | CMSIS-NN chamado direto da app, ver abaixo | 6–9 |
| S4 | Tabela float × W8A8 (CMSIS-NN) no `RESULTADOS.md` | 1–2 |

**CK reduzido:**
- o passo 4 vira uma chamada direta da app a `arm_fully_connected_per_channel_s8`, lendo o
  `checkpoint_w8a8.h` da B2, sem o overload do `evaluate` no RLtools;
- o passo 5 compara bit a bit com o NumPy da **B2**, porque o B5 não existe;
- os passos 1–3 e 6 ficam iguais.

**Feito em 13/11 (A1 parcial):** `ptq/weights.py` lê o `app/src/checkpoint.h` e faz o forward
float em NumPy; `ptq/test_weights.py` tem 3 testes, todos passando
(`.venv/bin/python -m pytest quantizacao/ptq`).
- Contra o `reference.h`: |Δ| médio 5,6e-7, máximo 2,0e-6.
- Contra o `.so` do fork: |Δ| médio 5,1e-7, máximo 1,4e-6 nos 32 pares.
- V4 float, 100 episódios, seeds 10000+: NumPy 0,88 / 854,5; fork 0,87 / 853,6. É o **piso de
  ruído** da S3: 1 p.p. de sucesso (um episódio) e 0,11 % de retorno vêm só da ordem das somas em
  float. Então, dos 2 p.p. da S3, metade pode ser ruído. Se a B2 cair entre 1 e 2 p.p., rodar
  mais episódios (300+) antes de decidir.

**Fora (depois de 09/12), em ordem de prioridade:**
1. Integrar o W8A8 no RLtools: A2, A4 (conversor em C++), B4 e B5, para que o caminho
   `rlt::evaluate` e a troca A/B usem o tipo `Quantized`. É o que liga o resultado à tese
   "RLtools no Zephyr". Até lá, o W8A8 roda na app, fora do RLtools.
2. W8A32 na placa (A3 e A5). O valor dele no NumPy já sai como ablação da B2.
3. A [fase 2](ATIVIDADES-KERNEL-PROPRIO.md), o kernel próprio.

**Cronograma:**

| Período | Entrega |
|---|---|
| 14–15/11 | Build e self-test PASS na placa; C3; A1 parcial; B1 |
| 16–20/11 (dias úteis) | B2: calibração e W8A8 bit-exato em NumPy |
| 21–22/11 | B2: V4 em malha fechada e decisão **S3**; emissão do `checkpoint_w8a8.h` e do V0 |
| 23–27/11 (dias úteis) | CK passos 1–3 (west, Kconfig) e passo 5 no host (CMSIS-NN em x86 contra a B2) |
| 28–29/11 | B3: overlay de 480 MHz e ciclos do float; CK passo 4 na placa (V5) |
| 30/11–04/12 (dias úteis) | CK passo 6: V6 por camada e da rede inteira |
| 05–06/12 | Tabela do **S4**; folga para o que atrasou |
| 07–09/12 | Folga; se sobrar tempo, começar o item 1 do "Fora" |

**Regras do corte:**
- **Bloqueio crítico:** se o build e o self-test na placa não fecharem até 15/11, o B3 e o CK
  atrasam junto. Ele vem antes de qualquer outra atividade.
- **Se a S3 falhar** (Δsucesso > 2 p.p. ou Δretorno > 2 % em 8 bits): tentar primeiro a última
  camada em float e a calibração por percentil, no mesmo script da B2. Não passar para o CK sem
  a S3 aprovada, porque medir ciclos de uma política que não controla o robô não serve à tese.
- **Se sobrarem só ~4 h por fim de semana:** manter o CK e cortar o V6 por camada. Medir só a
  rede inteira, float × W8A8.
- **Não cortar o W8A8.** Se algo precisar ceder, cede a ablação W8A32 ou a medição por camada.

## Convenções

| Item | Regra |
|---|---|
| Código Python | `quantizacao/ptq/`, importando o `BalancerEnv` de `sim/balancer/` |
| Dados gerados | `quantizacao/data/` (no `.gitignore`; o que for referência entra versionado como `.h`) |
| Ferramentas C++ do projeto | `quantizacao/tools/` |
| Código no RLtools | branch `quantized` no fork `JoseGomesJr/rl-tools`, um PR por atividade |
| Dono dos arquivos | `nn/parameters/quantized/` e a capability são do Dev A; mudanças do Dev B entram por PR revisado pelo Dev A |
| Política | sempre `app/src/checkpoint.h` (`td3_s0`); se a política mudar, todos os V0 são regerados |
| Seeds | coleta de dados: 30000+; avaliação: 10000–10099 (as mesmas do `evaluate.py`), nunca misturar |

---

## Fase comum

### C1 — Estudo, Dev A (RLtools por dentro)

**Objetivo:** entender o caminho que um parâmetro percorre, do tipo até o `checkpoint.h`.

**Passos:**
1. Ler `nn/parameters/parameters.h` e `operations_generic.h`: `Plain`, `Gradient` e como o
   `Gradient` estende o `Plain` por herança.
2. Ler `nn/capability/capability.h`: por que `Forward` fixa `Plain` e como `CHANGE_PARAMETERS` é usado.
3. Seguir `CHANGE_CAPABILITY` em `nn_models/sequential/model.h:270` → `nn_models/mlp/network.h`
   → `nn/layers/dense/layer.h` (as três densas recebem a mesma capability).
4. Ler o `evaluate` em `nn/layers/dense/operations_generic.h:93-110` e a ponte Tensor → Matrix
   (`:361-372`): entender por que o overload é encontrado por ADL.
5. Ler `nn/layers/dense/persist_code.h`, `nn/parameters/persist_code.h` e
   `containers/tensor/persist_code.h`: de onde sai cada linha do `checkpoint.h`.
6. Ler o export em `rl/loop/steps/checkpoint/operations_cpu.h:118-180`.
7. Rodar o `rl-tools/tests/src/nn/arm.cpp` no host para ter o build de testes funcionando.

**Pronto quando:** houver notas respondendo:
- Quais funções um `PARAMETER_TYPE` precisa implementar?
- Onde o tipo do elemento vira texto no checkpoint?
- Por que o `evaluate` genérico aceitaria um peso int8 sem reclamar?

### C2 — Estudo, Dev B (aritmética inteira)

**Objetivo:** dominar a matemática do W8A8 e o que o CMSIS-NN faz no M7.

**Passos:**
1. Jacob et al. 2018, §2–3: $r = S(q-Z)$, a expansão do produto, por que o bias é int32 com
   $S_x S_w$, e $M = M_0 \cdot 2^{-n}$.
2. Especificação int8 do LiteRT: regras de `FULLY_CONNECTED` e de `TANH` (saída $1/128$, $Z=0$).
3. CMSIS-NN: `arm_nn_requantize` e `doubling_high_mult` em `arm_nnsupportfunctions.h`;
   `arm_nn_vec_mat_mult_t_s8.c` no caminho `ARM_MATH_DSP` (como entra o offset da entrada com
   `SXTAB16`, duas linhas de saída por vez).
4. QuaRL, apêndice A: como eles avaliam a política quantizada (retorno e KL das ações).
5. Conferir no Zephyr do workspace a versão do `cmsis-nn` (`zephyr/west.yml`) e se ela tem
   `arm_fully_connected_per_channel_s8`.

**Pronto quando:** houver notas respondendo:
- Como calcular $M_0$ e o shift a partir de $S_x$, $S_w$ e $S_y$?
- O que acontece com o zero-point da entrada no laço do M7?
- A versão do CMSIS-NN do Zephyr tem o FC por canal?

### C3 — Contrato de dados (ambos)

**Objetivo:** fixar os formatos que as duas vertentes trocam, para que validem contra os mesmos
arquivos.

**Passos:**
1. Definir o `dataset.npz`:
   - `obs [N,8]` float32;
   - `a_float [N,1]`, a saída da política float;
   - `pre_l0 [N,32]`, `pre_l1 [N,32]` e `pre_l2 [N,1]`, as pré-ativações de cada camada;
   - `seed [N]` e `step [N]`.
2. Definir o V0 de cada esquema:
   - um `.npz` com as saídas esperadas (para W8A8, também os int8 intermediários de cada camada);
   - um `.h` gerado com um subconjunto (os 32 pares do `reference.h` mais 256 observações do
     dataset) para os testes em C++ e o self-test.
3. Definir a convenção de arredondamento do W8A32 (`round` half-to-even do NumPy contra o
   `std::round` do C++: escolher um e usar nos dois lados).
4. Escrever tudo em `quantizacao/CONTRATO.md`.

**Pronto quando:** existir o `CONTRATO.md` revisado pelos dois → **S1**.

---

## Vertente A — W8A32

### A1 — PTQ simulada W8A32 e decisão de bits

**Objetivo:** saber, antes de qualquer C++, se 8 bits preservam o retorno em malha fechada, e
gerar o V0 do W8A32.

**Passos:**
1. `ptq/weights.py`:
   - extrair os arrays `memory[]` do `app/src/checkpoint.h` (hexfloat → `float.fromhex`), na
     ordem camada 0 pesos/bias, camada 1, camada 2;
   - reformatar para `[OUT, IN]`;
   - o forward float em NumPy (FAST_TANH = Padé do `math/operations_generic.h:246-251`, tanh
     na saída, `clamp` da `td3_sampling`) tem de reproduzir os 32 pares do
     `app/src/reference.h`. **Este é o teste que prova que a leitura está certa.**
2. `ptq/w8a32.py`:
   - quantizar por linha ($s_r = \max|W_r|/(2^{b-1}-1)$) para $b \in \{8, 6, 4\}$;
   - forward com pesos desquantizados;
   - também por tensor, para comparação.
3. V3: |Δa| médio, máximo e P99 contra `a_float` no `dataset.npz` do B1.
4. V4:
   - envolver o forward numa classe com `reset()` e `__call__(obs)` (a mesma interface do
     controlador TD3 em `sim/balancer/evaluate.py:43-67`);
   - chamar `evaluate.evaluate(ctrl, 100, seed0=10_000)`;
   - tabela bits × granularidade × (sucesso, retorno, RMS θ, |x| final).
5. Gerar o V0 do W8A32 (`.npz` e `.h`) com 8 bits por linha.

**Arquivos:** `quantizacao/ptq/{weights,w8a32}.py`, `quantizacao/data/v0_w8a32.{npz,h}`, tabela no `quantizacao/RESULTADOS.md`.

**Pronto quando:** o forward float bate com o `reference.h` (|Δ| médio < 1e-6 e máximo < 5e-6; o
próprio C++ do fork tem máximo de 2,3e-6 contra essa referência, que vem do pip) e as tabelas V3/V4
estão preenchidas → contribui para **S3**.

**Armadilhas:**
- O FAST_TANH não é `np.tanh`: usar `np.tanh` faz o "float" já divergir do firmware.
- A última camada tem uma linha só: a escala por linha vira escala por tensor ali.

### A2 — Tipo `Quantized` e capability `QuantizedForward`

**Objetivo:** um ator com pesos int8 que compila, aloca e recebe a cópia quantizada do ator float.

**Passos:**
1. `nn/parameters/quantized/parameters.h`:
   - `struct Quantized` com `Specification` de 7 argumentos (mesma assinatura do `Plain`,
     porque `dense/layer.h:96,101` a instancia assim);
   - `Instance` como *class template* (não alias), especializada por `CATEGORY_TAG`;
   - **Weights:** `values` (Tensor int8, `SHAPE` do peso) e `scales` (Tensor float, `[OUTPUT_DIM]`);
   - **Biases:** herda `Plain::Instance` (continua `parameters`, float).
2. O membro int8 se chama `values`, **não** `parameters`: assim o `evaluate` float genérico
   não compila com ele por engano.
3. `nn/parameters/quantized/operations_generic.h`:
   - `malloc` e `free`;
   - `copy(const Plain::Instance<S>&, Quantized::Instance<T>&)`: absmax por linha, `round` e
     saturação em [−127, 127], com o arredondamento do C3.
4. Capability `QuantizedForward<DYNAMIC_ALLOCATION, CONST>` com `TAG = LayerCapability::Forward`,
   `PARAMETER_TYPE = Quantized`, `BATCH_SIZE`, `CHANGE_PARAMETERS`.
5. Teste mínimo no host:
   - `using Q = policy::TYPE::CHANGE_CAPABILITY<QuantizedForward<false, false>>`;
   - `malloc` e `copy(policy::module → Q)`;
   - os `values`/`scales` resultantes são iguais aos da `ptq/w8a32.py`, comparados contra o V0.

**Arquivos:** `rl-tools/include/rl_tools/nn/parameters/quantized/{parameters,operations_generic}.h`, capability (header novo ou `nn/capability/capability.h`).

**Pronto quando:** o ator `Q` compila no host com `DefaultCPU` e o `copy` produz os mesmos int8
e escalas do V0 (bit a bit).

**Armadilhas:**
- `Instance` como alias impede a dedução de template nos overloads.
- O `copy` da camada densa (`dense/operations_generic.h:234-239`) checa só as dimensões; os
  tipos são problema do `copy` de parâmetros.

### A3 — `evaluate` W8A32

**Objetivo:** o forward quantizado em C++, igual ao V0.

**Passos:**
1. `nn/layers/dense/operations_quantized_generic.h`: overload de `evaluate` para
   `LayerForward<dense::Specification<CONFIG, QuantizedForward<…>, INPUT_SHAPE>>`, recebendo `Matrix`
   (a ponte Tensor → Matrix já existe).
2. Por linha: `acc = Σ (float)values[r][c] · x[c]`, depois `y = acc · scales[r] + bias[r]`, depois
   a ativação (`activation<…>` existente).
3. Dois acumuladores independentes no laço interno, se não mudar o resultado além do contrato.
   Se mudar, ficar com um e anotar.
4. GTest em `rl-tools/tests/src/nn/layers/dense/quantized.cpp`, no padrão de
   `tests/src/nn/arm.cpp`: o mesmo ator avaliado com `DefaultCPU` e com `devices::arm::OPT`
   (sem incluir `opt.h`), comparado com o `.h` do V0.

**Pronto quando:** **V1** passa (|Δ| ≤ 1e-6) com os dois devices.

**Armadilhas:**
- Se `opt.h` for incluído no mesmo TU, o overload fica ambíguo para `arm::OPT`. Isso é esperado
  e documentado; o teste não deve incluí-lo.

### A4 — Persistência int8 e conversor

**Objetivo:** gerar um `checkpoint_q.h` que compila no firmware sem RLtools de treino.

**Passos:**
1. `containers/matrix/persist_code.h:16-24`: aceitar `signed char` e devolver `"signed char"` (ou `"int8_t"`).
2. `containers/tensor/persist_code.h:49`: escrever inteiros como `(int)value`, sem sufixo `f`.
3. `nn/parameters/quantized/persist_code.h`:
   - `get_type_string(Quantized)`;
   - `save_code_split` emitindo `values_memory` (int8), `scales_memory` (float),
     `PARAMETER_SPEC = Quantized::Specification<…, true, true>` e um objeto chamado
     `parameters`, que é o nome que `dense/persist_code.h:51` referencia;
   - o `#include` do header novo no código gerado.
4. `to_string(QuantizedForward)` no persist da capability.
5. `quantizacao/tools/quantize_checkpoint.cpp`:
   - inclui `app/src/checkpoint.h` e faz `CHANGE_CAPABILITY<QuantizedForward<true, false>>`;
   - `copy`, depois `save_code(…, "policy")`, gerando `checkpoint_q.h`;
   - aplica o mesmo `fix_checkpoint` do `train_td3.py` se o bug da `td3_sampling` reaparecer.
6. V2: compilar um teste que inclui o `checkpoint_q.h` gerado e rodar o mesmo V1.

**Pronto quando:** **V2** passa e o `checkpoint_q.h` sai com tensores `CONST` (exigência do
`RL_TOOLS_DISABLE_DYNAMIC_MEMORY_ALLOCATIONS` do firmware) → **S2**.

**Armadilhas:**
- `save_code_split` recebe referências não-const, então o conversor precisa de um modelo
  mutável, não do `constexpr` do checkpoint.

### A5 — Integração na app e medição

**Objetivo:** o W8A32 rodando na placa, com números contra o float.

**Passos:**
1. `app/src/policy.cpp`:
   - trocar `dense/operations_arm/opt.h` por `operations_quantized_generic.h`;
   - incluir `checkpoint_q.h`;
   - o self-test passa a comparar contra o `.h` do V0 W8A32.
2. Atualizar o `host-selftest/main.cpp` do mesmo jeito: ele precisa continuar incluindo os
   arquivos da `app/`.
3. **V5:** self-test em `native_sim` e na placa.
4. **V6:** `rom_report`/`ram_report` e ciclos com o harness do B3, contra o float medido pelo B3.
5. Registrar no `RESULTADOS.md`.

**Pronto quando:** V5 passa na placa e a coluna W8A32 do V6 está preenchida.

---

## Vertente B — W8A8

### B1 — Coletor de dados

**Objetivo:** o `dataset.npz` do contrato, usado pelas duas vertentes.

**Passos:**
1. `ptq/collect.py`:
   - roda a política float (forward NumPy do A1; até ele existir, o `.so` de
     `sim/balancer/tools/policy_lib.cpp`) no `BalancerEnv` randomizado e com perturbações;
   - seeds 30000+, até ~10 mil observações.
2. Gravar `obs`, `a_float` e as pré-ativações de cada camada.
3. Incluir uma fração de episódios com ruído de exploração na ação, para cobrir estados fora da
   trajetória ótima. A política quantizada vai visitá-los.

**Pronto quando:** existir o `dataset.npz` no formato do C3, com histograma por feature
conferido (nenhuma observação constante, faixas coerentes com `interface.py`).

### B2 — PTQ simulada W8A8 inteira e calibração

**Objetivo:** o W8A8 bit-exato em NumPy, para saber se funciona e para servir de V0.

**Passos:**
1. Pesos: por canal, simétricos, $[-127, 127]$, reaproveitando o `weights.py` do A1.
2. Calibração das pré-ativações (`pre_l0`, `pre_l1`, `pre_l2`) e da entrada (`obs`), com dois
   métodos: min/max e percentil 99,9. Daí saem $S$ e $Z$ por tensor.
3. Por camada:
   - bias int32 com $S_b = S_x S_w$;
   - $M = S_x S_w / S_y$ decomposto em $M_0$ (Q31) e shift;
   - acumulação int32;
   - requantização com o **mesmo arredondamento** do `arm_nn_requantize` (doubling high mult + shift).
4. Tanh por LUT de 256 entradas: para cada int8 de entrada, $q_y = \mathrm{round}(\tanh(S_x(q-Z_x)) \cdot 128)$
   saturado. O FAST_TANH das ocultas também vira LUT; anotar a diferença para o float.
5. Fronteiras: quantizar a observação na entrada; a última camada desquantiza para float antes
   do `clamp`.
6. V3 e V4 (mesma classe `reset()`/`__call__` do A1) para os dois métodos de calibração.
7. Gerar o V0 W8A8, com os int8 intermediários de cada camada.

**Arquivos:** `quantizacao/ptq/w8a8.py`, `quantizacao/data/v0_w8a8.{npz,h}`.

**Pronto quando:** V3 e V4 preenchidos para os dois métodos → contribui para **S3**.

**Armadilhas:**
- Usar float para "simular" a requantização esconde exatamente o erro que se quer medir: tem
  de ser aritmética inteira (`np.int64` nos produtos intermediários).
- Calibrar e avaliar com as mesmas seeds superestima o resultado.

### B3 — Medição de ciclos no alvo

**Objetivo:** a linha de base float e a ferramenta que as duas vertentes usam no V6.

**Passos:**
1. **Clock de 480 MHz.** O DTS de placa do Zephyr configura 240 MHz (`&pll mul-n = <96>`). Criar
   `app/boards/mini_stm32h743.overlay` com `&pll { mul-n = <192>; }` (25 / 5 × 192 / 2) e
   `&rcc { clock-frequency = <DT_FREQ_M(480)>; hpre = <2>; d1ppre = <2>; d2ppre1 = <2>;
   d2ppre2 = <2>; d3ppre = <2>; }` (molde: `zephyr/boards/st/nucleo_h743zi/nucleo_h743zi.dts:106-115`).
   Conferir o `div-q` dos periféricos que usam o PLL1 Q e a revisão do silício (rev V; a rev Y
   para em 400 MHz).
2. Na app, `CONFIG_TIMING_FUNCTIONS=y` e `timing_counter_get()` (DWT `CYCCNT`) em volta do
   `evaluate`; no `native_sim`, o mesmo API cai para o contador do sistema.
3. Medir o `evaluate` N vezes sobre as observações do `reference.h`, descartando as primeiras
   (caches frias). Protocolo completo no [KERNEL-PROPRIO §9](KERNEL-PROPRIO.md#9-protocolo-de-medição).
4. Imprimir o clock real (`sys_clock_hw_cycles_per_sec()`), mediana, mínimo, máximo e P99 no
   relatório do self-test.
5. Medir a política float atual, separando GEMV e ativação, e registrar `rom_report`/`ram_report`.

**Pronto quando:** a app roda a 480 MHz e a coluna float do V6 está no `RESULTADOS.md` com o
método descrito (clock, N, descarte).

### B4 — `Quantized` para W8A8

**Depende de:** **S2** (A4 pronto) e B2.

**Objetivo:** o mesmo tipo do Dev A carregando os parâmetros do W8A8.

**Passos:**
1. Acrescentar ao `Quantized` (ou a uma variante `QuantizedW8A8`, decidir com o Dev A), dentro
   de `weights`:
   - $S_x$ e $Z_x$ da entrada;
   - $M_0$ e shift por canal;
   - $S_y$ e $Z_y$ da saída;
   - a LUT de 256 int8;

   e em `biases`, o bias int32. O `dense/layer.h` continua intocado.
2. O conversor ganha um modo W8A8, que lê a calibração do B2 (um `.h` ou `.json` gerado pelo
   `w8a8.py`) e emite esses parâmetros.
3. Persistência dos novos campos, reaproveitando o `save_code_split` do A4.

**Pronto quando:** o conversor gera um `checkpoint_w8a8.h` que compila, e os parâmetros
emitidos são bit a bit os do B2.

### B5 — `evaluate` W8A8 genérico

**Objetivo:** a referência inteira em C++, idêntica ao NumPy.

**Passos:**
1. `nn/layers/dense/operations_quantized_w8a8_generic.h`: quantizar a entrada (1ª camada),
   acumular int8 × int8 em int32 com o bias, requantizar, aplicar a LUT e, na última camada,
   desquantizar.
2. Implementar `doubling_high_mult` e o shift com o mesmo arredondamento do CMSIS-NN, para que
   o CK possa ser comparado bit a bit.
3. GTest com o V0 W8A8, conferindo **os int8 de cada camada**, não só a saída final.

**Pronto quando:** **V1** bit-exato e **V2** passam no host.

### CK — Checkpoint: CMSIS-NN no ARM

**Objetivo:** o W8A8 rodando na placa com o kernel da ARM. É a **linha de base W8A8** e a
referência bit-exata da fase K. Fecha a fase 1 do plano.

**Passos:**
1. Conferir o caminho DSP do `cmsis-nn` fixado pelo Zephyr local (`zephyr/west.yml`, revisão
   `d20117c9`) contra a análise do [KERNEL-PROPRIO §1](KERNEL-PROPRIO.md#1-onde-o-cmsis-nn-gasta-tempo-nesta-rede),
   feita sobre a v8.0.0: `arm_nn_vec_mat_mult_t_per_ch_s8.c`, `arm_nn_requantize`.
2. `west.yml`: acrescentar `cmsis-nn` e `cmsis-dsp` ao `name-allowlist`; `west update`.
3. `prj.conf`: `CONFIG_CMSIS_NN=y`, `CONFIG_CMSIS_NN_FULLYCONNECTED=y`.
4. Overload do `evaluate` W8A8 para o device ARM, chamando `arm_fully_connected_per_channel_s8`
   (ou `arm_fully_connected_s8` se a versão não tiver o por canal; neste caso, pesos por tensor
   e repetir o V4 do B2). A LUT e as fronteiras float continuam no nosso código.
5. Conferir no host, com o CMSIS-NN compilado para x86 (caminho C puro), que a saída é bit a bit
   a do B5. Se não for, achar a diferença de arredondamento antes de ir para a placa.
6. **V5** na placa e **V6** com o harness do B3, medindo **por camada** (GEMV + epílogo) e a rede
   inteira, para a comparação da fase 2.

**Pronto quando:** V5 bit-exato na placa e a coluna CK do V6 preenchida → **S4**.

No prazo de 09/12, o CK roda na versão reduzida: chamada direta da app, lendo o `checkpoint_w8a8.h` emitido
pela B2, e comparação com a B2. Ver o
[corte](#escopo-até-09122026-corte).

**Armadilhas:**
- O CMSIS-NN espera `input_offset = −Z_x` (sinal invertido) e `filter_offset = 0`.
- Ativar `CMSIS_NN` puxa o CMSIS-DSP inteiro: medir o impacto na Flash separadamente.

---

## Pontos de sincronização

| Marco | O que precisa estar pronto | O que libera ou decide |
|---|---|---|
| **S1** | C3 (contrato) | A1 e B1 podem gerar arquivos que o outro consome |
| **S3** | A1 e B2 com V4 em 8 bits | **Decisão:** se Δsucesso > 2 p.p. ou Δretorno > 2 %, rever antes do C++ (calibração, por canal na entrada, manter a última camada em float). Se passar, A2 começa |
| **S2** | A4 (tipo, persistência e conversor) | B4 estende o tipo em vez de criar outro |
| **S4** | A5 e CK | **checkpoint:** tabela float × W8A32 × W8A8 (CMSIS-NN) no `RESULTADOS.md`; fim da fase 1 |

Ordem resultante:

```
Dev A:  C1 ─ C3 ─ A1 ─┬─ S3 ─ A2 ─ A3 ─ A4 ─ S2 ─ A5 ─┬─ S4
Dev B:  C2 ─ C3 ─ B1 ─ B2 ─┘    B3 ── (revisa A2/A3) ─ B4 ─ B5 ─ CK ─┘
```

Enquanto o Dev A faz A2–A4, o Dev B faz o B3 e revisa o código do A2/A3, que é o tipo que ele
vai estender no B4.

## Fora da fase 1

QAT, quantização nativa em 4 bits, overload específico de `arm::OPT` para W8A32 (só necessário
com camadas mistas), integração do blob quantizado com a troca A/B. O kernel W8A8 próprio é a
[fase 2](ATIVIDADES-KERNEL-PROPRIO.md).
