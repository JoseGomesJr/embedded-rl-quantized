# W8A32 — o que foi feito em cada tarefa, e por quê

Diário técnico do W8A32. Cada atividade do [plano](README.md) tem aqui a teoria que ela usa, o que
foi implementado (arquivo a arquivo), as decisões tomadas e como conferir. O plano diz **o que**
fazer; este documento diz **como** foi feito e **por quê**. Ids, nomes e limiares vêm do
[contrato](../CONTRATO.md), que continua sendo a fonte de verdade.

Caminhos do RLtools são relativos a `rl-tools/include/rl_tools/`.

## Visão geral

### O que é W8A32

- **W8:** os pesos das camadas densas são guardados como inteiros de 8 bits (`int8_t`), cada linha
  com uma escala float.
- **A32:** as ativações (a entrada e a saída de cada camada) continuam em float32, assim como o bias
  e toda a aritmética.

Na política `td3_s0` (MLP 8 → 32 → 32 → 1) só os 1312 pesos mudam. Os 65 bias ficam em float.

| | Float | W8A32 |
|---|---|---|
| Pesos | 1312 × 4 B = 5248 B | 1312 × 1 B = 1312 B |
| Escalas | — | 65 × 4 B = 260 B (uma por linha) |
| Bias | 65 × 4 B = 260 B | 260 B |
| **Total** | **5508 B** | **1832 B** (≈ 3×) |

O ganho é de **memória**. Em latência, o Cortex-M7 provavelmente não ganha nada. A FPU faz a FMA
float em um ciclo. Com int8, cada peso precisa ainda de um `LDRSB` (carrega o byte com sinal) e de um
`VCVT` (converte para float) antes da FMA. Medir isso também é resultado da pesquisa.

### Mapa dos arquivos

| Lado | Arquivo | Tarefa | Papel |
|---|---|---|---|
| Python | `quantizacao/ptq/w8a32.py` | #2, #2b | quantiza (`max` e `gptq_bc`) e emite os artefatos (`float`, `deq_*`, `w8a32_b8_row[_gptq]`) |
| Python | `quantizacao/ptq/test_w8a32.py` | #2 | testes do quantizador e do emissor |
| Dados | `quantizacao/artefatos/<id>/` | #2 | `checkpoint.h` + `artefato.json` (+ `reference.h` do Dev B) |
| Fork | `nn/capability/capability.h` | #3 | `Forward` ganha o 3º parâmetro `PARAMETER_TYPE` |
| Fork | `nn/parameters/quantized_w8a32.h` | #3 | o tipo `QuantizedW8A32` (pesos int8 + escalas) |
| Fork | `nn/layers/dense/operations_w8a32.h` | #4 | o `evaluate` da densa para esse tipo |

### Glossário

- **Escala (`s`):** o passo da grade de quantização. O peso real é aproximado por `s · q`.
- **`Q`:** o maior inteiro usado, `Q = 2^(b−1) − 1`. Para b = 8, 6 e 4: 127, 31 e 7.
- **Por linha (`row`) / por tensor (`tensor`):** uma escala por neurônio de saída, ou uma só para a
  matriz inteira.
- **`deq` (fake quant):** checkpoint float cujos pesos já são `s · q`. É o modelo quantizado rodando
  no kernel float.
- **Capability:** o tag do RLtools que diz o que uma camada sabe fazer (`Forward`, `Backward`,
  `Gradient`) e com que tipo de parâmetro (`PARAMETER_TYPE`).
- **Overload:** duas funções C++ com o mesmo nome, e o compilador escolhe pelo tipo dos argumentos.
  O kernel W8A32 é um overload de `evaluate` que só casa com camadas `QuantizedW8A32`.

---

## #2 Quantizador e emissor

**Situação:** concluída. 18 testes passam (15 novos); 8 artefatos gerados em `quantizacao/artefatos/`.

### Ideia

O #2 faz toda a quantização **offline, em Python**. Ele lê o `checkpoint.h` float que o firmware já
compila, calcula os inteiros e as escalas, e escreve novos `checkpoint.h`. O C++ nunca recalcula
nada. Os int8 e as escalas emitidos **são a definição** do modelo quantizado.

Saem dois tipos de artefato:

1. **`deq_b{8,6,4}_{row,tensor}`:** o modelo quantizado expresso em float (W = s·q). Roda no kernel
   float que já existe, então o Dev B consegue medir o impacto no controle (#8) antes de o kernel
   W8A32 existir.
2. **`w8a32_b8_row`:** o modelo de verdade, com pesos `int8_t` e escalas. Só compila depois do
   #3/#4.

O artefato `float` é a cópia da origem. Ele existe para que o ambiente do Dev B trate todas as
políticas pelo mesmo caminho.

### Teoria

#### De onde vem a conta: técnica e referências

A técnica usada é a **quantização pós-treino (PTQ) uniforme simétrica dos pesos, por canal de saída,
com calibração por máximo**. A NVIDIA a chama de *scale quantization* com *max calibration*; outros
textos usam *symmetric per-channel absmax*. Não foi inventada aqui. A fórmula deste projeto é,
termo a termo, a recomendação para pesos int8 de:

> **Wu, H.; Judd, P.; Zhang, X.; Isaev, M.; Micikevicius, P.** *Integer Quantization for Deep
> Learning Inference: Principles and Empirical Evaluation.* NVIDIA, arXiv:2004.09602, 2020.

O "Recommended Workflow" desse artigo (§6) diz, para os pesos:
- *"Use scale quantization with per-column/per-channel granularity"*;
- *"Use a symmetric integer range for quantization [-127, 127] and max calibration"*.

Onde está cada peça da conta:

| Peça da conta | Neste projeto | Fonte (conferida no fonte LaTeX dos artigos) |
|---|---|---|
| Grade uniforme, `W ≈ s·q` (*uniform quantization*) | `dequantize` | Nagel et al. 2021, §2.2 *Uniform affine quantization*; Jacob et al. 2018 (o esquema afim `r = S(q − Z)`, base do TFLite) |
| Simétrica, sem zero-point (`z = 0`) | `quantize` | Nagel et al. 2021, §2.2.1 *Symmetric uniform quantization* e §2.4.1 (*"symmetric weight quantization [...] avoids the additional data-dependent term"*); Wu et al. 2020, §3.1.2 *Scale Quantization* |
| `Q = 2^(b−1) − 1`, faixa `[−127, 127]` sem o −128 | `Q = 2 ** (bits - 1) - 1` e `np.clip(..., -Q, Q)` | Wu et al. 2020, §3.1.2, Eq. 7: `clip(round(s·x), −2^(b−1)+1, 2^(b−1)−1)`; o texto justifica: *"opting not to use the value -128 in favor of symmetry"* |
| Escala a partir do máximo, `s = max\|W\| / Q` (*max calibration*) | `m / Q` | Wu et al. 2020, §3.1.2, Eq. 6, e §3.4 *Calibration* (*"Max: use the maximum absolute value"*); Nagel et al. 2021, §3.1 *Min-max*: *"This leads to no clipping error"* |
| Uma escala por linha (*per-channel*, por canal de saída) | `gran="row"` | Wu et al. 2020, §3.2 (para `Y = XWᵀ`, a granularidade é *per-row*) e §4.1 (int8 só nos pesos, per-channel + max preserva a acurácia); Nagel et al. 2021, §2.2.3 e §2.4.2; Krishnamoorthi 2018 |
| Desquantizar: `Ŵ = s·q` | `dequantize` | Nagel et al. 2021, §2.2.1 (`x̂ = s·x_int`); Wu et al. 2020, Eq. 8 |
| A escala sai da soma: `y = s·Σ q·x + b` | kernel do #4 | Nagel et al. 2021, §2.1, equação do acumulador quantizado; §2.4.2: *"per-channel weight quantization can be implemented [...] without requiring rescaling"* |
| Erro ≤ s/2 e variância s²/12 | `test_max_erro_meio_passo` | Bennett 1948 (modelo do ruído de quantização uniforme) |

**Diferenças de notação, para não confundir na leitura:**
- **Escala:** o Wu define `s = (2^(b−1)−1)/α`, o **inverso** da nossa (`x_q = round(s·x)`, multiplicando). Aqui, como no Nagel, `s` é o **passo** (`q = round(W/s)`, dividindo). Com `α = max|W|`, as duas dão os mesmos inteiros.
- **Faixa com sinal:** a do Nagel vai até `−2^(b−1)` (inclui o −128). Aqui seguimos o Wu, que a restringe a `[−Q, Q]`.
- **Arredondamento:** os dois artigos usam "round to nearest" sem fixar o empate. Aqui o empate é **meio para o par** (`np.rint`, o modo padrão do IEEE 754, *roundTiesToEven*).

**O que é deste projeto, e não dos artigos:**
- calcular o `q` com o `s` já arredondado para float32;
- linha toda zero → `s = 1`;
- usar o modelo dequantizado em float (`deq`) como oráculo exato do kernel.

O `deq` é a mesma ideia da *quantization simulation* / *fake quantization* (Nagel et al. 2021, §2.3;
Wu et al. 2020, §5.2), aqui usada para validar o kernel, e não para treinar.

**Por que essa técnica e não outra.** Ela é a mais simples que os artigos mostram funcionar para
pesos int8:
- **Calibrações alternativas** (percentil, entropia, MSE) cortam extremos para ganhar resolução. O
  Nagel (§3.1) mostra que, com muitos bits, elas empatam com o min-max (*"mostly on par"*) e só
  ganham em bits baixos.
- **Técnicas de refinamento** (bias correction, GPTQ) só entram depois de um diagnóstico: ver a
  seção #2b. A QAT está fora do escopo (decisão 7 do `CLAUDE.md`).

Ficar no método base mantém a pergunta da pesquisa limpa: o efeito medido é o da quantização
padrão, não de um truque de recuperação.

As referências completas estão no fim deste documento.

#### Quantização simétrica uniforme

Para uma matriz de pesos `W` com `OUT` linhas (neurônios de saída) e `IN` colunas, e com b bits:

```
Q      = 2^(b−1) − 1                          (127 para 8 bits)
s_r    = max_c |W_rc| / Q                     (escala da linha r)
q_rc   = clip(rint(W_rc / s_r), −Q, Q)        (inteiro guardado em int8)
W_rc  ≈ s_r · q_rc
```

A grade tem `2Q + 1` pontos igualmente espaçados (passo `s_r`), simétricos em torno de zero, e o
maior |W| da linha cai exatamente em ±Q.

**Por que simétrica, sem zero-point.** Na quantização assimétrica, `W ≈ s·(q − z)`, e o `z` desloca
a grade para cobrir uma faixa não centrada. Pesos treinados são centrados em zero, então o `z` não
compra quase nada e custa um termo de correção no kernel. Sem ele, a conta da camada fica:

```
y_r = act( Σ_c (s_r·q_rc)·x_c + b_r ) = act( s_r · Σ_c q_rc·x_c + b_r )
```

O `s_r` sai da soma, e o kernel faz **uma** multiplicação pela escala por linha, não uma por
elemento. É exatamente o laço do `opt.h` com `(float)q` no lugar de `w`, e um `acc · s_r` antes do
bias.

**Por que [−127, 127] e não [−128, 127].** Com −128 a faixa ficaria assimétrica (o máximo negativo
teria um ponto a mais que o positivo) e a regra `s = max|W| / Q` deixaria de mapear os dois lados
igualmente. Perder um código de 256 não custa nada mensurável.

**Arredondamento.** `np.rint` arredonda meio para o par (2,5 → 2; 3,5 → 4) e é determinístico.
Como os inteiros emitidos são a definição do modelo, a regra só precisa ser fixa e documentada.

#### Quanto erra

Cada peso erra no máximo meio passo:

```
ε_rc = W_rc − s_r·q_rc,    |ε_rc| ≤ s_r / 2
```

Se o erro for tratado como uniforme em [−s/2, s/2], a variância é `s²/12`. Na pré-ativação de um
neurônio, o erro é `Σ_c ε_rc·x_c`: ele cresce com o tamanho do passo `s_r`, com o número de
entradas e com a magnitude da entrada `x`. Depois, a `tanh` satura e comprime parte dele, mas as
camadas seguintes propagam o resto. Por isso o impacto final só se mede na malha fechada (#8).

**Varredura de bits.** Ao passar de 8 para 6 ou 4 bits, `Q` cai de 127 para 31 ou 7, e o passo
cresce ≈ 4× ou ≈ 18×. Os `deq_b6` e `deq_b4` existem para mostrar **onde o controle quebra**, e não
para virar kernel.

#### Por linha × por tensor, nos pesos reais

Por tensor, a matriz inteira usa o passo da linha com o maior peso. Uma linha com pesos pequenos
herda esse passo grosso e usa só uma parte dos 255 códigos. Números da `td3_s0`:

| Camada | Forma | max \|W\| da camada | max \|W\| por linha (mín · mediana) | \|W\| mediano |
|---|---|---|---|---|
| 0 | 32 × 8 | 8,225 | 1,256 · 2,847 | 0,394 |
| 1 | 32 × 32 | 4,547 | 1,031 · 1,898 | 0,458 |
| 2 | 1 × 32 | 3,262 | 3,262 · 3,262 | 0,808 |

Na camada 0, a linha "mais estreita" tem max |W| = 1,256. Por tensor, ela usa o passo de 8,225/127,
6,5× maior do que precisaria, ou seja, só ≈ 20 dos 127 códigos positivos. Na camada 2 (uma linha só)
as duas granularidades coincidem.

Erro médio |W − s·q|, relativo ao max |W| da camada, nas três camadas juntas:

| Bits | Por linha | Por tensor |
|---|---|---|
| 8 | 8,2e-4 | 2,0e-3 |
| 6 | 3,6e-3 | 8,0e-3 |
| 4 | 1,5e-2 | 3,5e-2 |

Por tensor erra 2,3–2,5× mais em todos os bits. Os 8 bits por tensor ficam entre 8 e 6 bits por
linha.

#### O artefato `deq` (fake quant) e por que ele é o oráculo

O `deq` guarda `W_deq = float32(s_r) · float32(q_rc)`, calculado em float32, no mesmo formato do
checkpoint float. Ele é **o mesmo modelo** do W8A32. A diferença para o kernel real é só a ordem
das contas:

```
deq:    acc = Σ_c (s_r·q_rc)·x_c          (s multiplica cada termo)
w8a32:  acc = s_r · Σ_c q_rc·x_c          (s multiplica uma vez no fim)
```

Em aritmética exata as duas são iguais. Em float32, diferem por arredondamento, poucos ULP do
acumulador. Por isso:

- **para o controle (#8),** medir o `deq` é medir a quantização, sem kernel novo no caminho;
- **para o kernel (#4),** o `deq` rodando no `opt.h` é a resposta certa: o kernel W8A32 tem que bater
  com ele em max |Δ| ≤ 1e-5. Se não bater, o bug está no kernel, não na quantização.

**Detalhe de implementação.** O `q` é calculado com o `s_r` **já arredondado para float32**, o
valor que vai para o header. Se o `q` fosse calculado com o `s` em float64 e o `s` gravado em
float32, a garantia `|W − s·q| ≤ s/2` valeria para um `s` que não é o do arquivo. Assim ela vale
exatamente para o que foi emitido, e o teste pode checá-la sem folga.

### O que mudará no RLtools (prévia do #3/#4)

O formato que o #2 emite já é o que o #3 vai compilar, então vale entender a mecânica agora.

**Como uma densa ganha os seus parâmetros hoje.** A densa é parametrizada por uma `Specification`
que herda da capability (`nn/layers/dense/layer.h:51-52`). Os pesos e o bias são declarados assim
(`layer.h:96-102`):

```cpp
typename SPEC::PARAMETER_TYPE::template Instance<WEIGHTS_PARAMETER_SPEC> weights;
typename SPEC::PARAMETER_TYPE::template Instance<BIASES_PARAMETER_SPEC>  biases;
```

Com `PARAMETER_TYPE = Plain`, o `Instance` é uma struct com um `Tensor<float> parameters`. O
`WEIGHTS_PARAMETER_SPEC` carrega o `CATEGORY_TAG` (`categories::Weights` ou `categories::Biases`),
e é por esse tag que o tipo novo vai tratar pesos e bias de jeitos diferentes.

**O que o #3 muda:**

1. `nn/capability/capability.h`: `Forward<DYN, CONST>` passa a ser
   `Forward<DYN, CONST, PARAMETER_TYPE = Plain>`. O default mantém tudo o que já existe igual.
2. `nn/parameters/quantized_w8a32.h` (novo): `QuantizedW8A32`, em que
   - `Specification` é um **alias** de `Plain::Specification` (mesmo tipo, não uma cópia);
   - `Instance<SPEC>` é um **alias** que vale `Plain::Instance<SPEC>` para bias e
     `{ Tensor<int8_t, [OUT,IN]> values; Tensor<float, [OUT]> scales; }` para pesos.

   Por serem aliases, o bloco `biases` do header quantizado fica **idêntico** ao do float, e a linha
   `PARAMETER_SPEC = ...Plain::Specification<...>` emitida continua válida. É o mesmo tipo que a
   densa espera.
3. A sequential monta as camadas a partir da **sua própria** capability
   (`nn_models/sequential/model.h:233-243`). Por isso, no header, todas as
   `Forward<true, true>` (3 densas, MLP e o modelo) passam a `Forward<true, true, QuantizedW8A32>`
   juntas. A `td3_sampling` usa `Forward<true, false>` e não tem pesos, então fica igual.

**O que o #4 muda:** um `evaluate` novo para a densa com `QuantizedW8A32`. É o laço do `opt.h` (mesma
ordem, desenrolado 4×) com `acc += (float)q · x`, depois `acc = acc · s_r + b_r` e a mesma ativação.
O overload casa pelo tipo da `Specification` da camada. Assim, quem chama `rlt::evaluate`
(`policy.cpp`, `policy_lib.cpp`) não muda nada.

### O que foi feito

#### Arquivo 1 — `quantizacao/ptq/w8a32.py`

Funções pequenas, sem classe, reusando `load_checkpoint`, `load_reference` e `forward` do
`weights.py`:

| Função | O que faz |
|---|---|
| `quantize(W, bits, gran)` | devolve `q` int8 `[OUT,IN]` e `s` float32 `[OUT]`. Calcula em float64, mas com o `s` já arredondado para float32. Linha toda zero → `s = 1`, `q = 0` |
| `dequantize(q, s)` | `s[:, None] · float32(q)`, em float32 |
| `_hex(a)` | float32 → hexfloat no formato do RLtools (`0X1.858E4CP-3f`) |
| `emit_deq(text, qs)` | troca só o `memory[]` dos 3 blocos `namespace weights`; o resto do arquivo fica byte a byte igual |
| `emit_w8a32(text, qs)` | transformação do contrato §4 (abaixo) |
| `weight_error`, `manifest`, `write_artifact` | erro dos pesos, `artefato.json` (contrato §3) e gravação em `artefatos/<id>/` |

**Como o `emit_w8a32` transforma o texto.** Ele trabalha com três regex:
- `WEIGHTS_BLOCK`: de `namespace weights {` até a linha do `Instance`, uma vez por densa;
- `MEMORY_NS`: o `namespace parameters_memory { ... }` de dentro do bloco;
- `FLOAT_MEMORY`: o `constexpr float memory[] = {...};`.

Em cada bloco de pesos:
1. O `parameters_memory` original é copiado duas vezes:
   - `values_memory`: `int8_t memory[]` em decimal, `Specification<int8_t, ...>` e `(int8_t*)memory`;
   - `scales_memory`: continua float, com as escalas em hexfloat e `Shape<unsigned long, OUT>`.

   Como as duas cópias saem do texto original, `TI`, stride, `CONST` e o `RL_TOOLS_NAMESPACE_WRAPPER`
   ficam exatamente como o RLtools os gera.
2. As referências `parameters_memory::` do bloco passam a `values_memory::`. Com isso o
   `PARAMETER_SPEC` tira `TI` e `SHAPE` = `[OUT,IN]` do tensor int8.
3. `Plain::Instance<PARAMETER_SPEC> parameters = {parameters_memory::container}` →
   `QuantizedW8A32::Instance<PARAMETER_SPEC> parameters = {values_memory::container, scales_memory::container}`.
   A ordem das chaves é a ordem dos campos da struct do #3 (`values`, `scales`).

Fora dos blocos de pesos, o emissor:
- troca as 5 `Forward<true, true>` (3 densas, MLP, modelo); um `assert` garante que são 5;
- deixa intacta a `Forward<true, false>` da `td3_sampling`;
- põe o `#include <rl_tools/nn/parameters/quantized_w8a32.h>` no topo.

Os blocos `biases` não são tocados: o regex de bloco exige `namespace weights`.

**Por que transformação de texto.** O RLtools não sabe gravar `int8`: o `get_type_string` não aceita
`int8_t`, e `ss << int8` imprime um caractere, não um número. Gerar o header a partir do float, só
trocando os blocos de pesos, também garante que todo o resto (tipos, ordem, nomes) é byte a byte o
da origem.

**Por que hexfloat.** `0X1.858E4CP-3f` representa o float32 exatamente. Em decimal com poucos
dígitos, o valor relido pelo compilador poderia ser outro float, e o `deq` deixaria de ser o
oráculo exato.

**Tabela de erro** (`python quantizacao/ptq/w8a32.py`, sem flag). A última coluna é o maior |Δ| da
ação do `deq` contra o float nas 32 obs do `reference.h`:

| Variante | max \|W − s·q\| / s | max \|W − s·q\| | max \|Δa\| (ref) |
|---|---|---|---|
| b8_row | 0,4999 | 2,85e-2 | 2,97e-2 |
| b8_tensor | 0,5000 | 3,22e-2 | 9,93e-2 |
| b6_row | 0,4997 | 1,23e-1 | 2,00e-1 |
| b6_tensor | 0,4998 | 1,32e-1 | 2,45e-1 |
| b4_row | 0,4999 | 4,25e-1 | 2,13e-1 |
| b4_tensor | 0,4990 | 5,84e-1 | 7,54e-1 |

Leitura:
- A primeira coluna fica ≤ 0,5 em todas as variantes: o erro nunca passa de meio passo, como a teoria
  manda.
- O erro na ação **não** é proporcional ao erro nos pesos. Em 8 bits, o erro máximo nos pesos é
  ≈ 2,85e-2, mas a ação muda até ≈ 3 % da faixa [−1, 1]. Por tensor, ela muda 3× mais.
- O efeito no controle só aparece na malha fechada, que é o #8 (Dev B). Esta tabela é só uma
  sanidade em 32 obs.

#### Arquivo 2 — `quantizacao/ptq/test_w8a32.py`

São 15 testes; nenhum suja `artefatos/`, porque os headers relidos vão para o `tmp_path`.

| Teste | Garante |
|---|---|
| `test_erro_meio_passo` (×6) | `\|W − s·q\| ≤ s/2` em todo elemento, com o `s` gravado e **sem folga**; o maior \|q\| é exatamente Q; no tensor, todas as escalas são iguais |
| `test_linha_zero` | linha toda zero → `s = 1`, `q = 0`; e −63,5 → −64 (`rint`, meio para o par) |
| `test_deq_relido` (×6) | o `deq` relido pelo `load_checkpoint` devolve **exatamente** `dequantize(q, s)` (o hexfloat é exato), os bias e as ativações de origem |
| `test_deq_forward` | o forward no `deq.h` é idêntico ao forward com s·q em memória, difere do float e fica abaixo de 0,1 |
| `test_w8a32_relido` | os int8 e as escalas relidos do `w8a32_b8_row` são os mesmos `q` e `s`; 5 capabilities trocadas, `Forward<true, false>` intacta; os 3 blocos `biases` byte a byte iguais à origem |

Os testes de igualdade são **exatos** (`array_equal`), não com tolerância. É isso que permite
chamar o `deq` de oráculo.

#### Arquivo 3 — artefatos

`python quantizacao/ptq/w8a32.py --emit-deq --emit` gera:

| Id | Tipo | `bytes_parametros` | `erro_pesos.max_abs` |
|---|---|---|---|
| `float` | float | 5508 | 0 |
| `deq_b8_row` · `deq_b8_tensor` | deq | 5508 | 2,85e-2 · 3,22e-2 |
| `deq_b6_row` · `deq_b6_tensor` | deq | 5508 | 1,23e-1 · 1,32e-1 |
| `deq_b4_row` · `deq_b4_tensor` | deq | 5508 | 4,25e-1 · 5,84e-1 |
| `w8a32_b8_row` | w8a32 | **1832** | 2,85e-2 |

Observações:
- O `deq` ocupa os mesmos 5508 B do float, porque continua gravado em float. Ele mede o efeito da
  quantização no **controle**, não na memória.
- O `float/checkpoint.h` é idêntico a `app/src/checkpoint.h` (`cmp`).
- O `reference.h` de cada artefato é do Dev B (#7).

**Pendência:** o `rltools_fork` do `w8a32_b8_row` hoje aponta para o `b32d9985` (o fork sem o tipo).
Depois do #3, é preciso **rodar `--emit` de novo** para gravar o commit da branch `quantized`. O
`checkpoint.h` não muda: a quantização é determinística.

### Como verificar

```bash
~/mestrado/.venv/bin/python -m pytest quantizacao/ptq          # 35 passam desde o #2b (18 no fim do #2)
~/mestrado/.venv/bin/python quantizacao/ptq/w8a32.py           # tabela de erro
~/mestrado/.venv/bin/python quantizacao/ptq/w8a32.py --emit-deq --emit
cmp quantizacao/artefatos/float/checkpoint.h app/src/checkpoint.h
```

**Sanidade no fork (feita).** Os `deq` compilam e rodam no kernel do firmware sem mudança nenhuma no
RLtools. Comparei `CheckpointPolicy(<deq>/checkpoint.h, arm_opt=True)` (`-ffast-math -DHOST_ARM_OPT`,
kernel `opt.h`) com o `weights.forward` nas 32 obs do `reference.h`:

| Artefato | max \|Δ\| fork × NumPy |
|---|---|
| `deq_b8_row` | 1,0e-6 |
| `deq_b4_tensor` | 9,4e-7 |

É o mesmo nível da política float (2,3e-6 no host-selftest). Portanto, o Dev B já pode rodar o #8.

O `w8a32_b8_row/checkpoint.h` **não** compila até o #3, porque o `quantized_w8a32.h` ainda não
existe. Isso é esperado; até lá ele é validado relendo-o em Python (`test_w8a32_relido`).

## #2b Refinamento da quantização: GPTQ + bias correction

**Situação:** concluída. O método `max` (seção #2) continua como linha de base. O refinado entra
como variante, com o sufixo `_gptq`: `deq_b{8,6,4}_row_gptq` e `w8a32_b8_row_gptq`.

### Ideia

O #2 implementou a PTQ mais simples: escala pelo máximo e arredondamento para o inteiro mais próximo.
Ela minimiza o erro de **cada peso** (≤ s/2), mas o que importa para o controle é o erro da
**saída de cada camada** nas entradas que a política realmente vê. Este passo:

1. estudou os dois artigos trazidos ao repo (Jacob et al. 2018 e Ferraro et al. 2022) e a
   literatura que eles citam;
2. mediu, nos pesos e nas trajetórias reais da `td3_s0`, de onde vem o erro;
3. escolheu duas técnicas que atacam esse erro **sem mudar o formato do header nem o kernel**:
   bias correction e GPTQ.

### O que os dois artigos trazem

**Jacob et al., CVPR 2018** (o esquema do TensorFlow Lite):
- **Quantização afim** `r = S(q − Z)`, uint8, **por tensor**, em pesos **e** ativações. O bias vai em
  int32 com escala `S_bias = S_w · S_x` e `Z = 0` (§2.4). O reescalonamento usa um multiplicador em
  ponto fixo `M = 2^−n · M0`, com `M0 ∈ [0,5; 1)` (§2.2), e os zero-points saem do laço interno (§2.3).
  É o caminho para inferência **só com inteiros**, ou seja, a nossa etapa W8A8.
- **Pesos** (§3.1): `[a, b] = [min w, max w]`, ajustado para que o int8 fique em **[−127, 127]**,
  como fazemos.
- **Modos de falha da PTQ** que motivam o artigo (§3): faixas 100× diferentes entre canais, que
  forçam a mesma escala no canal pequeno, e pesos atípicos. O primeiro nós já evitamos com a escala
  **por linha**.
- **Bias** (§2.4): *"any quantization error in the bias-vector tends to act as an overall bias (i.e.
  an error term with nonzero mean), which must be avoided"*. Foi essa frase que guiou o diagnóstico
  abaixo.
- **A solução deles é QAT** (§3): treinar com *fake quantization* e estimador *straight-through*.
  Isso está fora do escopo (decisão 7 do `CLAUDE.md`).

**Ferraro et al., Sensors 2022** (RL de imagem para manipulação robótica):
- PTQ estática com o `torch.quantization`: afim, min/max, calibração com 1000 amostras do
  treino, pesos e ativações int8. Também testaram QAT a partir do modelo treinado.
- **Resultado:** a PTQ empatou com o float em simulação (Tabela 2). No robô real, ficou até
  **melhor** que o float (Tabela 3), o que os autores chamaram de *"surprising"*. A QAT não trouxe
  ganho significativo (§4).
- **Lição para nós:** em RL, uma PTQ bem feita basta, e "melhor que o float" pode acontecer sem que
  isso seja mérito do método. Vimos o mesmo aqui (abaixo).

### Diagnóstico: de onde vem o erro

**Dados.** Rollouts da política float. A calibração usa as seeds 30000–30009 (10000 obs); o teste
usa outras, 30010–30019 (9382 obs). Nenhuma seed de avaliação (10000+) foi usada. Métrica: |Δa|
contra o float, nas obs de teste.

**Atribuição por camada (8 bits, `max`, uma camada quantizada por vez):**

| Camada quantizada | \|Δa\| médio | P99 | máx |
|---|---|---|---|
| 0 (8 → 32) | 5,8e-3 | 2,9e-2 | 1,3e-1 |
| 1 (32 → 32) | 7,7e-3 | 2,6e-2 | 4,8e-2 |
| **2 (32 → 1)** | **2,1e-2** | 3,3e-2 | 6,7e-2 |

A camada de saída tem só 32 pesos, mas causa a maior parte do erro médio. Ela recebe a saída de uma
`FAST_TANH` **saturada**: |x| médio 0,90, quase sempre ±1. O erro na ação é
`Σ_c ε_c · x_c`. Com `x_c ≈ ±1` num padrão de sinais que muda pouco, esses 32 erros de arredondamento
somam quase sempre o **mesmo valor**: um **offset constante** na ação, não ruído. É exatamente o
"overall bias" do Jacob. Num controlador, um offset constante vira erro de regime.

### Teoria

#### Bias correction

Para uma camada, com `Ŵ = s·q`, o erro da pré-ativação é

```
e(x) = W·x + b − (Ŵ·x + b) = (W − Ŵ)·x
```

A média dele sobre as entradas que a camada recebe é `E[e] = (W − Ŵ)·E[x]`, um vetor constante.
Somar essa média ao bias zera o erro médio, de graça:

```
b' = b + (W − Ŵ)·E[x]
```

- **Custo:** zero no kernel. O bias já é float e só muda de valor.
- **De onde vem:** Nagel et al. (ICCV 2019), na versão empírica (com `E[x]` medido nos dados), e
  Banner et al. (NeurIPS 2019).
- **Limite:** ela corrige só a **média**; o que varia com `x` continua. É por isso que, em 4 bits,
  ela sozinha piora o controle (tabela abaixo): a rede é não linear, e a média medida na rede float
  deixa de valer quando o erro é grande.

#### GPTQ

O GPTQ (Frantar et al., ICLR 2023) troca o objetivo: em vez de arredondar cada peso para o mais
perto, ele escolhe os inteiros que minimizam o erro **na saída da camada** nas entradas de calibração
`X` (N × IN):

```
min_Ŵ  ‖X·Wᵀ − X·Ŵᵀ‖²        (Ŵ restrito à grade s·q)
```

**As linhas são independentes.** Todas compartilham a mesma matriz `H = XᵀX` (IN × IN), que diz quais
entradas são grandes e quais andam juntas.

**A ideia vem do Optimal Brain Surgeon** (Hassibi & Stork, 1992; OBQ, Frantar & Alistarh, 2022). Ao
fixar o peso `w_c` num valor da grade, com erro `δ_c = w_c − s·q_c`, o ajuste ótimo dos pesos ainda
livres é

```
w_{c+1:} ← w_{c+1:} − δ_c · [H⁻¹]_{c, c+1:} / [H⁻¹]_{c,c}
```

Ou seja, o erro de arredondamento de uma entrada é **compensado** nas entradas correlacionadas que
ainda vão ser quantizadas.

**Como o GPTQ executa isso:**
- quantiza as colunas em ordem;
- tira todos os `[H⁻¹]` de uma vez do fator de Cholesky superior de `H⁻¹`;
- adiciona um amortecimento de 1 % da média da diagonal (`H + λI`), para `H` ser inversível
  e bem condicionada.

**Neste projeto:**
- as escalas são as **mesmas do `max`** (`s = max|W|/Q` por linha); só os inteiros mudam;
- consequência: `|W − s·q|` pode passar de `s/2` (chega a 1,38·s em 8 bits). É de propósito: o erro
  por peso é trocado por um erro menor na saída.

**Ordem:** primeiro o GPTQ, depois a bias correction em cima do `Ŵ` do GPTQ.

### Resultados

**|Δa| contra o float nas obs de teste** (seeds 30010–30019):

| Variante | 8 bits: média · P99 · máx | 6 bits: média | 4 bits: média |
|---|---|---|---|
| `max` (o #2) | 2,60e-2 · 5,80e-2 · 1,52e-1 | 1,10e-1 | 4,16e-1 |
| assimétrica por linha (Jacob, com zero-point) | 1,92e-2 · 4,07e-2 · 1,22e-1 | 9,25e-2 | 3,80e-1 |
| clip por MSE (escala que minimiza ‖W − Ŵ‖²) | 2,71e-2 · 5,92e-2 · 1,52e-1 | 1,13e-1 | 4,16e-1 |
| `max` + bias correction | 8,59e-3 · 3,99e-2 · 1,34e-1 | 6,57e-2 | 4,78e-1 |
| GPTQ | 7,43e-3 · 2,29e-2 · 1,01e-1 | 5,54e-2 | 1,51e-1 |
| **GPTQ + bias correction (`gptq_bc`)** | **6,29e-3** · 2,38e-2 · **7,74e-2** | **4,70e-2** | **1,28e-1** |

Em todos os bits, o `gptq_bc` fica **2,3–4×** mais perto do float que o `max`.

**Malha fechada (V4)**, 100 episódios, seeds 10000–10099, forward em NumPy. É um diagnóstico; a
medição oficial é do Dev B, no #8, com o kernel real:

| Variante | sucesso | retorno | RMS θ (°) | \|x\| final | \|a\| médio |
|---|---|---|---|---|---|
| float | 0,88 | 854,2 | 4,54 | 0,434 | 0,381 |
| b8 `max` | 0,91 | 866,3 | 4,48 | 0,359 | 0,384 |
| b8 `max` + BC | 0,87 | 851,4 | 4,55 | 0,418 | 0,381 |
| b8 `gptq_bc` | 0,89 | 856,0 | 4,58 | 0,433 | 0,382 |
| b4 `max` | **0,98** | **918,8** | 6,03 | 0,128 | 0,409 |
| b4 `max` + BC | 0,69 | 772,9 | 9,16 | 0,146 | 0,518 |
| b4 `gptq_bc` | 0,84 | 783,6 | **4,54** | 0,543 | 0,411 |

**Leitura: precisão não é o mesmo que resultado.**
- **Em 8 bits,** tudo fica dentro do ruído estatístico. Com 100 episódios, o erro padrão do sucesso é
  √(0,88·0,12/100) ≈ 3 p.p. O `gptq_bc` é o que mais se parece com o float em **todas** as métricas.
- **Em 4 bits, o `max` controla melhor que o float** (0,98 contra 0,88), mas é **outro
  controlador**: oscila mais (RMS θ +33 %) e deriva menos (|x| final 3× menor). A explicação mais
  provável é o offset da camada de saída, que compensa por acaso a deriva de posição da política float
  (|x| final 0,43).
- **O `gptq_bc` em 4 bits preserva o comportamento** do float (RMS θ 4,54, idêntico), mas perde em
  sucesso.
- **É o mesmo "surprising" do Ferraro.** Um ganho que vem de erro de arredondamento é sorte, não
  propriedade do método: com outra seed de treino, ele pode virar perda.

**Decisão.** O objetivo da pesquisa é medir o **impacto** da quantização, então o critério de
qualidade é a **fidelidade ao float**, e o `gptq_bc` é o método refinado. O `max` fica como linha de
base, e o achado (o erro de quantização é estruturado, um offset, não ruído branco) vai para a
dissertação.

**Técnicas avaliadas e descartadas:**

| Técnica | Por que não |
|---|---|
| Assimétrica (zero-point, Jacob 2018) | Muda o formato e o kernel (o termo `−z·Σx`), e ganha menos que a bias correction, que é grátis. Pesos treinados são quase simétricos: na camada 1, o passo assimétrico é 0,89 do simétrico (mediana por linha) |
| Clip por MSE (Nagel 2021 §3.1, Banner 2019) | Em 8 bits não ganha nada, como o próprio Nagel diz (*"mostly on par"* em muitos bits). Só ajuda em 4 bits, e menos que o GPTQ |
| QAT (Jacob 2018, Ferraro 2022) | Fora do escopo (decisão 7). O Ferraro não viu ganho sobre a PTQ |
| Última camada em float (*partial quantization*, Wu 2020 §5.1) | A sequential monta todas as camadas com a mesma capability; misturar tipos exigiria mudar o RLtools |

### O que foi feito

#### Arquivo 1 — `quantizacao/ptq/w8a32.py`

| Função | O que faz |
|---|---|
| `calibration_inputs(layers, seed0=30000, episodes=10)` | roda a política float no `BalancerEnv` (via `evaluate.evaluate`) e devolve a entrada de cada camada, em float64 |
| `gptq(W, bits, X)` | o algoritmo acima; devolve `(q, s)` com as escalas do `max` |
| `bias_correction(W, q, s, b, X)` | `b + (W − s·q)·mean(X)`, em float32 |
| `variant(layers, bits, gran, metodo, xs)` | `[(q, s, b)]` por camada; `b = None` no `max` (bias da origem intacto) |
| `_emit_biases` | troca o `memory[]` dos 3 blocos `namespace biases` quando há correção |

A variante virou uma tupla `(q, s, b)`, e `emit_deq`/`emit_w8a32` gravam também os bias corrigidos.
No `max`, o texto dos bias não é tocado: os 8 headers que já existiam saíram **byte a byte iguais**
(conferido com `sha1sum`).

A calibração é **determinística**: seeds fixas, e o `evaluate` não sorteia nada fora delas. O
manifesto registra `"metodo"` e `"calibracao": {"seed0": 30000, "episodios": 10}`.

#### Arquivo 2 — `quantizacao/ptq/test_w8a32.py`

São 32 testes (35 com os 3 do `weights.py`):

| Teste | Garante |
|---|---|
| `test_faixa_inteira` (×9) | `\|q\| ≤ Q` e escalas iguais às do `max`, nos dois métodos |
| `test_max_erro_meio_passo` (×6) | a garantia `≤ s/2` continua valendo no `max` |
| `test_gptq_reduz_erro_na_saida` (×3) | o `gptq_bc` erra menos que o `max` na saída de **cada** camada, nas entradas de calibração |
| `test_bias_correction_zera_erro_medio` | o erro médio de cada camada fica < 1e-6 (só o arredondamento do b' em float32) |
| `test_deq_relido` (×9) | o `deq` relido devolve exatamente `s·q` e o bias emitido; no `max`, os blocos de bias ficam iguais à origem |
| `test_w8a32_relido` (×2) | q, s e capabilities no `w8a32`; os bias são os mesmos do `deq` do mesmo método |

#### Arquivo 3 — artefatos

Saíram 3 novos: `deq_b8_row_gptq`, `deq_b6_row_gptq` e `deq_b4_row_gptq` (5508 B cada), mais o
`w8a32_b8_row_gptq` (1832 B). O tamanho é o mesmo do `max`, porque o formato é o mesmo.

| Artefato | `erro_pesos.max_rel_escala` | max \|Δa\| nas 32 obs do `reference.h` |
|---|---|---|
| `deq_b8_row` / `_gptq` | 0,50 / 1,38 | 2,97e-2 / 1,39e-2 |
| `deq_b6_row` / `_gptq` | 0,50 / 1,59 | 2,00e-1 / 8,55e-2 |
| `deq_b4_row` / `_gptq` | 0,50 / 1,54 | 2,13e-1 / 3,65e-1 |

Nas 32 obs do `reference.h`, o b4 `_gptq` tem um máximo pior. São poucas obs, e a métrica que conta é
a do conjunto de teste acima, onde a média é 3,3× melhor.

#### Arquivo 4 — contrato e READMEs

- **`CONTRATO.md`:**
  - §2: ids novos;
  - §3: `metodo` e `calibracao` no manifesto;
  - §4: os bias mudam no `_gptq`;
  - §5: o método `gptq_bc`;
  - §8: o oráculo de cada `w8a32_*` é o `deq` do mesmo método;
  - seeds de calibração 30000+.
  
  **Mudança de contrato: o Dev B precisa ser avisado.**
- **`w8a32/README.md`:** #2 (itens do refinamento), #4 (oráculo para os dois métodos), #8 e #11
  (rodar também nos `_gptq`).
- **`CLAUDE.md`:** ids e seeds.

### Como verificar

```bash
~/mestrado/.venv/bin/python -m pytest quantizacao/ptq          # 35 passam
~/mestrado/.venv/bin/python quantizacao/ptq/w8a32.py           # tabela de erro (inclui _gptq)
~/mestrado/.venv/bin/python quantizacao/ptq/w8a32.py --emit-deq --emit
```

Os `deq_*_gptq` rodam no kernel do firmware sem nenhuma mudança no RLtools. Comparei
`CheckpointPolicy(..., arm_opt=True)` com o NumPy nas 32 obs do `reference.h`: max |Δ| de 1,04e-6 (b8),
9,1e-7 (b6) e 1,18e-6 (b4).

---

## Referências

1. **Wu, H.; Judd, P.; Zhang, X.; Isaev, M.; Micikevicius, P.** *Integer Quantization for Deep
   Learning Inference: Principles and Empirical Evaluation.* arXiv:2004.09602, 2020.
   <https://arxiv.org/abs/2004.09602>. **Fonte direta do esquema usado:** scale quantization
   (§3.1.2, Eq. 6–8), faixa [−127, 127], max calibration (§3.4) e per-channel para pesos (§3.2, §4.1, §6).
2. **Nagel, M.; Fournarakis, M.; Amjad, R. A.; Bondarenko, Y.; van Baalen, M.; Blankevoort, T.**
   *A White Paper on Neural Network Quantization.* arXiv:2106.08295, 2021.
   <https://arxiv.org/abs/2106.08295>. Fundamentos: quantização uniforme (§2.2), simétrica (§2.2.1),
   granularidade (§2.2.3, §2.4.2), simulação/fake quant (§2.3), range setting min-max (§3.1).
3. **Krishnamoorthi, R.** *Quantizing deep convolutional networks for efficient inference: A
   whitepaper.* arXiv:1806.08342, 2018. <https://arxiv.org/abs/1806.08342>. Simétrica × assimétrica e
   per-channel para pesos; citado pelos dois anteriores como origem do termo "symmetric quantization".
4. **Jacob, B.; Kligys, S.; Chen, B.; Zhu, M.; Tang, M.; Howard, A.; Adam, H.; Kalenichenko, D.**
   *Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference.*
   CVPR 2018. arXiv:1712.05877. O esquema afim `r = S(q − Z)` (TFLite), do qual o simétrico é o caso `Z = 0`.
5. **Bennett, W. R.** *Spectra of Quantized Signals.* Bell System Technical Journal, 27(3), 1948.
   Modelo do erro de quantização uniforme (variância Δ²/12).
6. **Ferraro, S.; Van de Maele, T.; Mazzaglia, P.; Verbelen, T.; Dhoedt, B.** *Computational
   Optimization of Image-Based Reinforcement Learning for Robotics.* Sensors, 22(19), 7382, 2022.
   PTQ afim e QAT num agente de RL; a PTQ empata com o float (ou supera, no robô real) e a QAT não
   ganha (seção #2b). Cópia no repo: `sensors-22-07382-v2.pdf`.
7. **Nagel, M.; van Baalen, M.; Blankevoort, T.; Welling, M.** *Data-Free Quantization Through Weight
   Equalization and Bias Correction.* ICCV 2019. arXiv:1906.04721. **Bias correction.**
8. **Banner, R.; Nahshan, Y.; Soudry, D.** *Post-training 4-bit quantization of convolutional networks
   for rapid-deployment.* NeurIPS 2019. arXiv:1810.05723. Clip analítico (ACIQ) e correção do bias
   na PTQ.
9. **Frantar, E.; Ashkboos, S.; Hoefler, T.; Alistarh, D.** *GPTQ: Accurate Post-Training Quantization
   for Generative Pre-trained Transformers.* ICLR 2023. arXiv:2210.17323. **O algoritmo GPTQ.**
10. **Frantar, E.; Alistarh, D.** *Optimal Brain Compression: A Framework for Accurate Post-Training
    Quantization and Pruning.* NeurIPS 2022. arXiv:2208.11580. O OBQ, de onde o GPTQ sai.