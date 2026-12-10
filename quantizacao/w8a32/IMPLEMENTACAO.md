# W8A32 — o que foi feito em cada tarefa, e por quê

Diário técnico do W8A32. Cada atividade do [plano](README.md) tem aqui a teoria que ela usa, o que
foi implementado (arquivo a arquivo), as decisões tomadas e como conferir. O plano diz **o que**
fazer; este documento diz **como** foi feito e **por quê**. Ids, nomes e limiares vêm do
[contrato](../CONTRATO.md), que continua sendo a fonte de verdade.

Caminhos do RLtools são relativos a `rl-tools/include/rl_tools/`.

> **Política de origem.** As seções #2 a Z1 foram medidas na **`td3_s0`**. Em 28/11/2026 a origem
> passou a ser a **`td3_s1_40k`**, e os artefatos foram regerados (seção
> [Troca da política de origem](#troca-da-política-de-origem-td3_s0--td3_s1_40k), no fim). O código e
> a teoria não mudam; os números de cada seção são os da `td3_s0`.
>
> **Alvo.** As seções até Z1 tinham a MiniSTM32H743 (Cortex-M7) como alvo, e a análise de
> instruções da Fase 3b é do M7. Em 09/12/2026 o alvo principal passou a ser a **ESP32-S3** (seção
> [Troca do alvo](#troca-do-alvo-stm32h743--esp32-s3), no fim).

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

O ganho é de **memória**. O efeito na latência do Cortex-M7 será medido no #10/#11; qualquer que
seja, também é resultado da pesquisa. Num modelo pequeno como este, o kernel pesa pouco no tempo
total: no TensorFlow Lite Micro, o CMSIS-NN acelera mais de 4× um modelo de visão, mas só 25 % o
Hotword, *"because less time goes to the kernel calculations"* (David et al., MLSys 2021, §5.2).

### Mapa dos arquivos

| Lado | Arquivo | Tarefa | Papel |
|---|---|---|---|
| Python | `quantizacao/ptq/w8a32.py` | #2, #2b | quantiza (`max` e `gptq_bc`) e emite os artefatos (`float`, `deq_*`, `w8a32_b8_row[_gptq]`) |
| Python | `quantizacao/ptq/test_w8a32.py` | #2 | testes do quantizador e do emissor |
| Python | `quantizacao/ptq/test_kernel_w8a32.py` | #4 | oráculo: kernel real × `deq` |
| Python/C++ | `sim/balancer/evaluate.py`, `tools/policy_lib.cpp` | #4, #7 | `CheckpointPolicy(..., define=)` e o kernel W8A32 no `.so` |
| Dados | `quantizacao/artefatos/<id>/` | #2 | `checkpoint.h` + `artefato.json` (+ `reference.h` do Dev B) |
| Fork | `nn/capability/capability.h` | #3 | `Forward` ganha o 3º parâmetro `PARAMETER_TYPE` |
| Fork | `nn/parameters/quantized_w8a32.h` | #3 | o tipo `QuantizedW8A32` (pesos int8 + escalas) |
| Fork | `nn/layers/dense/operations_w8a32.h` | #4 | o `evaluate` da densa para esse tipo |

### Glossário

- **Escala (`s`):** o passo da grade de quantização. O peso real é aproximado por `s · q`.
- **`Q`:** o maior inteiro usado, `Q = 2^(b−1) − 1 = 127` em int8 (b = 8), o único caso do projeto.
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

1. **`deq_b8_{row,tensor}`:** o modelo quantizado expresso em float (W = s·q). Roda no kernel
   float que já existe, então o Dev B consegue medir o impacto no controle (#8) antes de o kernel
   W8A32 existir.
2. **`w8a32_b8_row`:** o modelo de verdade, com pesos `int8_t` e escalas. Só compila depois do
   #3/#4.

O artefato `float` é a cópia da origem. Ele existe para que o ambiente do Dev B trate todas as
políticas pelo mesmo caminho.

### Teoria

#### De onde vem a conta: o que os frameworks fazem e o que fazemos

A técnica do método `max` é a **quantização pós-treino (PTQ) uniforme simétrica dos pesos, em int8
restrito a [−127, 127], com a faixa pelo máximo e uma escala por canal de saída**. Ela não foi
inventada aqui: **é o esquema de pesos int8 do LiteRT (o antigo TensorFlow Lite) e do PyTorch.**
Por isso a conta é fundamentada pelos frameworks, e os artigos ficam para o que é próprio desta
metodologia (GPTQ + bias correction e a calibração, seção #2b).

Fontes (documentação e código conferidos em 18/11/2026):
- **LiteRT:** a especificação de quantização int8 e a página de PTQ; no código do TensorFlow, a
  `PortableSymmetricQuantizeFloats` (`portable_tensor_utils.cc`) e o `TfLiteRound` (`cppmath.h`);
- **PyTorch:** `torch/ao/quantization/observer.py` e `qconfig.py`, e o `quantize_val` de
  `AffineQuantizerBase.cpp`; no torchao, o `Int8WeightOnlyConfig` (`quant_api.py`);
- **com revisão por pares,** o survey de Hasanpour, Fafoutis e Roveri (IEEE AIoT 2025), que compara
  a quantização de 12 ferramentas (TFLite, PyTorch, ONNX Runtime, entre outras), e o survey de Li et
  al. (IJCNN 2024), para a teoria.

| Peça | LiteRT | PyTorch | Neste projeto |
|---|---|---|---|
| Quantizador | uniforme, `real = (q − z)·s` | uniforme | `Ŵ = s·q` (Li 2024 §II-A Eq. 1; Hasanpour §III Eq. 1–2) |
| Zero-point dos pesos | *"Weights are symmetric: forced to have zero-point equal to 0"* | `per_channel_symmetric` (x86/fbgemm), `per_tensor_symmetric` (qnnpack) | `Z = 0` |
| Granularidade | `FULLY_CONNECTED`: pesos *"per-axis (dim = 0)"*, uma escala por neurônio de saída | por canal (x86/fbgemm); torchao `PerRow()` | por linha (por tensor como comparação) |
| Faixa | `[-127, 127]`, sem o −128 | `qint8`; `[−127, 127]` nas variantes `..._range_neg_127_to_127` | `[−127, 127]` |
| Escala | `range / 127`, `range = max(\|min\|, \|max\|)` (`kScale = 127`) | `max(\|min\|, max) / ((qmax − qmin)/2)` = `/127` na faixa restrita | `max\|W\| / 127` |
| Tensor/linha toda zero | escala 1, `q = 0` | escala 1,0 | `s = 1`, `q = 0` |
| Arredondamento | `std::round` (empate para longe do zero) | `std::nearbyint` (empate para o par) | `np.rint` (empate para o par) |
| Ativações | int8 assimétricas por tensor | `quint8` assimétricas por tensor | float (é o A32) |
| Bias | int32, escala `s_in·s_w`, `z = 0` | int32 | float |

O Hasanpour (§VI) resume o padrão: 8 bits é *"the industry standard"*, e *"a common pattern is to
quantize weights symmetrically and activations asymmetrically"*. Sobre o bias: *"biases are often
left in higher precision formats such as int32 or float32"*.

**Conferido nos pesos da `td3_s0`.** A receita do `PortableSymmetricQuantizeFloats`, refeita em NumPy
(float32, `std::round`, clip ±127), dá **as mesmas escalas e os mesmos 2624 inteiros** que o
`quantize`, por linha e por tensor (`test_max_igual_litert`). O empate diferente (`std::round` ×
`rint`) só mudaria um peso com `W/s` exatamente em x,5, e isso não acontece nestes pesos.

A especificação do LiteRT remete a Jacob et al. (CVPR 2018, arXiv:1712.05877) para a aritmética.
O Jacob fica nas referências como **a origem do esquema**: é dele a escala que sai da soma
(`M = S1·S2/S3`, §2.2, Eq. 3–5), que o kernel do #4 também usa.

**W8A32 é quantização só dos pesos.** O torchao tem exatamente esse modo: o `Int8WeightOnlyConfig`
aplica *"int8 weight-only symmetric per-channel quantization to linear layers"*, com as ativações em
precisão cheia. O Hasanpour (§V-C) descreve o equivalente no PyTorch, *"dynamic PTQ (weights-only
quantization with float activations […])"*. O ganho é de **memória**, não de aritmética inteira. A
aritmética inteira (ativações int8, bias int32) é o W8A8, o *full integer* do LiteRT.

**O que é deste projeto, e não dos frameworks:**
- usar o modelo desquantizado em float (`deq`) como oráculo exato do kernel. O `deq` é a
  quantização simulada (*fake quantization*, Hasanpour §III), e medir o controle com ele é o que o
  QuaRL (§3.2) faz;
- calcular o `q` em float64 com o `s` já arredondado para float32 (o resultado é o mesmo do LiteRT,
  como conferido acima);
- o método `gptq_bc` (seção #2b): GPTQ seguido de bias correction, calibrados com entradas do modelo
  float. Nenhum framework faz isso no fluxo padrão; as fontes são os artigos (GPTQ §4; Nagel 2019
  §4.2; OBQ §2). A combinação é contribuição deste projeto, sustentada pelos resultados do #2b.

**Por que essa técnica e não outra.** É a que os frameworks usam para pesos int8, e é a mais simples
que funciona:
- **Em RL,** a PTQ int8 simples preserva o retorno da política na maioria dos casos avaliados por
  Krishnan et al. (QuaRL, TMLR 2022) e por Ferraro et al. (2022). O QuaRL (§3.2, Tab. 2) é o caso
  mais próximo deste:
  - quantiza políticas treinadas em fp32, inclusive MLPs de duas camadas ocultas (64) com DDPG, o
    antecessor do TD3, nos ambientes do Gym;
  - mede o erro como aqui no `deq`: quantiza e desquantiza (*"quantize them [...] and dequantization
    them to simulate quantization error"*);
  - reporta erro relativo médio de 2–5 % no retorno em int8 e fp16, com perdas maiores em casos
    isolados (DQN no Breakout: 214 → 78);
  - difere do esquema daqui em dois pontos: uma escala por tensor nas MLPs (por canal só nas
    convoluções) e ativações também quantizadas.
- **Em 8 bits,** a PTQ por min-max mantém *"commendable performance"* (Li 2024, §III-B); as técnicas
  de recuperação pesam mais em poucos bits.
- **Técnicas de refinamento** (bias correction, GPTQ) só entram depois de um diagnóstico: ver a
  seção #2b. A QAT está fora do escopo (decisão 7 do `CLAUDE.md`).

Ficar no método dos frameworks mantém a pergunta da pesquisa limpa: o efeito medido é o da
quantização padrão, não de um truque de recuperação.

As referências completas estão no fim deste documento.

#### Quantização simétrica uniforme

Para uma matriz de pesos `W` com `OUT` linhas (neurônios de saída) e `IN` colunas, em int8:

```
Q      = 2^(8−1) − 1 = 127
s_r    = max_c |W_rc| / Q                     (escala da linha r)
q_rc   = clip(rint(W_rc / s_r), −Q, Q)        (inteiro guardado em int8)
W_rc  ≈ s_r · q_rc
```

A grade tem `2Q + 1` pontos igualmente espaçados (passo `s_r`), simétricos em torno de zero, e o
maior |W| da linha cai exatamente em ±Q.

**Por que simétrica, sem zero-point.** Na quantização assimétrica, `W ≈ s·(q − z)`, e o `z` desloca
a grade para cobrir uma faixa não centrada. Pesos treinados são centrados em zero, então o `z` não
compra quase nada e custa um termo de correção no kernel. Por isso o LiteRT força `z = 0` nos
pesos, e o PyTorch usa esquemas simétricos para eles (tabela acima). O QuaRL (§3.2) também quantiza
políticas de RL sem zero-point. Sem ele, a conta da camada fica:

```
y_r = act( Σ_c (s_r·q_rc)·x_c + b_r ) = act( s_r · Σ_c q_rc·x_c + b_r )
```

O `s_r` sai da soma, e o kernel faz **uma** multiplicação pela escala por linha, não uma por
elemento. É exatamente o laço do `opt.h` com `(float)q` no lugar de `w`, e um `acc · s_r` antes do
bias.

**Por que [−127, 127] e não [−128, 127].** Com −128 a faixa ficaria assimétrica (o máximo negativo
teria um ponto a mais que o positivo) e a regra `s = max|W| / Q` deixaria de mapear os dois lados
igualmente. Perder um código de 256 não custa nada mensurável. É a faixa da especificação do
LiteRT.

**Arredondamento.** `np.rint` arredonda meio para o par (2,5 → 2; 3,5 → 4), como o
`std::nearbyint` do PyTorch, e é determinístico. Como os inteiros emitidos são a definição do
modelo, a regra só precisa ser fixa e documentada.

#### Quanto erra

Cada peso erra no máximo meio passo:

```
ε_rc = W_rc − s_r·q_rc,    |ε_rc| ≤ s_r / 2
```

Se o erro for tratado como uniforme em [−s/2, s/2], a variância é `s²/12`. Na pré-ativação de um
neurônio, o erro é `Σ_c ε_rc·x_c`: ele cresce com o tamanho do passo `s_r`, com o número de
entradas e com a magnitude da entrada `x`. Depois, a `tanh` satura e comprime parte dele, mas as
camadas seguintes propagam o resto. Por isso o impacto final só se mede na malha fechada (#8).

O projeto usa só int8, que é o que vai para a placa.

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

| Por linha | Por tensor |
|---|---|
| 8,2e-4 | 2,0e-3 |

Por tensor erra ≈ 2,4× mais.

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
| `quantize(W, gran)` | devolve `q` int8 `[OUT,IN]` e `s` float32 `[OUT]`. Calcula em float64, mas com o `s` já arredondado para float32. Linha toda zero → `s = 1`, `q = 0` |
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

Leitura:
- A primeira coluna fica ≤ 0,5 em todas as variantes: o erro nunca passa de meio passo, como a teoria
  manda.
- O erro na ação **não** é proporcional ao erro nos pesos. O erro máximo nos pesos é
  ≈ 2,85e-2, mas a ação muda até ≈ 3 % da faixa [−1, 1]. Por tensor, ela muda 3× mais.
- O efeito no controle só aparece na malha fechada, que é o #8 (Dev B). Esta tabela é só uma
  sanidade em 32 obs.

#### Arquivo 2 — `quantizacao/ptq/test_w8a32.py`

São 7 testes; nenhum suja `artefatos/`, porque os headers relidos vão para o `tmp_path`.

| Teste | Garante |
|---|---|
| `test_erro_meio_passo` (×2) | `\|W − s·q\| ≤ s/2` em todo elemento, com o `s` gravado e **sem folga**; o maior \|q\| é exatamente Q; no tensor, todas as escalas são iguais |
| `test_linha_zero` | linha toda zero → `s = 1`, `q = 0`; e −63,5 → −64 (`rint`, meio para o par) |
| `test_deq_relido` (×2) | o `deq` relido pelo `load_checkpoint` devolve **exatamente** `dequantize(q, s)` (o hexfloat é exato), os bias e as ativações de origem |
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
~/mestrado/embedded-rl/.venv/bin/python -m pytest quantizacao/ptq   # 19 passam
~/mestrado/embedded-rl/.venv/bin/python quantizacao/ptq/w8a32.py           # tabela de erro
~/mestrado/embedded-rl/.venv/bin/python quantizacao/ptq/w8a32.py --emit-deq --emit
cmp quantizacao/artefatos/float/checkpoint.h app/src/checkpoint.h
```

**Sanidade no fork (feita).** Os `deq` compilam e rodam no kernel do firmware sem mudança nenhuma no
RLtools. Comparei `CheckpointPolicy(<deq>/checkpoint.h, arm_opt=True)` (`-ffast-math -DHOST_ARM_OPT`,
kernel `opt.h`) com o `weights.forward` nas 32 obs do `reference.h`:

| Artefato | max \|Δ\| fork × NumPy |
|---|---|
| `deq_b8_row` | 1,0e-6 |

É o mesmo nível da política float (2,3e-6 no host-selftest). Portanto, o Dev B já pode rodar o #8.

O `w8a32_b8_row/checkpoint.h` **não** compila até o #3, porque o `quantized_w8a32.h` ainda não
existe. Isso é esperado; até lá ele é validado relendo-o em Python (`test_w8a32_relido`).

## #2b Refinamento da quantização: GPTQ + bias correction

**Situação:** concluída. O método `max` (seção #2) continua como linha de base. O refinado entra
como variante, com o sufixo `_gptq`: `deq_b8_row_gptq` e `w8a32_b8_row_gptq`.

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
- **De onde vem:** Nagel et al. (ICCV 2019), §4.2, Eq. 16–17, na versão empírica (com `E[x]` medido
  nos dados, §3.2 Eq. 1 e §4.2.1). Nenhum framework faz isso no fluxo padrão.
- **Limite:** ela corrige só a **média**; o que varia com `x` continua. A rede é não linear, e a
  média medida na rede float deixa de valer quando o erro é grande.

#### GPTQ

O GPTQ (Frantar et al., ICLR 2023) troca o objetivo: em vez de arredondar cada peso para o mais
perto, ele escolhe os inteiros que minimizam o erro **na saída da camada** nas entradas de calibração
`X` (N × IN):

```
min_Ŵ  ‖X·Wᵀ − X·Ŵᵀ‖²        (Ŵ restrito à grade s·q)
```

**As linhas são independentes.** Todas compartilham a mesma matriz `H = XᵀX` (IN × IN), que diz quais
entradas são grandes e quais andam juntas.

**A ideia vem do OBQ** (Frantar, Singh & Alistarh, 2022), que a deriva do Optimal Brain Surgeon. Ao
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
  por peso é trocado por um erro menor na saída;
- **a grade é simétrica.** O GPTQ usa a grade assimétrica min-max por linha (§5), mas o algoritmo
  assume só que a grade é *"fixed before the process"* (§3). Por isso vale para a grade do `max`;
- **a ordem das colunas é fixa,** como no Step 1 do artigo: a ordem gulosa do OBQ ganha pouco sobre
  uma ordem arbitrária;
- **sem os blocos *lazy batch*.** Eles só aceleram; com IN ≤ 32, o laço simples basta.

**As entradas de calibração vêm do modelo float, em todas as camadas.** Aqui o projeto difere do
GPTQ, que calibra cada bloco com as entradas do modelo já parcialmente quantizado (§5: *"not on the
layer inputs in the full precision model, but on the actual layer inputs in the already partially
quantized one"*). O AdaRound (Nagel et al., ICML 2020, §3.3) faz o mesmo e justifica: a versão
camada a camada com entradas float *"does not account for the quantization error introduced due to
the previous layers"*. Na Tab. 4 dele, a ResNet18 sobe de 66,56 % (camada a camada) para 68,37 %
(entradas quantizadas).

A escolha daqui também tem base:
- **OBQ** (Frantar, Singh & Alistarh, NeurIPS 2022, o trabalho que dá origem ao GPTQ), §2: *"We
  instead target independent compression of each layer"*, em contraste com os métodos sequenciais
  (AdaRound, AdaQuant, BRECQ). Os autores dizem que, *"after correcting basic statistics such as
  batchnorm"*, a versão independente *"performs on par to sequential ones for uniform
  quantization"* (§2), e o §6 mostra isso em 4 e 3 bits. O §3 (Eq. 2) define o problema de cada
  camada como `‖W X − Ŵ X‖²` sobre as entradas `X` da camada.
- O OBQ também aponta o custo da sequencial: o processo inteiro precisa ser refeito *"whenever we
  wish to change compression parameters of one layer"* (§2).
- **Nagel 2019,** §4.2.1: a bias correction sem dados tira o `E[x]` dos parâmetros de batch norm do
  modelo FP32, ou seja, da distribuição do modelo float.

Mantemos a versão independente por três motivos:
1. o critério de qualidade é a **fidelidade ao float** (ver a decisão em Resultados);
2. todas as variantes usam o **mesmo `X`**, então a comparação entre elas fica limpa e
   determinística;
3. é o mesmo princípio da bias correction do Nagel 2019.

A versão sequencial, com as entradas do modelo quantizado, fica como **refinamento possível**: a
literatura indica que ela erra menos, sobretudo em poucos bits.

**Ordem:** primeiro o GPTQ, depois a bias correction em cima do `Ŵ` do GPTQ.

### Resultados

**|Δa| contra o float nas obs de teste** (seeds 30010–30019):

| Variante (int8) | média | P99 | máx |
|---|---|---|---|
| `max` (o #2) | 2,60e-2 | 5,80e-2 | 1,52e-1 |
| assimétrica por linha (Jacob, com zero-point) | 1,92e-2 | 4,07e-2 | 1,22e-1 |
| clip por MSE (escala que minimiza ‖W − Ŵ‖²) | 2,71e-2 | 5,92e-2 | 1,52e-1 |
| `max` + bias correction | 8,59e-3 | 3,99e-2 | 1,34e-1 |
| GPTQ | 7,43e-3 | 2,29e-2 | 1,01e-1 |
| **GPTQ + bias correction (`gptq_bc`)** | **6,29e-3** | 2,38e-2 | **7,74e-2** |

Na média, o `gptq_bc` fica **≈ 4×** mais perto do float que o `max`.

**Malha fechada (V4)**, 100 episódios, seeds 10000–10099, forward em NumPy. É um diagnóstico; a
medição oficial é do Dev B, no #8, com o kernel real:

| Variante | sucesso | retorno | RMS θ (°) | \|x\| final | \|a\| médio |
|---|---|---|---|---|---|
| float | 0,88 | 854,2 | 4,54 | 0,434 | 0,381 |
| b8 `max` | 0,91 | 866,3 | 4,48 | 0,359 | 0,384 |
| b8 `max` + BC | 0,87 | 851,4 | 4,55 | 0,418 | 0,381 |
| b8 `gptq_bc` | 0,89 | 856,0 | 4,58 | 0,433 | 0,382 |

**Leitura: precisão não é o mesmo que resultado.**
- Tudo fica dentro do ruído estatístico. Com 100 episódios, o erro padrão do sucesso é
  √(0,88·0,12/100) ≈ 3 p.p. O `gptq_bc` é o que mais se parece com o float em **todas** as métricas.
- O `max` pontua um pouco acima do float (0,91 contra 0,88) e deriva menos (|x| final 0,36 contra
  0,43), ainda dentro do ruído. A explicação mais provável é o offset da camada de saída, que
  compensa por acaso a deriva de posição da política float.
- **É o mesmo "surprising" do Ferraro,** e o QuaRL viu o mesmo: em alguns casos (PPO no MsPacman), a
  política int8 pontua mais que a fp32, o que os autores atribuem a um ruído que regulariza (§3.2).
  Um ganho que vem de erro de arredondamento é sorte, não propriedade do método: com outra seed de
  treino, ele pode virar perda.

**Decisão.** O objetivo da pesquisa é medir o **impacto** da quantização, então o critério de
qualidade é a **fidelidade ao float**, e o `gptq_bc` é o método refinado. O `max` fica como linha de
base, e o achado (o erro de quantização é estruturado, um offset, não ruído branco) vai para a
dissertação.

**Técnicas avaliadas e descartadas:**

| Técnica | Por que não |
|---|---|
| Assimétrica (zero-point, Jacob 2018) | Muda o formato e o kernel (o termo `−z·Σx`), e ganha menos que a bias correction, que é grátis. Pesos treinados são quase simétricos: na camada 1, o passo assimétrico é 0,89 do simétrico (mediana por linha) |
| Clip por MSE | Em int8 não ganha nada: \|Δa\| médio 2,71e-2 contra 2,60e-2 do `max` (tabela acima) |
| QAT (Jacob 2018, Ferraro 2022) | Fora do escopo (decisão 7). O Ferraro não viu ganho sobre a PTQ |
| Última camada em float | A sequential monta todas as camadas com a mesma capability; misturar tipos exigiria mudar o RLtools |

### O que foi feito

#### Arquivo 1 — `quantizacao/ptq/w8a32.py`

| Função | O que faz |
|---|---|
| `calibration_inputs(layers, seed0=30000, episodes=10)` | roda a política float no `BalancerEnv` (via `evaluate.evaluate`) e devolve a entrada de cada camada, em float64 |
| `gptq(W, X)` | o algoritmo acima; devolve `(q, s)` com as escalas do `max` |
| `bias_correction(W, q, s, b, X)` | `b + (W − s·q)·mean(X)`, em float32 |
| `variant(layers, gran, metodo, xs)` | `[(q, s, b)]` por camada; `b = None` no `max` (bias da origem intacto) |
| `_emit_biases` | troca o `memory[]` dos 3 blocos `namespace biases` quando há correção |

A variante virou uma tupla `(q, s, b)`, e `emit_deq`/`emit_w8a32` gravam também os bias corrigidos.
No `max`, o texto dos bias não é tocado: os headers que já existiam saíram **byte a byte iguais**
(conferido com `sha1sum`).

A calibração é **determinística**: seeds fixas, e o `evaluate` não sorteia nada fora delas. O
manifesto registra `"metodo"` e `"calibracao": {"seed0": 30000, "episodios": 10}`.

#### Arquivo 2 — `quantizacao/ptq/test_w8a32.py`

São 16 testes (19 com os 3 do `weights.py`):

| Teste | Garante |
|---|---|
| `test_faixa_inteira` (×3) | `\|q\| ≤ 127` e escalas iguais às do `max`, nos dois métodos |
| `test_max_erro_meio_passo` (×2) | a garantia `≤ s/2` continua valendo no `max` |
| `test_max_igual_litert` (×2) | o `max` dá as mesmas escalas e os mesmos inteiros que o `PortableSymmetricQuantizeFloats` do TFLite/LiteRT, por linha e por tensor |
| `test_gptq_reduz_erro_na_saida` | o `gptq_bc` erra menos que o `max` na saída de **cada** camada, nas entradas de calibração |
| `test_bias_correction_zera_erro_medio` | o erro médio de cada camada fica < 1e-6 (só o arredondamento do b' em float32) |
| `test_deq_relido` (×3) | o `deq` relido devolve exatamente `s·q` e o bias emitido; no `max`, os blocos de bias ficam iguais à origem |
| `test_w8a32_relido` (×2) | q, s e capabilities no `w8a32`; os bias são os mesmos do `deq` do mesmo método |

#### Arquivo 3 — artefatos

Saíram 2 novos: `deq_b8_row_gptq` (5508 B) e `w8a32_b8_row_gptq` (1832 B). O tamanho é o mesmo do `max`, porque o formato é o mesmo.

| Artefato | `erro_pesos.max_rel_escala` | max \|Δa\| nas 32 obs do `reference.h` |
|---|---|---|
| `deq_b8_row` / `_gptq` | 0,50 / 1,38 | 2,97e-2 / 1,39e-2 |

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
~/mestrado/embedded-rl/.venv/bin/python -m pytest quantizacao/ptq   # 19 passam
~/mestrado/embedded-rl/.venv/bin/python quantizacao/ptq/w8a32.py           # tabela de erro (inclui _gptq)
~/mestrado/embedded-rl/.venv/bin/python quantizacao/ptq/w8a32.py --emit-deq --emit
```

Os `deq_*_gptq` rodam no kernel do firmware sem nenhuma mudança no RLtools. Comparei
`CheckpointPolicy(..., arm_opt=True)` com o NumPy nas 32 obs do `reference.h`: max |Δ| de 1,04e-6.

---

## #3 Tipo `QuantizedW8A32` no fork

Branch **`quantized`** do submódulo `rl-tools` (local, a partir de `b32d9985`). O #3 tem duas partes: a
capability passa a carregar o tipo de parâmetro (fase 1) e o tipo novo é criado (fase 2).

### Fase 1 — a capability carrega o `PARAMETER_TYPE`

#### Ideia

O tipo dos parâmetros de uma densa não é escolhido na densa. Ele vem da **capability**, um tag que
o modelo inteiro repassa para cada camada. Até aqui, a `Forward` fixava esse tipo em `Plain`, que
significa um tensor float para pesos e outro para bias. O W8A32 precisa de uma `Forward` que diga
"os pesos desta camada são `QuantizedW8A32`". A mudança é um 3º parâmetro de template, com default
`Plain`.

#### Teoria: como o tipo chega à densa

O caminho, de cima para baixo, no `checkpoint.h` da política:

1. `model_definition::CAPABILITY` é passada ao `sequential::Build`.
2. A sequential monta **cada** módulo da cadeia com a **sua** capability:
   `T_CONTENT::template Layer<CAPABILITY, INPUT_SHAPE>` (`nn_models/sequential/model.h:236`).
   O MLP e a `td3_sampling` recebem a mesma.
3. O MLP faz o mesmo com as 3 densas: `dense::Layer<…_CONFIG, CAPABILITY, …>` (`nn_models/mlp/network.h:51-53`).
4. A densa herda da capability (`struct Specification: T_CAPABILITY, T_CONFIG`,
   `nn/layers/dense/layer.h:51`), então `SPEC::PARAMETER_TYPE` é o da capability. Pesos e bias são
   declarados com `SPEC::PARAMETER_TYPE::template Instance<…>` (`layer.h:96-102`).

Consequências:

- **Todas as `Forward<true, true>` do header mudam juntas.** Se só a densa dissesse
  `QuantizedW8A32`, o MLP construiria as densas com a capability dele (`Plain`), e o `module = {…}`
  do header não casaria com o tipo esperado.
- **A `td3_sampling` recebe a capability quantizada e a ignora.** Ela não tem parâmetros, então não
  lê o `PARAMETER_TYPE`. No header, ela fica com `Forward<true, false>`, que é dela; o tipo que a
  sequential instancia usa a do modelo.
- **O default `Plain` preserva o que existe.** `Forward<D, C>` agora é o mesmo tipo que
  `Forward<D, C, Plain>`. O código do fork que cita `Forward<…>` (loops de TD3/SAC, persistência,
  `to_string` em `nn/capability/persist_code.h:12`) continua compilando e se comportando igual. Com um
  tipo diferente de `Plain`, o `to_string` não casa: a persistência em C++ de um modelo quantizado não
  existe, o que é esperado (o emissor é em Python, decisão do #2).
- **`CHANGE_PARAMETERS` preserva o tipo.** Ele troca `DYNAMIC_ALLOCATION`/`CONST` (é o que a
  persistência usa para gerar o header `CONST`). Antes, ele voltaria silenciosamente para `Plain`.
  Mesmo padrão da `Gradient`, que já carregava o seu `PARAMETER_TYPE`.

#### O que foi feito

`nn/capability/capability.h` (+4 −3):

```cpp
template <bool T_DYNAMIC_ALLOCATION=true, bool T_CONST=false, typename T_PARAMETER_TYPE=nn::parameters::Plain>
struct Forward{
    using PARAMETER_TYPE = T_PARAMETER_TYPE;                       // era: = nn::parameters::Plain
    ...
    using CHANGE_PARAMETERS = Forward<TT_DYNAMIC_ALLOCATION, TT_CONST, PARAMETER_TYPE>;  // preserva o tipo
};
```

A `Backward` não mudou: o W8A32 é só inferência.

#### Como verificar

- host-selftest float nas 3 variantes de flags: saída **idêntica** à de antes da mudança
  (`-O3`: abs_diff 4,17e-7, max 2,31e-6; `-ffast-math`: 5,98e-7 / 2,31e-6; `-ffast-math -DHOST_ARM_OPT`:
  5,53e-7 / 1,58e-6; todos PASS).
- Três `static_assert` num TU de teste: `Forward<true,true>` ≡ `Forward<true,true,Plain>`; o
  `PARAMETER_TYPE` é o passado; `CHANGE_PARAMETERS<false,false>` mantém o tipo.
- pytest: 29 passam.

### Fase 2 — o tipo `nn/parameters/quantized_w8a32.h`

#### Ideia

Um "tipo de parâmetro" do RLtools é uma struct com dois membros template:
`Specification<…>`, que descreve o tensor (tipo numérico, shape, grupo, **categoria**, alocação,
`CONST`), e `Instance<SPEC>`, que é o que a camada guarda. No `Plain`, o `Instance` é
`{ Tensor<float> parameters; }`, igual para pesos e bias. O `QuantizedW8A32` precisa de um
`Instance` diferente por **categoria**: pesos viram `{values int8, scales float}`, e o bias continua
`Plain`.

#### Teoria

**A categoria escolhe a forma.** A densa declara pesos e bias com o mesmo `PARAMETER_TYPE`, mas com
specs diferentes (`layer.h:96-102`): o `WEIGHTS_PARAMETER_SPEC` tem
`CATEGORY_TAG = categories::Weights` e shape `[OUT, IN]`; o `BIASES_PARAMETER_SPEC` tem
`categories::Biases` e shape `[OUT]`. O `Instance` é um **alias template** com
`conditional_t<is_same_v<CATEGORY_TAG, Biases>, Plain::Instance<SPEC>, WeightsInstance<SPEC>>`. A
escolha acontece em tempo de compilação, sem custo em tempo de execução.

**Por que aliases e não cópias.** Um alias é o **mesmo** tipo, não um parecido:

- `QuantizedW8A32::Specification<…>` ≡ `Plain::Specification<…>`. O header emitido declara
  `PARAMETER_SPEC = …Plain::Specification<…>` e ele é aceito tal como está.
- Para o bias, `QuantizedW8A32::Instance<SPEC>` ≡ `Plain::Instance<SPEC>`. Por isso o bloco `biases`
  do header W8A32 é **idêntico** ao do float (`…Plain::Instance<PARAMETER_SPEC> parameters = {…}`) e
  ainda assim é o tipo que a densa quantizada espera.

**Agregado `constexpr` e `.rodata`.** O header monta tudo com chaves:
`parameters = {values_memory::container, scales_memory::container}`. `WeightsInstance` não tem
construtor, então é um **agregado**: os membros são inicializados na ordem em que foram declarados.
Por isso a ordem `values`, `scales` é parte do contrato (§4). Cada `Tensor` `CONST` é só um ponteiro
para o `constexpr memory[]`. Os dados ficam em `.rodata` (Flash, no alvo) e o módulo inteiro tem
80 B de ponteiros, a mesma ideia do float.

**`scales` com o tipo de `Parameter` da policy.** O tipo da escala vem de
`TYPE_POLICY::GET<categories::Parameter>`, o mesmo que o `Plain` usa para pesos. Aqui é `float`.

**O que o tipo não tem.** Não há `malloc`, `init_weights`, gradiente ou `persist`. O W8A32 só é
usado em inferência sobre um checkpoint `CONST`. Se algum código tentar treinar ou salvar um modelo
quantizado, a compilação falha (não há `parameters` nos pesos), em vez de dar um resultado errado.

#### O que foi feito

`nn/parameters/quantized_w8a32.h` (novo, 40 linhas): inclui `<stdint.h>`, `tensor.h`, `typing.h` e
`parameters.h` por conta própria, porque o header emitido o inclui **antes** de todos os outros.

```cpp
struct QuantizedW8A32{
    template <7 parâmetros do Plain> using Specification = Plain::Specification<…>;
    template <typename SPEC> struct WeightsInstance{
        Tensor<tensor::Specification<int8_t, TI, [OUT,IN], DYN, RowMajorStride, CONST>> values;
        Tensor<tensor::Specification<float,  TI, [OUT],    DYN, RowMajorStride, CONST>> scales;
    };
    template <typename SPEC> using Instance =
        conditional_t<is_same_v<SPEC::CATEGORY_TAG, Biases>, Plain::Instance<SPEC>, WeightsInstance<SPEC>>;
};
```

#### Como verificar

TU de teste (os includes do host-selftest + o `checkpoint.h` do artefato, ainda sem `evaluate`),
compilado para `w8a32_b8_row` e `w8a32_b8_row_gptq`, com e sem
`-DRL_TOOLS_DISABLE_DYNAMIC_MEMORY_ALLOCATIONS`. Ele confirma:

- por `static_assert`: o `PARAMETER_TYPE` da densa é `QuantizedW8A32`; `values` é `int8_t`; `scales`
  é `float`; o bias é exatamente `Plain::Instance`;
- em tempo de execução, os valores lidos pelo módulo são os do header: `q[0][0..3] = -12 42 127 -122`,
  `s[0] = 0x1.0566cp-6`, `b[0] = 0x1.65a1dp+0` (no `_gptq`, os mesmos `q` e `s`, com
  `b[0] = 0x1.65b4bap+0`, o bias corrigido);
- `sizeof(policy::module) = 80 B`.

A compilação no Zephyr (Z1) fica para a fase 5, quando a `app/` passar a escolher o artefato.

---

## #4 `evaluate` W8A32 no fork

### Fase 3 — o kernel `nn/layers/dense/operations_w8a32.h`

#### Ideia

O mesmo laço do `opt.h` (o kernel float do firmware), com duas diferenças:

1. cada peso é um `int8_t`, convertido para float antes da multiplicação: `acc += (float)q · x`;
2. depois da soma da linha, multiplica pela escala da linha e só então soma o bias.

$$y_r = \mathrm{act}\Big(s_r \sum_c q_{rc}\,x_c + b_r\Big)$$

Por que tirar $s_r$ da soma: $\sum_c (s_r q_{rc}) x_c = s_r \sum_c q_{rc} x_c$. Uma multiplicação
por linha, em vez de uma por peso. A aritmética continua toda em float (A32). Só o armazenamento
dos pesos é int8.

#### Teoria: como o compilador escolhe este `evaluate`

Quem chama é sempre o mesmo `rlt::evaluate(device, policy::module, …)`. A sequential chama o MLP,
o MLP chama cada densa com `Tensor`, e a ponte (`operations_generic.h:362`) converte para `Matrix` e
chama `evaluate(device, layer, Matrix, Matrix, …)`. Nesse ponto há vários candidatos com o mesmo
nome. O C++ escolhe pela **ordenação parcial de templates**: ganha o mais especializado, isto é,
aquele cujos parâmetros sempre servem ao outro, mas não o contrário.

| Candidato | Device | Camada |
|---|---|---|
| genérico (`operations_generic.h:95`) | `DEVICE&` (qualquer) | `LayerForward<LAYER_SPEC>` (qualquer) |
| `opt.h:13` | `arm::OPT<DEV_SPEC>&` | `LayerForward<LAYER_SPEC>` (qualquer) |
| W8A32 nº 1 | `DEVICE&` (qualquer) | `LayerForward<Specification<CONFIG, Forward<D, C, QuantizedW8A32>, SHAPE>>` |
| W8A32 nº 2 | `arm::OPT<DEV_SPEC>&` | idem |

- **Host (`DefaultCPU`):** o nº 1 é mais especializado que o genérico na camada e igual no device,
  então ganha. O `operations_cpu.h` da densa é vazio, então o genérico é o único rival.
- **ARM sem o `opt.h` no TU:** o mesmo raciocínio.
- **ARM com o `opt.h` no mesmo TU:** o nº 1 é mais especializado na camada, e o `opt.h` no device.
  Nenhum vence nos dois, então a chamada seria **ambígua** e não compilaria. O nº 2 é mais
  especializado que os dois em tudo e desfaz o empate. É por isso que são **dois overloads** com o
  mesmo corpo, e por isso o contrato diz para incluir este header no lugar do `opt.h`.

Uma camada `Plain` não casa com o padrão `Forward<D, C, QuantizedW8A32>`. Então, num TU que inclua o
kernel W8A32, as densas float continuam indo para o genérico ou para o `opt.h`. Ao contrário, se o
W8A32 não fosse escolhido para uma camada quantizada, a compilação falharia: o genérico e o `opt.h`
leem `layer.weights.parameters`, que não existe no `WeightsInstance`. Não há como cair no kernel
errado em silêncio.

**A ordem das contas é a do `opt.h`:** `acc = 0`, 4 produtos por volta (desenrolado 4×, sem
intrínsecas), o resto, `+ bias`, a mesma `activation<DEVICE::SPEC::MATH, …>` (a `FAST_TANH` Padé nas
ocultas). O que muda é a conversão `(float)q` e o `· s_r`. Assim, uma diferença de latência entre
float e W8A32 vem da quantização, não de outro formato de laço.

**O que esperar no Cortex-M7.** Por peso, o float faz `VLDR` + `VFMA`. O W8A32 faz `LDRSB` (carrega
o int8 com sinal), `VMOV` + `VCVT.F32.S32` (int → float) e `VFMA`. São mais instruções por peso, e
o M7 sem SIMD não ganha nada com o int8 na conta. O ganho é de memória (1312 B em vez de 5248 B nos
pesos), e o efeito na latência será medido no #10/#11.

#### O que foi feito

`nn/layers/dense/operations_w8a32.h` (novo, 70 linhas):

- `nn::layers::dense::w8a32::evaluate<DEVICE>(layer, input, output)`: o corpo, com os mesmos
  `static_assert` do `opt.h` (layout row-major, `COL_PITCH == 1`, stride de coluna 1 nos `values`);
- dois `rl_tools::evaluate` de uma linha cada (nº 1 e nº 2 da tabela), que só chamam o corpo;
- inclui `operations_generic.h`, `quantized_w8a32.h` e `devices/arm.h` (este só declara tipos e
  compila também no host).

#### Como verificar

Um TU de teste avalia a política nas 32 obs do `app/src/reference.h` e imprime as ações. Ele foi
compilado para o `w8a32_b8_row` (com o kernel novo) e para o `deq_b8_row` (kernel float, com o mesmo
`s·q` em float32):

| Comparação | max \|Δ\| |
|---|---|
| `w8a32` × `deq`, `DefaultCPU` (`-O3`) | 2,22e-6 |
| `w8a32` × `deq`, `arm::OPT` (`-O3 -ffast-math -DHOST_ARM_OPT`) | 1,17e-6 |
| idem, com `opt.h` **e** `operations_w8a32.h` no mesmo TU (testa o overload nº 2) | 1,17e-6 |
| `w8a32` `arm::OPT` × `w8a32` `DefaultCPU` | 1,31e-6 |

Todas ficam abaixo do limiar do oráculo (1e-5). A diferença que sobra é o arredondamento float de
$s\sum qx$ contra $\sum (sq)x$: no `deq`, `s·q` foi arredondado para float32 peso a peso; no kernel,
a escala entra uma vez por linha. O oráculo oficial (1000 obs aleatórias, os dois métodos, as duas
flags) é a fase 4.

### Fase 3b — de onde vem a equação do `evaluate` e o que ele garante

Antes do oráculo, a equação do kernel foi conferida nos artigos e a sua aritmética foi medida, para
decidir se o `evaluate` precisava de melhorias.

#### Onde o `evaluate` entra

`evaluate` é a função de inferência do RLtools: uma função livre por tipo de módulo, escolhida pelo
compilador (sem classe base nem `virtual`). A política chama uma vez, e a chamada desce:

```
evaluate(sequential) → evaluate(MLP) → evaluate(densa, Tensor)   operations_generic.h:362 (ponte)
                                        └→ evaluate(densa, Matrix) ← genérico, opt.h ou o W8A32
                     → evaluate(td3_sampling)                    clamp; sem ruído em Mode<Evaluation>
```

Só o último nível conhece o tipo dos pesos. Por isso o W8A32 não mexe no MLP, na sequential nem em
quem chama (`policy.cpp`, `policy_lib.cpp`). A assinatura de 7 argumentos (com `Buffer`, `rng` e
`mode`, que a densa não usa) é a da família, para que a ponte encontre o overload.

#### A equação, passo a passo

1. **O esquema afim** (Jacob et al. 2018, §2.1, Eq. 1): $r = S(q - Z)$, com a escala $S$ real e o
   zero-point $Z$ inteiro. É o mesmo nas duas revisões (Hasanpour 2025, Eq. 2: $\hat x = s(x_{int} - z)$;
   Li 2024, Eq. 1).
2. **Pesos simétricos, $Z = 0$**: $W \approx s\,q$. É o que o TFLite faz nos pesos (Hasanpour §V-A:
   *"weights are typically quantized symmetrically (zero-point at 0) on a per-channel basis"*). A
   justificativa está na seção #2.
3. **O produto matricial em função de $q$** (Jacob §2.2, Eq. 2–3): substituindo $r = S(q - Z)$ nas
   duas matrizes, $S_3(q_3 - Z_3) = \sum_j S_1(q_1 - Z_1)\,S_2(q_2 - Z_2)$. As escalas são constantes
   na soma e **saem dela**. A partir daí, o Jacob quantiza também a saída e a entrada (Eq. 4–11:
   multiplicador $M = S_1S_2/S_3$, ponto fixo, bias int32, requantização). Isso é o **W8A8**.
4. **No W8A32 a entrada não é quantizada.** A entrada continua real ($r_2 = x$, float), e a saída
   também. Com $Z_1 = 0$, sobra:

   $$y_r = \sum_c (s\,q_{rc})\,x_c + b_r = s \sum_c q_{rc}\,x_c + b_r$$

   Não há $S_2$, $Z_2$, $M$, nem bias int32: toda a maquinaria inteira do Jacob fica para o W8A8.
5. **Uma escala por linha.** O Jacob usa uma escala por tensor. Com uma por canal de saída
   (Krishnamoorthi 2018, citado pelo DFQ §2; Hasanpour §III, *"per-channel quantization assigns
   distinct scales to each output channel"*), $s_r$ depende só da linha $r$. Ele é constante na soma
   em $c$, então sai dela pela distributividade:
   $\sum_c (s_r q_{rc}) x_c = s_r \sum_c q_{rc} x_c$. Esta é a equação do kernel.
6. **Custo da escala por linha.** O DFQ (§2) aponta que a escala por canal *"is not supported on all
   hardware"* e tem custo extra. Isso vale para kernels **inteiros**, em que o multiplicador $M$ de
   requantização passa a ser por canal. No W8A32, por tensor ou por linha, o kernel faz a mesma
   multiplicação float por linha, então a escala por linha **não custa nada a mais**.
7. **O que a equação não muda.** Ela é uma **identidade algébrica** com o modelo `deq`
   ($W_{deq} = s\,q$ em float): os dois descrevem o mesmo modelo quantizado. O erro **de
   quantização** ($W - s\,q$, no máximo $s/2$ por peso, variância $\Delta^2/12$ no modelo de ruído
   aditivo de Gray & Neuhoff 1998, §II) está todo nos inteiros e escalas emitidos pelo #2. O kernel
   não o aumenta nem o reduz. Gray & Neuhoff lembram que esse "ruído" *"is in fact dependent on the
   signal"*: ele é determinístico. É por isso que, na camada de saída, ele se soma num **offset**
   (seção #2b e `resultados/deq_row_x_gptq/`), e a bias correction (Nagel 2019, §4.2) o remove.

#### A aritmética: o que o IEEE 754 garante

O kernel só introduz erro de **arredondamento de float32**. Três regras do IEEE 754-2019 delimitam
esse erro:

- **`(float)q` é exato** (§5.4.2, `convertFromInt`: *"integral values are converted exactly […]
  whenever the value is representable"*). Com |q| ≤ 127 < 2²⁴, todo int8 cabe na mantissa do float32.
  Conferido para os 255 valores. A conversão não perde nada.
- **FMA arredonda uma vez** (§5.4.1, `fusedMultiplyAdd`: *"rounding only once"*). O `acc += q·x` vira
  `VFMA` no M7, como o `acc += w·x` do float.
- **Reordenar somas muda o resultado** (§10.4, *"literal meaning"*: as leis associativa e
  distributiva só podem ser aplicadas *"when they preserve numerical results"*). O `-ffast-math` do
  firmware libera essa reordenação. É por isso que `DefaultCPU`, `arm::OPT` e `deq` diferem entre si
  em ~1e-6, e por isso o oráculo tem tolerância (1e-5) em vez de exigir igualdade.

Cota clássica do erro de uma soma de $n$ produtos em float, mais a escala e o bias:
$|\hat y - y| \le \gamma_{n+2}\,(s\,\textstyle\sum_c |q_c x_c| + |b|)$, com
$\gamma_k = k u/(1 - k u)$ e $u = 2^{-24}$.

**Medido** nas 32 obs do `reference.h`: o laço do kernel e o do `opt.h` foram reproduzidos em float32,
na mesma ordem e sem FMA, e comparados com a conta exata em float64:

| Camada | n | \|kernel − exato\| máx | cota | \|deq − exato\| máx | \|deq − float\| máx (erro de quantização) |
|---|---|---|---|---|---|
| 0 (8 → 32) | 8 | 2,6e-7 | 1,8e-6 | 2,0e-7 | 1,3e-2 |
| 1 (32 → 32) | 32 | 3,2e-6 | 5,7e-5 | 3,7e-6 | 5,5e-2 |
| 2 (32 → 1) | 32 | 9,7e-7 | 5,8e-5 | 1,4e-6 | 3,8e-2 |

(Pré-ativações, antes da `tanh`.) Leitura:

- o kernel fica abaixo da cota em todos os neurônios e todas as obs;
- o kernel e o `deq` erram o **mesmo tanto** em relação à conta exata. Nenhum dos dois é a "verdade";
  os dois são aproximações float32 do mesmo modelo. Por isso o critério do oráculo é uma tolerância;
- o erro de arredondamento é **10⁴–10⁵× menor** que o erro de quantização. A diferença de controle
  entre float e W8A32 vem da quantização, não do kernel.

#### O que o M7 executa

Compilado com o `arm-zephyr-eabi-g++` do Zephyr SDK 0.17.0 e as flags do firmware
(`-O3 -ffast-math -mcpu=cortex-m7 -mfpu=fpv5-d16 -mfloat-abi=hard`), só a inferência:

| | `deq` (`opt.h`) | `w8a32` |
|---|---|---|
| Por peso, no laço | `vldr` (w) + `vldr` (x) + `vfma` | `ldrsb.w` (q) + `vmov` (int → FPU) + `vcvt.f32.s32` + `vldr` (x) + `vfma` |
| Instruções por peso | 3 | 5 |
| Pesos no objeto (`.rodata`) | 5376 B | 1792 B |

A conversão `ldrsb` + `vmov` + `vcvt` é o preço do int8 no M7 sem SIMD. O M7 emite duas instruções
por ciclo, então 5/3 não é a razão de tempo. A latência real é medida no #10/#11.

#### Precisa de melhorias?

| Aspecto | Veredito |
|---|---|
| Equação | **Nenhuma mudança.** É a identidade $\sum (s q) x = s \sum q x$, a mesma do `deq` |
| Ordem das contas | **Nenhuma mudança.** É a do `opt.h` (decisão 1 do `CLAUDE.md`) |
| Robustez | **Feito:** o corpo anda nas escalas e no bias com `scale++`/`bias++`, supondo memória contígua, mas só os `values` tinham `static_assert` de stride. Acrescentados `STRIDE::GET<0> == 1` para `scales` e `biases` (o `opt.h` já tem o do bias). Código gerado no M7 idêntico; só compila em mais casos errados |
| Velocidade: tabela int8 → float (256 floats), `LDR` de 4 int8 por vez, `SMLAD` | **Não agora.** Mudam o formato do laço em relação ao float e misturam o efeito do kernel com o da quantização (decisão 1). O Jacob (§2.1) evita tabelas por desempenharem mal em SIMD. Ficam como hipóteses, se o #10 mostrar que a conversão pesa |
| "Hybrid" do TFLite / quantização dinâmica do PyTorch | **Fora do W8A32.** Quantizam a ativação em tempo de execução e acumulam em int32: é um W8A8 dinâmico. Trabalho futuro |

Sobre as fontes: o artigo da Integration VLSI (Bel Haj Salah et al. 2025) escreve a desquantização
como $x = S\,q(x) + Z$ (Eq. 4), o que não é a inversa da sua própria Eq. 1, $q = \mathrm{round}((x - Z)/S)$.
Por isso ele não é citado para a fórmula; a referência é o Jacob.

**Como verificar:** as 5 variantes do TU da fase 3 recompilam com os asserts novos e dão os mesmos
max |Δ| (2,22e-6, 1,17e-6, 1,17e-6, 1,31e-6); o `objdump` do objeto M7 é igual ao de antes dos
asserts; pytest: 29 passam.

### Fase 4 — o oráculo do kernel (aceite do #4)

#### Ideia

O oráculo responde a uma pergunta só: **o kernel W8A32 calcula o modelo quantizado?** O modelo
quantizado já existe em float, no artefato `deq` (W = s·q), e roda no kernel float, que já foi
validado na placa. Se o `w8a32_*` e o `deq` do mesmo método derem a mesma ação, a menos do
arredondamento de float32 (Fase 3b: ≲ 4e-6), o kernel está certo. O limiar é 1e-5 (contrato §8).

O teste usa o **kernel real** do fork, compilado num `.so` pelo `CheckpointPolicy`, e não uma
reimplementação em Python (decisão 5 do `CLAUDE.md`).

#### O que foi feito

| Arquivo | Mudança |
|---|---|
| `sim/balancer/tools/policy_lib.cpp` | com `-DPOLICY_W8A32`, inclui `operations_w8a32.h`. Ele é **acrescentado** ao kernel float (`opt.h` ou `operations_cpu.h`), não o substitui: os dois convivem graças ao overload `arm::OPT&` (fase 3, caso "misturado"). +3 linhas |
| `sim/balancer/evaluate.py` | `CheckpointPolicy(path, arm_opt=False, define=None)`: o `define` do `artefato.json` vira `-D<define>`. O nome do `.so` passa a ser `policy_<sha1>[_arm][_<define>].so`, com o sha1 do **checkpoint + `policy_lib.cpp` + `operations_w8a32.h`** (antes, só do checkpoint) |
| `quantizacao/ptq/test_kernel_w8a32.py` | o oráculo: 2 pares × 2 flags, 1032 obs, max \|Δ\| ≤ 1e-5 |

**Por que mudar a chave do cache.** O `CheckpointPolicy` só compila se o `.so` com aquele nome ainda
não existe. Com o nome dependendo só do checkpoint, editar o kernel não mudaria o nome, e o teste
continuaria passando com o `.so` **antigo**: um oráculo que nunca vê o código novo. Agora qualquer
mudança no kernel ou no `policy_lib.cpp` gera outro nome e força a recompilação. Efeito colateral
aceito: os `.so` float/`deq` também são recompilados quando o kernel W8A32 muda, mesmo sem usá-lo
(é 1 s por `.so`).

**As observações.** São as 32 do `reference.h` (estado real do robô) mais 1000 aleatórias, sorteadas
na faixa das obs reais alargada 1× para cada lado, o mesmo gerador do `test_weights.py`
(`default_rng(0)`). As aleatórias cobrem pré-ativações fora da faixa de operação, inclusive a
saturação da `FAST_TANH` (clamp ±3). O gerador do NumPy é independente das seeds de ambiente do
contrato (10000+, 20000, 30000+).

#### Resultado

| Par | Device | max \|Δ\| | média \|Δ\| |
|---|---|---|---|
| `w8a32_b8_row` × `deq_b8_row` | `DefaultCPU` (`-O3`) | 3,07e-6 | 3,90e-7 |
| `w8a32_b8_row` × `deq_b8_row` | `arm_opt` (`-O3 -ffast-math -DHOST_ARM_OPT`) | 3,10e-6 | 2,28e-7 |
| `w8a32_b8_row_gptq` × `deq_b8_row_gptq` | `DefaultCPU` | 3,87e-6 | 4,03e-7 |
| `w8a32_b8_row_gptq` × `deq_b8_row_gptq` | `arm_opt` | 3,70e-6 | 2,50e-7 |

Todos abaixo de 1e-5. O máximo (≈ 3–4e-6) é maior que nas 32 obs da fase 3 (≤ 2,2e-6) porque as obs
aleatórias levam a pré-ativações maiores, e o erro de arredondamento cresce com $\sum|s\,q\,x|$
(cota da Fase 3b).

**O oráculo detecta um kernel errado.** Teste de mutação: numa cópia do `include` do fork (no
scratchpad, via `RLTOOLS_INCLUDE`), o `+ *bias++` do kernel foi trocado por `- *bias++`. Os 4 casos
falharam com max |Δ| = 2,0 (a ação foi para o lado oposto), e o `.so` ganhou outro hash
(`b1adf9dc375e` em vez de `c7988c92d525`), o que confirma a chave nova do cache. Os `.so` mutantes
foram apagados.

#### Como verificar

```bash
~/mestrado/.venv/bin/python -m pytest -s quantizacao/ptq/test_kernel_w8a32.py   # 4 passam, imprime max |Δ|
~/mestrado/.venv/bin/python -m pytest -q quantizacao/ptq sim/balancer/tests     # 33 passam
```

---

## #7 (parte) `reference.h` por artefato — Fase 5

Adiantado do Dev B, porque o self-test do W8A32 (native_sim, fase 6) precisa dele. O
`POLICY_ARTIFACT` (contrato §7) **não** foi feito nesta etapa, por decisão do usuário.

### Ideia

O `reference.h` é o **gabarito do self-test**: 32 pares (observação → ação esperada) que o firmware
recalcula e compara (`policy_selftest()` em `app/src/policy.cpp`; PASS se a média de |Δ| < 1e-5).
Ele detecta, sem o robô, erro de compilação para o alvo, de flags, de kernel ou de pesos na Flash.

O atual (`app/src/reference.h`) é o gabarito da política **float**. O W8A32 difere dela em ~1,7e-2
na ação (erro de quantização, medido abaixo), então contra ele o W8A32 daria FAIL sem ter bug
nenhum. Cada artefato precisa do seu gabarito (contrato §6):

- **entradas iguais para todos:** as 32 obs do episódio seed 20000 controlado pela float, que são as
  do `app/src/reference.h`. Reaproveitá-las dá as mesmas obs bit a bit, sem refazer o rollout;
- **saída do próprio artefato:** `CheckpointPolicy(..., arm_opt=True, define=<artefato.json>)`, isto
  é, o kernel do firmware (`arm::OPT`, `-O3 -ffast-math`) compilado no host;
- `artifact[] = "<id>"` a mais no header, para o relatório dizer o que está sendo testado.

### O que foi feito

`quantizacao/validacao/referencia.py` (novo): gera `quantizacao/artefatos/<id>/reference.h` para
todos os artefatos, ou só para os ids passados na linha de comando. O formato é o do
`write_reference` (`sim/balancer/train_td3.py:82`), mas a função não é reaproveitada: ela faz o
próprio rollout com a política que recebe (aqui as obs vêm da float e a ação do artefato), e o
módulo importa o pip `rltools` no topo.

**Conferência do float** (contrato §6, "tem de bater com o atual"). O `app/src/reference.h` foi
gerado pelo pip `rltools` (outro kernel, sem `-ffast-math`), então não dá byte a byte. O critério é o
do `test_weights.py` para "o mesmo float por caminhos diferentes": média < 1e-6 e max < 5e-6.
Primeiro tentei max ≤ 1e-6, que é apertado demais: o próprio host-selftest `arm::OPT` contra esse
arquivo já dá max 1,58e-6.

### Resultado

Ação de cada artefato contra a da float (`app/src/reference.h`), nas 32 obs:

| Artefato | média \|Δ\| | max \|Δ\| |
|---|---|---|
| `float` | 5,35e-7 | 1,82e-6 |
| `deq_b8_row` = `w8a32_b8_row` | 1,74e-2 | 2,97e-2 |
| `deq_b8_row_gptq` = `w8a32_b8_row_gptq` | 5,66e-3 | 1,39e-2 |
| `deq_b8_tensor` | 6,44e-2 | 9,93e-2 |

As colunas dos `w8a32_*` repetem as do `deq` do mesmo método até a 3ª casa, como o oráculo da fase 4
previa. O `gptq_bc` fica ≈ 3× mais perto da float que o `max`, e o por tensor ≈ 4× mais longe.

**Self-test contra o próprio gabarito** (host-selftest copiado para o scratchpad com os includes do
artefato; o do repo não foi alterado):

| Artefato | `DefaultCPU` média / max | `arm::OPT` (`-ffast-math`) média / max |
|---|---|---|
| `float` | 4,8e-7 / 1,1e-6 PASS | 2,0e-7 / 6,0e-7 PASS |
| `deq_b8_row` | 7,0e-7 / 2,1e-6 PASS | 2,5e-7 / 1,1e-6 PASS |
| `w8a32_b8_row` | 3,9e-7 / 1,3e-6 PASS | **0 / 0** PASS |
| `w8a32_b8_row_gptq` | 4,6e-7 / 1,2e-6 PASS | **0 / 0** PASS |

No `arm::OPT`, os `w8a32_*` batem **bit a bit**: o gabarito saiu do mesmo código, device e flags.
Nos `float`/`deq` sobra ~2e-7, porque o mesmo fonte compilado como `.so` (`-fPIC`) e como
executável pode ter a soma reordenada de forma diferente sob `-ffast-math` (Fase 3b, IEEE 754
§10.4). Está bem abaixo do limiar.

### Como verificar

```bash
~/mestrado/.venv/bin/python quantizacao/validacao/referencia.py   # regera os 6; falha se o float não bater
```

---

## Z1 — self-test float × W8A32 no native_sim (Fase 6)

Resultados, método e leitura completos em
[`../resultados/native_sim/README.md`](../resultados/native_sim/README.md). Aqui fica o que importa
para o #3/#4.

### Como o artefato entra no build

Sem o `POLICY_ARTIFACT`, o script `quantizacao/resultados/native_sim/rodar.py` monta uma `app/` por
artefato em `build/app_<id>/` (ignorado pelo git):

1. copia a `app/` do repo;
2. troca `src/checkpoint.h` e `src/reference.h` pelos do artefato;
3. no `CMakeLists.txt`, troca `${CMAKE_CURRENT_LIST_DIR}/..` pelo caminho do repo, para o módulo
   `rltools-module` e o `BOARD_ROOT` continuarem resolvendo fora do lugar original;
4. no W8A32 (`define = POLICY_W8A32`), acrescenta o include do `operations_w8a32.h` logo depois do
   `opt.h` no `policy.cpp` da cópia. Os dois convivem pelo overload `arm::OPT&` (fase 3).

Compila com o `west` do workspace `~/mestrado/embedded-rl` (Zephyr `434233e9`, o mesmo do
`west.yml`), roda o `zephyr.exe` e lê o relatório.

### Resultado

| | `float` | `w8a32_b8_row` | `w8a32_b8_row_gptq` |
|---|---|---|---|
| self-test (média / max \|Δ\|) | PASS, 1,98e-7 / 5,96e-7 | PASS, 0 / 0 | PASS, 0 / 0 |
| arrays da política em `.rodata` | 5376 B | 1792 B | 1792 B |

- O `checkpoint.h` W8A32 **compila no Zephyr** com `RL_TOOLS_DISABLE_DYNAMIC_MEMORY_ALLOCATIONS`, o
  que fecha o último item do #3.
- O float, agora contra o gabarito gerado pelo kernel do firmware, dá 1,98e-7. Contra o
  `app/src/reference.h` antigo, que veio do pip, dava 5,5e-7.
- **Armadilha de medida:** no x86-64 o código da política triplica (o gcc vetoriza o int8 → float
  com SSE2), mas no M7 ele cresce só ≈ 300 B (Fase 3b). O tamanho de código e a latência se medem
  na placa (#10), não no native_sim.

---

## Troca da política de origem: `td3_s0` → `td3_s1_40k`

### Por quê

Um treino novo (seed 1, `--extrack-checkpoints`) teve o pico de retorno no passo 40 000 e piorou até
o fim (300 000). O checkpoint do pico foi escolhido em 100 episódios nas seeds **40000+**, uma faixa
nova de **seleção**, separada das de avaliação (10000+), para que a política não seja escolhida e
avaliada nos mesmos episódios. Detalhes em `sim/balancer/out/td3_s1_40k/ORIGEM.md`.

| seeds 10000–10099, `arm_opt` | sucesso | retorno | rms θ | \|x\| final | \|a\| médio |
|---|---|---|---|---|---|
| `td3_s0` | 0,88 | 854,4 | 4,53° | 0,430 | 0,380 |
| `td3_s1_40k` | **0,98** | **945,9** | **3,82°** | **0,209** | **0,320** |

### O que foi regerado

1. `sim/balancer/out/td3_s1_40k/`: `checkpoint.h` (passo 40 000), `reference.h` (`write_reference`,
   seed 20000, ações via `CheckpointPolicy(arm_opt=True)`), `eval.json`, `config.json`, `ORIGEM.md`.
2. `app/src/checkpoint.h` e `reference.h` ← essa run (sha1 `b574e1fe797d`).
3. Nome da run num lugar só: `RUN` em `quantizacao/ptq/weights.py`, usado pelo manifesto
   (`w8a32.py`) e pelo `referencia.py` (antes, `"td3_s0"` estava fixo nos dois).
4. Os 6 artefatos (`w8a32.py --emit-deq --emit`) e os seus `reference.h` (`referencia.py`).
5. Contrato §1 e §3, `CLAUDE.md` (linhas de base), READMEs de resultados.

A estrutura do `checkpoint.h` é idêntica à da `td3_s0` (só mudam os `memory[]`), então o emissor do
#2 funcionou sem mudança.

### Os números com a política nova

| | `td3_s0` | `td3_s1_40k` |
|---|---|---|
| max \|W − s·q\| (`max`, por linha) | 2,8e-2 | 7,5e-3 |
| \|ação − float\| máx, 32 obs: `max` / `gptq_bc` / por tensor | 3,0e-2 / 1,4e-2 / 9,9e-2 | 1,5e-3 / 3,6e-3 / 3,4e-3 |
| oráculo do kernel (max \|Δ\|, 4 combinações) | ≤ 3,9e-6 | ≤ 4,5e-7 |
| host-selftest float (`-O3`, abs_diff) | 4,2e-7 | 7,5e-8 |
| native_sim: float / W8A32 | PASS 2,0e-7 / PASS 0 | PASS 3,2e-8 / PASS 0 |
| malha fechada (300 ep.): `max` × float | +3,7 p.p. (p = 0,007) | +0,0 p.p., Δretorno −0,03 % |
| malha fechada (300 ep.): `gptq_bc` × float | +0,3 p.p. | +0,3 p.p., Δretorno +0,06 % |

**O que muda nas conclusões:**

- **O offset do `max` na `td3_s0` era da política, não do método.** Na `td3_s1_40k`, o `max` empata
  com a float. A leitura do #2b ("sorte do arredondamento") se confirma.
- **O `gptq_bc` não é melhor em geral.** Nesta política, ele erra mais que o `max` na ação (3,6e-3
  contra 1,5e-3), embora erre menos na saída de cada camada nas entradas de calibração (o teste do
  #2b continua passando). O GPTQ minimiza o erro **por camada**, e a composição das 3 camadas, com a
  não linearidade entre elas, pode inverter a ordem. Em malha fechada, os dois empatam. Para
  afirmar que um método é superior, faltam mais políticas.
- **O kernel e o tipo não mudam.** Oráculo, self-test e native_sim passam com folga maior, porque os
  pesos são menores e o erro de arredondamento escala com $\sum|s\,q\,x|$ (Fase 3b).

### Como verificar

```bash
~/mestrado/.venv/bin/python quantizacao/ptq/weights.py                    # NumPy × reference.h novo
~/mestrado/.venv/bin/python quantizacao/ptq/w8a32.py                      # tabela de erro
~/mestrado/.venv/bin/python -m pytest -q quantizacao/ptq sim/balancer/tests   # 33 passam
~/mestrado/.venv/bin/python quantizacao/resultados/native_sim/rodar.py
~/mestrado/.venv/bin/python quantizacao/resultados/deq_row_x_gptq/comparar.py
```

---

## Troca do alvo: STM32H743 → ESP32-S3

### O que muda

O #10 e o #11 foram medidos na ESP32-S3-DevKitC-1U (Xtensa LX7, 240 MHz, FPU de precisão simples),
e ela passa a ser o **alvo principal** dos planos (W8A32 e W8A8). A MiniSTM32H743 ficou como alvo
secundário, sem medição, e em 10/12/2026 o build e a board extension dela saíram do repo.

### O que não muda

- **Kernel, tipo e artefatos.** O device continua `arm::OPT`. Apesar do nome, o `opt.h` e o
  `operations_w8a32.h` são laços C++ desenrolados 4×, sem intrínsecas ARM, e compilam iguais para o
  Xtensa. A decisão 1 do `CLAUDE.md` (mesmo caminho, mesmo device, mesmo formato de laço para float e
  W8A32) continua valendo. O `devices::esp32::*` e o `operations_esp32/dsp.h` (esp-dsp) do RLtools
  ficam fora pelo mesmo motivo do CMSIS-NN: trocariam kernel e despacho junto com a quantização.
- **Oráculo, referências e controle.** São do host (H1/H2) e independem da placa.

### O que deixa de valer

- **A tabela "O que o M7 executa" (Fase 3b)** descreve o Cortex-M7 (`ldrsb` + `vmov` + `vcvt` por
  peso). Ela fica como registro. O equivalente no LX7 ainda não foi feito (item aberto no #10).
- **A previsão de latência** era para o M7. Na ESP32-S3, o W8A32 levou 12 488 ciclos contra 11 086
  do float (+12,6 %), a mesma direção prevista: sem SIMD, o int8 custa uma conversão por peso.

---

## Referências

O método `max` é o esquema de pesos int8 dos frameworks, e é citado por eles. Os artigos ficam para
o que é próprio da metodologia (o `gptq_bc` e a calibração) e para a PTQ em RL.

### Frameworks (documentação e código, acesso em 18/11/2026)

1. **Google.** *LiteRT 8-bit quantization specification.*
   https://ai.google.dev/edge/litert/models/quantization_spec. Pesos simétricos (`z = 0`) em
   `[-127, 127]`; no `FULLY_CONNECTED`, pesos *"per-axis (dim = 0)"* (uma escala por neurônio de
   saída), entrada e saída int8 assimétricas por tensor, bias int32 por tensor com escala
   `input0_scale · input1_scale[...]`. O texto da página diz que o *per-axis* só existe em Conv2d e
   DepthwiseConv2d, mas a tabela do `FULLY_CONNECTED` o especifica; vale a tabela.
2. **Google.** *LiteRT post-training quantization.*
   https://ai.google.dev/edge/litert/models/post_training_quantization. Modos *dynamic range*,
   *full integer* (dataset representativo de ~100–500 amostras), float16 e 16x8.
3. **TensorFlow.** `tensorflow/lite/kernels/internal/reference/portable_tensor_utils.cc`
   (`PortableSymmetricQuantizeFloats`: `kScale = 127`, `scaling_factor = range / kScale`, clip ±127,
   escala 1 para tensor zero) e `cppmath.h` (`TfLiteRound` = `std::round`).
   https://github.com/tensorflow/tensorflow.
4. **PyTorch.** `torch/ao/quantization/observer.py` e `qconfig.py` (`per_channel_symmetric`,
   `..._range_neg_127_to_127`, escala `max / ((qmax − qmin)/2)`) e
   `aten/src/ATen/native/quantized/AffineQuantizerBase.cpp` (`quantize_val` com `std::nearbyint`).
   https://github.com/pytorch/pytorch. A documentação 2.15 anuncia a migração para o torchao.
5. **PyTorch torchao.** `torchao/quantization/quant_api.py`: `Int8WeightOnlyConfig`, *"int8
   weight-only symmetric per-channel quantization to linear layers"*, granularidade `PerRow()`.
   https://github.com/pytorch/ao.

### Base (com revisão por pares)

6. **Hasanpour, M. A.; Fafoutis, X.; Roveri, M.** *A Survey of Quantization Techniques in Embedded
   AI Toolchains.* IEEE Annual Congress on Artificial Intelligence of Things (AIoT), 2025, pp.
   520–527. DOI 10.1109/AIoT66900.2025.00079. Compara a quantização de 12 ferramentas: Eq. 1–2,
   simétrica, por canal, PTQ × QAT e *fake* × *real* (§III); TFLite (§V-A) e PyTorch, com a
   *"dynamic PTQ (weights-only quantization with float activations)"* (§V-C); 8 bits como
   *"industry standard"*, pesos simétricos e ativações assimétricas, bias em *"int32 or float32"*
   (§VI).
7. **Li, M.; Huang, Z.; Chen, L.; Ren, J.; Jiang, M.; Li, F.; Fu, J.; Gao, C.** *Contemporary
   Advances in Neural Network Quantization: A Survey.* IJCNN 2024. DOI
   10.1109/IJCNN60899.2024.10650109. Quantizador uniforme (§II-A, Eq. 1), simétrica com `Z = 0`
   (§II-C), PTQ por min-max e o desempenho em 8 bits (§III-B).
8. **Jacob, B.; Kligys, S.; Chen, B.; Zhu, M.; Tang, M.; Howard, A.; Adam, H.; Kalenichenko, D.**
   *Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference.*
   CVPR 2018, pp. 2704–2713. DOI 10.1109/CVPR.2018.00286. arXiv:1712.05877. A origem do esquema
   do LiteRT, citada pela própria especificação: a escala fora da soma inteira (§2.2, Eq. 3–5).
9. **David, R. et al.** *TensorFlow Lite Micro: Embedded Machine Learning on TinyML Systems.* MLSys
   2021. O TFLM quantiza com a toolchain do TFLite (§3.3) e troca os kernels de referência pelos do
   CMSIS-NN (§4.7–4.8). O CMSIS-NN dá mais de 4× num modelo de visão, mas só 25 % no Hotword, um
   modelo pequeno, *"because less time goes to the kernel calculations"* (§5.2).
10. **Gray, R. M.; Neuhoff, D. L.** *Quantization.* IEEE Transactions on Information Theory, 44(6),
    2325–2383, out. 1998. DOI 10.1109/18.720541. Quantizador uniforme de passo Δ (§I) e o erro
    Δ²/12 em alta resolução (§II).

### Metodologia própria (`gptq_bc` e calibração)

11. **Frantar, E.; Ashkboos, S.; Hoefler, T.; Alistarh, D.** *GPTQ: Accurate Post-Training
    Quantization for Generative Pre-trained Transformers.* ICLR 2023. arXiv:2210.17323. **O
    algoritmo GPTQ.**
12. **Frantar, E.; Singh, S. P.; Alistarh, D.** *Optimal Brain Compression: A Framework for Accurate
    Post-Training Quantization and Pruning.* NeurIPS 2022. arXiv:2208.11580. O OBQ, de onde o GPTQ
    sai; compressão **independente** de cada camada (§2), com o problema `‖W X − Ŵ X‖²` (§3, Eq. 2);
    em quantização uniforme, fica no mesmo nível dos métodos sequenciais (§6).
13. **Nagel, M.; van Baalen, M.; Blankevoort, T.; Welling, M.** *Data-Free Quantization Through
    Weight Equalization and Bias Correction.* ICCV 2019, pp. 1325–1334. DOI
    10.1109/ICCV.2019.00141. arXiv:1906.04721. **Bias correction** (§4.2, Eq. 16–17).
14. **Nagel, M.; Amjad, R. A.; van Baalen, M.; Louizos, C.; Blankevoort, T.** *Up or Down? Adaptive
    Rounding for Post-Training Quantization* (AdaRound). ICML 2020, PMLR 119. arXiv:2004.10568.
    Calibração sequencial, com as entradas do modelo quantizado (§3.3, Eq. 25; Tab. 4): o
    contraponto da nossa calibração independente.

### PTQ em políticas de RL

15. **Krishnan, S.; Lam, M.; Chitlangia, S.; Wan, Z.; Barth-Maron, G.; Faust, A.; Reddi, V. J.**
    *QuaRL: Quantization for Fast and Environmentally Sustainable Reinforcement Learning.*
    Transactions on Machine Learning Research, 07/2022. OpenReview xwWsiFmUEs. arXiv:1910.01055. PTQ
    de políticas de RL (A2C, DQN, PPO, DDPG; CNNs no Atari e MLPs 64×64 no Gym), simulada por
    quantizar e desquantizar (§3.2, Tab. 2): em int8, erro relativo médio de 2–5 % no retorno, com
    exceções.
16. **Ferraro, S.; Van de Maele, T.; Mazzaglia, P.; Verbelen, T.; Dhoedt, B.** *Computational
    Optimization of Image-Based Reinforcement Learning for Robotics.* Sensors, 22(19), 7382, 2022.
    DOI 10.3390/s22197382. PTQ afim (min-max, com zero-point; §2.8.1), calibrada com 1000 amostras
    aleatórias do treino (§3.3), e QAT num agente de RL. A PTQ empata com o float (Tab. 2) e supera
    no robô real (Tab. 3, *"surprising"*); a QAT não ganha (seção #2b).

### Aritmética de ponto flutuante e outras fontes (Fase 3b)

17. **IEEE.** *IEEE Standard for Floating-Point Arithmetic* (IEEE Std 754-2019). DOI
    10.1109/IEEESTD.2019.8766229. Conversão exata de inteiros representáveis (§5.4.2,
    `convertFromInt`), FMA com um só arredondamento (§5.4.1) e o "literal meaning", que só permite
    reassociar quando o resultado é preservado (§10.4), o que o `-ffast-math` relaxa.
18. **Bel Haj Salah, O.; Messaoud, S.; Hajjaji, M. A.; Atri, M.; Liouane, N.** *Post-training
    quantization for efficient FPGA-based neural network acceleration.* Integration, the VLSI
    Journal, 105, 102508, 2025. PTQ afim do TFLite (LUADQ, §3.3.2) num FPGA. **Não** é usado como
    fonte da fórmula: a Eq. 4 ($x = S\,q + Z$) não inverte a Eq. 1.

O Krishnamoorthi (2018), que introduz a escala por canal, aparece citado pelo DFQ (§2). Ele não está
na pasta de artigos.
