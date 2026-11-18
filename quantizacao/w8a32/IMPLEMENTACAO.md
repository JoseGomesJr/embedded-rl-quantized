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

O ganho é de **memória**. O efeito na latência do Cortex-M7 será medido no #10/#11; qualquer que
seja, também é resultado da pesquisa. Num modelo pequeno como este, o kernel pesa pouco no tempo
total: no TensorFlow Lite Micro, o CMSIS-NN acelera mais de 4× um modelo de visão, mas só 25 % o
Hotword, *"because less time goes to the kernel calculations"* (David et al., MLSys 2021, §5.2).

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
