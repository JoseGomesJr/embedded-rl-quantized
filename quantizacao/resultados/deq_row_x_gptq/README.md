# `deq_b8_row` × `deq_b8_row_gptq`: comparação em malha fechada

Comparação pareada, em malha fechada, entre os dois métodos de quantização int8 por linha, com o
`float` como referência. É um diagnóstico do Dev A, feito antes da medição oficial do #8 (Dev B).
Foi feita em duas políticas de origem: a atual, `td3_s1_40k` (seção 0), e a anterior, `td3_s0`
(seções 1–5).

## 0. Política atual: `td3_s1_40k` (28/11/2026)

Mesmo método da seção 2 (300 episódios pareados, seeds 10000–10299, `arm_opt=True`), com os
artefatos regerados a partir da `td3_s1_40k` (sha1 `b574e1fe797d`).

**Resultado em uma frase:** nesta política, **as duas quantizações empatam com a float**. O sucesso é
0,98 nos três, e o retorno difere menos de 0,1 %, abaixo do piso de ruído (0,11 %). O "ganho" do `max`
na `td3_s0` não se repete, o que confirma a leitura da seção 4: foi sorte do arredondamento daquela
política.

| Métrica | `float` | `row` (`max`) | Δ row (p) | `gptq` | Δ gptq (p) |
|---|---|---|---|---|---|
| Sucesso | 0,980 | 0,980 | +0,0 p.p. (1,000) | 0,983 | +0,3 p.p. (1,000) |
| Retorno | 946,4 | 946,0 | −0,3 ± 0,8 (**< 0,001**) | 946,9 | +0,6 ± 1,1 (**< 0,001**) |
| RMS θ (°) | 3,756 | 3,708 | −0,048 ± 0,020 (**< 0,001**) | 3,759 | +0,004 ± 0,012 (**< 0,001**) |
| \|x\| final (m) | 0,209 | 0,210 | +0,001 ± 0,003 (**0,038**) | 0,209 | −0,000 ± 0,001 (0,138) |
| \|a\| médio | 0,322 | 0,320 | −0,002 ± 0,000 (**< 0,001**) | 0,322 | +0,001 ± 0,000 (**< 0,001**) |

(p: McNemar no sucesso, Wilcoxon nas demais.) `row` × `gptq` diretamente: sucesso −0,3 p.p.
(p = 1,0; 1 episódio discordante em 300), retorno −0,9 ± 1,3 (p = 0,024).

Leitura:

- **Em sucesso e retorno, nenhuma diferença que importe.** O sucesso não muda (nenhum ou 1 episódio
  discordante em 300), e o retorno muda 0,03–0,06 %. O Wilcoxon acusa diferenças **sistemáticas**,
  mas muito pequenas: com 300 episódios pareados, ele detecta até 0,05° de rms θ.
- **O erro de quantização é ≈ 20× menor que na `td3_s0`.** Os pesos desta política são menores
  (max |W − s·q| de 7,5e-3 contra 2,8e-2), e a ação do `max` difere da float em até 1,5e-3 nas obs do
  `reference.h` (contra 3,0e-2).
- **A vantagem do `gptq_bc` não se generaliza.** Nesta política, ele erra **mais** que o `max` na ação
  (3,6e-3 contra 1,5e-3 nas 32 obs do `reference.h`), embora erre menos na saída de cada camada nas
  entradas de calibração (o teste do #2b continua passando). Os dois empatam em malha fechada. Para
  escolher um método "melhor", seriam necessárias mais políticas.
- **Para a pesquisa:** numa política bem treinada, a PTQ int8 dos pesos (W8A32) não muda o controle
  de forma mensurável em sucesso e retorno. É consistente com o QuaRL (int8 preserva o retorno na
  maioria dos casos, com 2–5 % de erro médio) e com o Ferraro (empate na simulação). Aqui a
  diferença fica abaixo do piso de ruído.

Reproduzir: o mesmo comando da seção 2 (os artefatos em `quantizacao/artefatos/` já são os da
`td3_s1_40k`).

---

As seções 1–5 são da política anterior, **`td3_s0`** (sha1 `9a499535a830`), e ficam como histórico.
Os artefatos em `quantizacao/artefatos/` não são mais os dela.

**Resultado em uma frase (`td3_s0`):** o `deq_b8_row` (método `max`) equilibra **melhor** que o
`deq_b8_row_gptq` e que o próprio float, com significância estatística. O `gptq_bc` reproduz o float
em sucesso e retorno. O ganho do `max` vem de um erro de quantização estruturado (um offset na ação),
não de mérito do método.

## 1. A diferença de quantização entre os dois

Os dois artefatos têm o mesmo formato, o mesmo tamanho (5508 B no `deq`, 1832 B no `w8a32`) e
**as mesmas escalas**, uma por linha: `s_r = max|W_r| / 127`. Muda só a escolha dos inteiros `q` e
do bias.

| | `deq_b8_row` (método `max`) | `deq_b8_row_gptq` (método `gptq_bc`) |
|---|---|---|
| Inteiros | cada peso é arredondado sozinho: `q = clip(rint(W/s), −127, 127)` | **GPTQ** (Frantar et al., ICLR 2023): quantiza coluna a coluna e compensa o erro de cada coluna nas seguintes, pesado por `H⁻¹`, com `H = XᵀX` das entradas reais da camada |
| Erro por peso | ≤ 0,5·s (máx 0,4999·s) | até 1,38·s, de propósito |
| O que minimiza | o erro de cada peso, `\|W − Ŵ\|` | o erro da saída da camada, `‖X·Wᵀ − X·Ŵᵀ‖²` |
| Bias | o original | **bias correction** (Nagel et al., ICCV 2019): `b' = b + (W − Ŵ)·E[x]`, que zera o erro médio da saída |
| Dados | nenhum | entradas de cada camada em 10 rollouts da política float (seeds 30000–30009, ≈ 10000 obs) |
| Equivalente nos frameworks | é o esquema de pesos int8 do LiteRT e do PyTorch (os mesmos `s` e `q` do TFLite nestes pesos) | não existe no fluxo padrão; é a metodologia própria do projeto |

Teoria e fontes: [`../../w8a32/IMPLEMENTACAO.md`](../../w8a32/IMPLEMENTACAO.md), seções #2 e #2b.

**Por que isso muda o controle.** A camada de saída (32 → 1) recebe a saída de uma `FAST_TANH`
quase sempre saturada (|x| ≈ 1). No `max`, os 32 erros de arredondamento `ε_c` somam quase sempre o
mesmo valor em `Σ ε_c·x_c`: um **offset constante na ação**. A bias correction do `gptq_bc` remove
justamente esse offset. Na ação, contra o float (1032 obs), o `max` erra em média 2,5e-2 e o
`gptq_bc` erra 6,1e-3, ≈ 4× menos.

## 2. Método de comparação

| Item | Como |
|---|---|
| Artefatos | `quantizacao/artefatos/{float,deq_b8_row,deq_b8_row_gptq}/checkpoint.h` (origem `td3_s0`, sha1 `9a499535a830`) |
| Inferência | o **kernel do firmware**: `CheckpointPolicy(..., arm_opt=True)` = `rlt::evaluate` do fork com `-O3 -ffast-math -DHOST_ARM_OPT` (o `opt.h` do `arm::OPT`), compilado em x86-64. O `deq` roda no kernel float sem mudança no RLtools |
| Ambiente | `BalancerEnv` com randomização de domínio e perturbações (o padrão do `evaluate.py`), 1000 passos por episódio |
| Episódios | **300**, seeds **10000–10299** (faixa de avaliação; distinta da calibração, 30000+, e da referência, 20000) |
| Pareamento | os três artefatos rodam **nos mesmos 300 episódios** (mesma seed → mesmas condições iniciais, parâmetros e perturbações). Cada episódio é comparado com ele mesmo, o que tira a variância entre episódios da comparação |
| Sucesso (binário) | **teste de McNemar exato**: usa só os episódios discordantes (um artefato chega ao fim e o outro não); sob H₀, eles se dividem 50/50 (teste binomial bilateral) |
| Métricas contínuas | diferença pareada por episódio: média com **IC 95 %** (`1,96·σ/√n`) e **teste de Wilcoxon** dos postos sinalizados (não supõe normalidade) |
| Significância | p < 0,05; quatro métricas contínuas por par, sem correção para comparações múltiplas (os p relevantes ficam muito abaixo de 0,05/4) |

Métricas (as do `evaluate.py`): sucesso (chega a 1000 passos sem cair nem sair de |x| < 1 m),
retorno, RMS de θ em graus, |x| final em metros e |a| médio (esforço).

Reproduzir (≈ 1,5 min):

```bash
~/mestrado/embedded-rl/.venv/bin/python quantizacao/resultados/deq_row_x_gptq/comparar.py
```

## 3. Resultados

### `deq_b8_row` × `deq_b8_row_gptq`

| Métrica | `row` | `gptq` | Δ (row − gptq) | IC 95 % | p |
|---|---|---|---|---|---|
| Sucesso | **0,937** | 0,903 | +3,3 p.p. | — | **0,013** (McNemar) |
| Retorno | **879,9** | 865,0 | +14,9 | ± 7,1 | **< 0,001** |
| RMS θ (°) | **4,32** | 4,45 | −0,14 | ± 0,08 | **< 0,001** |
| \|x\| final (m) | **0,379** | 0,440 | −0,061 | ± 0,023 | **< 0,001** |
| \|a\| médio | 0,369 | 0,372 | −0,003 | ± 0,006 | 0,075 |

Sucesso pareado: ambos chegam ao fim em 269 episódios e nenhum em 17. Dos 14 discordantes, o `row`
vence 12 e o `gptq` 2.

### Cada um contra o `float`

| Métrica | `float` | `row` | Δ row (p) | `gptq` | Δ gptq (p) |
|---|---|---|---|---|---|
| Sucesso | 0,900 | 0,937 | +3,7 p.p. (**0,007**) | 0,903 | +0,3 p.p. (1,000) |
| Retorno | 866,2 | 879,9 | +13,7 ± 6,7 (**< 0,001**) | 865,0 | −1,2 ± 4,1 (0,32) |
| RMS θ (°) | 4,40 | 4,32 | −0,08 ± 0,09 (**0,001**) | 4,45 | +0,06 ± 0,04 (**< 0,001**) |
| \|x\| final (m) | 0,450 | 0,379 | −0,071 ± 0,023 (**< 0,001**) | 0,440 | −0,010 ± 0,011 (**0,001**) |
| \|a\| médio | 0,370 | 0,369 | −0,001 ± 0,006 (**0,017**) | 0,372 | +0,002 ± 0,002 (**< 0,001**) |

(p: McNemar no sucesso, Wilcoxon nas demais. No RMS θ do `row`, o IC da média cruza zero, mas o
Wilcoxon, que olha os postos, acusa diferença: o efeito é pequeno e consistente, não grande.)

## 4. Leitura

- **O `row` equilibra melhor que o `gptq` e que o float:** mais sucesso, mais retorno, menos
  oscilação e menos deriva, com o mesmo esforço. O |x| final menor (0,38 contra 0,45 do float) é a
  assinatura do offset da camada de saída, que compensa por acaso a deriva de posição da política
  float.
- **O `gptq` é o mais fiel ao float:** sucesso e retorno sem diferença estatística. No comportamento
  sobram diferenças detectáveis, mas pequenas (RMS θ +1,3 %, |x| final −2 %, |a| +0,5 %): com 300
  episódios pareados, o Wilcoxon acusa até efeitos dessa ordem.
- **O ganho do `row` é sorte do arredondamento desta política** (seed de treino 0). O mesmo offset,
  em outra política, pode piorar o controle. Para dizer que o `max` controla melhor em geral, seria
  preciso repetir com outras seeds de treino. É o mesmo efeito *"surprising"* do Ferraro et al.
  (2022, Tab. 3) e do QuaRL (2022, §3.2), aqui com significância estatística.
- **Decisão mantida:** a pesquisa mede o impacto da quantização, então o critério é a fidelidade ao
  float, e o `gptq_bc` continua sendo o método refinado. O resultado do `max` mostra que a
  quantização int8 simples muda o controlador; nesta política, a mudança ajudou.
- **Atenção ao aceite S3** (`CONTRATO.md`, "Δsucesso ≤ 2 p.p."): lido como diferença absoluta, o
  `deq_b8_row` passaria do limite (+3,7 p.p.); lido como perda, passa. Falta deixar explícito.

## 5. Limitações

- Uma política só (`td3_s0`); o efeito do offset depende dos pesos treinados.
- Simulação em x86-64 com o kernel do firmware; a placa (#9–#11) deve dar a mesma ação até ~1e-6,
  como na política float.
- `deq` = modelo quantizado expresso em float; o `w8a32_*` real tem os mesmos `s·q` bit a bit, mas
  só compila depois do #3/#4.
