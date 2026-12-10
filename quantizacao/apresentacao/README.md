# Quantização W8A32 de uma política de RL: a teoria por trás da apresentação

Este documento acompanha os slides (`main.typ`). Os slides mostram o essencial; aqui estão a teoria
e os detalhes dos três algoritmos de quantização usados: o método max, o GPTQ e a bias correction.
Toda a teoria vem dos artigos guardados em `~/quant-doc`, com seção ou página em cada citação. As
referências completas estão na [seção 9](#9-referências), e o modo de compilar os slides, na
[seção 10](#10-como-compilar-e-de-onde-vêm-os-números).

## Sumário

1. [Problema e escopo](#1-problema-e-escopo)
2. [Fundamentos de quantização](#2-fundamentos-de-quantização)
3. [Algoritmo 1: método max](#3-algoritmo-1-método-max)
4. [Algoritmo 2: GPTQ](#4-algoritmo-2-gptq)
5. [Algoritmo 3: bias correction e calibração](#5-algoritmo-3-bias-correction-e-calibração)
6. [Do peso quantizado ao kernel](#6-do-peso-quantizado-ao-kernel)
7. [Quantização em aprendizado por reforço](#7-quantização-em-aprendizado-por-reforço)
8. [Resultados em resumo](#8-resultados-em-resumo)
9. [Referências](#9-referências)
10. [Como compilar e de onde vêm os números](#10-como-compilar-e-de-onde-vêm-os-números)

## 1. Problema e escopo

A pergunta da pesquisa é: quais os impactos de quantizar uma política de RL treinada com o RLtools,
que só trabalha com float?

A política é o ator TD3 `td3_s1_40k`, uma MLP 8 → 32 → 32 → 1 com 1312 pesos e 65 bias, 5508 B em
float32. Ela equilibra um robô simulado (`BalancerEnv`) a 200 Hz e roda numa ESP32-S3 (Xtensa LX7,
240 MHz, FPU de precisão simples) com Zephyr.

Esta etapa é a W8A32: os pesos viram int8, com uma escala float32 por linha, e as ativações, o bias
e toda a aritmética continuam em float32. A quantização é pós-treino (PTQ). A política já treinada
é quantizada offline, em Python (`quantizacao/ptq/w8a32.py`).

A quantização acontece dentro do RLtools. Float e W8A32 passam pelo mesmo `rlt::evaluate`, pela
mesma sequência de camadas e pelo mesmo formato de laço. Entre os dois binários muda só o tipo dos
pesos, então a diferença medida pode ser atribuída à quantização.

## 2. Fundamentos de quantização

### 2.1 O quantizador escalar uniforme

Um quantizador leva um valor real a um conjunto finito de níveis. Ele é uniforme quando os níveis
ficam igualmente espaçados, a uma distância Δ, e os limiares de decisão ficam no meio entre níveis
vizinhos [Gray 1998, p. 2325]. Dentro da faixa coberta pelos níveis (a região granular), o erro de
arredondar ao nível mais próximo é no máximo Δ/2. Fora dela fica a região de saturação, onde o erro
não tem limite.

Com passos pequenos (alta resolução), um quantizador uniforme de passo Δ tem distorção quadrática
média Δ²/12. Desse resultado sai a regra de 6 dB de SNR por bit [Gray 1998, p. 2326].

### 2.2 Esquema afim e esquema simétrico

Em redes neurais, a forma mais comum é o mapeamento linear [Hasanpour 2025, §III, Eq. 1 e 2]:

$$x_{int} = \mathrm{round}(x/s) + z, \qquad \hat x = s\,(x_{int} - z)$$

O passo $s$ é a escala e $z$ é o zero-point, escolhidos por tensor ou por canal. Valores fora da
faixa representável são saturados (clipping). Esse é o esquema afim.

O esquema simétrico é o caso $z = 0$, com a faixa centrada em zero. Ele simplifica o hardware, mas
pode desperdiçar faixa [Hasanpour 2025, §III]. No TFLite, os pesos de camadas conv e densas
costumam ser quantizados de forma simétrica e por canal, e as ativações de forma assimétrica e por
tensor [Hasanpour 2025, §V-A].

Este trabalho usa o esquema simétrico, com $z = 0$ e faixa $[-127, 127]$, sem o −128. É o esquema
de pesos int8 da especificação do LiteRT, que também fixa uma escala por eixo de saída (`dim = 0`)
para o `FULLY_CONNECTED` [LiteRT]. Com $z = 0$, um peso desquantizado é só $\hat w = s\,q$.

### 2.3 Granularidade: por tensor ou por canal

Na quantização por tensor, uma única escala vale para o tensor inteiro. Na quantização por canal,
cada canal de saída (cada linha de uma camada densa) tem a própria escala, o que melhora bastante
a precisão com pouco custo de hardware [Hasanpour 2025, §III].

O DFQ dá um exemplo [Nagel 2019, §3.1]: se um canal tem pesos em $[-128, 128]$ e outro em
$(-0{,}5;\ 0{,}5)$, uma escala comum a 8 bits leva todos os pesos do segundo canal a zero. No
MobileNetV2, a diferença de faixa entre canais é grande o bastante para impedir a quantização por
tensor com precisão razoável.

Nesta política, as duas granularidades foram testadas (`deq_b8_row` e `deq_b8_tensor`). O erro
relativo ao passo ficou em 0,5 nas duas, como manda o arredondamento ao mais próximo. O erro
absoluto máximo foi $7{,}47 \times 10^{-3}$ por linha e $8{,}46 \times 10^{-3}$ por tensor
(seção 8).

### 2.4 PTQ e QAT

Na quantização pós-treino (PTQ), o modelo é treinado em alta precisão e quantizado depois. Pode
haver uma calibração com dados de exemplo, sem novo treino. Na quantização durante o treino (QAT),
operadores de quantização simulada entram no caminho direto da rede e os gradientes passam por um
estimador straight-through. O modelo se adapta ao erro e costuma ficar mais preciso em poucos bits,
ao custo de treinar de novo [Hasanpour 2025, §III].

Este trabalho usa PTQ, porque a pergunta é o efeito de quantizar uma política já treinada.

O mesmo survey separa a quantização simulada (fake quantization) da real [Hasanpour 2025, §III].
Na simulada, operações de quantizar e desquantizar imitam o erro, e o modelo continua calculando em
alta precisão; na real, os pesos são inteiros de fato. Aqui existem as duas. Os artefatos `deq_*`
são quantização simulada: checkpoints float com $W = s\,q$. Os artefatos `w8a32_*` têm os pesos em
int8 e rodam no kernel int8.

O formato W8A32 lembra a dynamic-range quantization do TFLite, que o survey descreve como pesos em
int8 e ativações em float [Hasanpour 2025, §V-A].

## 3. Algoritmo 1: método max

### 3.1 Definição

Para cada linha $r$ de uma camada densa com pesos $W \in \mathbb{R}^{OUT \times IN}$:

$$s_r = \frac{\max_c |W_{rc}|}{127}, \qquad q_{rc} = \mathrm{clip}\big(\mathrm{rint}(W_{rc}/s_r),\, -127,\, 127\big)$$

Na variante por tensor, $s = \max_{r,c} |W_{rc}| / 127$ vale para todas as linhas.

```python
def quantize(W, gran="row"):
    W = np.asarray(W, dtype=np.float64)
    m = np.abs(W).max(axis=1) if gran == "row" else np.full(len(W), np.abs(W).max())
    s = np.where(m > 0, m / Q, 1.0).astype(np.float32)  # linha toda zero: s = 1, q = 0
    q = np.clip(np.rint(W / s.astype(np.float64)[:, None]), -Q, Q).astype(np.int8)
    return q, s
```

Detalhes da implementação (`quantizacao/ptq/w8a32.py`, com `Q = 127`):

- `np.rint` arredonda ao inteiro mais próximo, com empate para o par.
- A escala é gravada em float32, e o `q` é calculado com essa escala já arredondada. Assim, o
  limite de erro vale para o valor que vai para a placa.
- Uma linha toda zero recebe $s = 1$ e $q = 0$.
- O método não usa dados de calibração.

### 3.2 Erro de arredondamento

O maior $|W_{rc}|$ da linha vira exatamente $\pm 127$. Nenhum peso cai na região de saturação, e o
clip não corta nada. Todo peso fica na região granular, e o erro de cada um é no máximo meio passo
(seção 2.1):

$$|W_{rc} - s_r q_{rc}| \le s_r / 2$$

O pytest do quantizador confere esse limite em todos os elementos.

### 3.3 Por que não houve clipping

O máximo absoluto não é a única escolha de faixa. O ACIQ mostra que, em distribuições com cauda,
cortar a faixa num $\alpha$ menor que o máximo reduz o erro quadrático médio: o passo diminui, e o
ganho na maioria dos valores compensa o erro nos poucos valores cortados [Banner 2019, §3, Eq. 1 a
3]. Os autores, porém, não encontraram vantagem em cortar os pesos e usaram o ACIQ só nas
ativações, em linha com trabalhos anteriores que também não viram ganho no corte dos pesos com mais
bits [Banner 2019, §5.1]. Com 8 bits e só os pesos quantizados, o método max ficou sem corte.

### 3.4 Limite do arredondamento ao mais próximo

O AdaRound questiona o arredondamento ao mais próximo [Nagel 2020, §2]. Pela expansão de Taylor de
segunda ordem da perda em torno dos pesos treinados, com gradiente perto de zero, uma perturbação
$\Delta w$ aumenta a perda em aproximadamente

$$\tfrac12\, \Delta w^T H(w)\, \Delta w$$

em que $H$ é a Hessiana da perda [Nagel 2020, §2, Eq. 2 a 4]. Arredondar ao mais próximo minimiza
só os termos da diagonal e ignora os termos cruzados, em que o sinal das perturbações conta. No
experimento do artigo, de 100 arredondamentos estocásticos da primeira camada da ResNet18, 48 deram
precisão maior que o arredondamento ao mais próximo [Nagel 2020, §2, Tab. 1].

Com hipóteses adicionais, o AdaRound reduz o problema a um objetivo por camada que depende só das
entradas da camada, $\mathbb{E}\big[(\Delta W_{k,:}\, x)^2\big]$ para cada linha $k$
[Nagel 2020, §3.2, Eq. 20]. É o mesmo erro quadrático na saída da camada que o GPTQ minimiza. O
AdaRound não foi implementado aqui; ele é a justificativa para testar um método que usa dados.

## 4. Algoritmo 2: GPTQ

### 4.1 O problema por camada

O GPTQ (publicado no ICLR 2023 com o nome OPTQ) quantiza camada por camada. Para uma camada linear
com pesos $W$ e entradas $X$ de um pequeno conjunto de dados, ele procura os pesos quantizados
$\hat W$ que minimizam o erro quadrático na saída [Frantar 2023, §3, Eq. 1]:

$$\hat W = \arg\min_{\hat W} \lVert W X - \hat W X \rVert_2^2$$

A grade de quantização é fixada antes do processo, e cada peso pode se mover livremente sobre ela
[Frantar 2023, §3]. O OBC usa esse mesmo objetivo para definir a compressão por camada e o
justifica como aproximação de segunda ordem da perda [Frantar 2022, §3, Eq. 2].

O erro é uma soma sobre as linhas de $W$, sem interação entre linhas, então cada linha pode ser
tratada sozinha. Para uma linha, o problema é de mínimos quadrados, com Hessiana $H = 2 X X^T$. Ela
só depende das entradas e é a mesma para todas as linhas [Frantar 2022, §4].

### 4.2 Origem: Optimal Brain Surgeon e Optimal Brain Quantizer

O Optimal Brain Surgeon (OBS) nasceu para poda. A partir da aproximação de Taylor em torno de um
ponto com gradiente desprezível, ele dá o peso $w_p$ cuja remoção menos aumenta a perda e a correção
ótima $\delta_p$ dos demais pesos para compensar [Frantar 2022, §3, Eq. 3]:

$$w_p = \arg\min_{w_p} \frac{w_p^2}{[H^{-1}]_{pp}}, \qquad \delta_p = -\frac{w_p}{[H^{-1}]_{pp}}\, H^{-1}_{:,p}$$

No problema por camada, a perda é quadrática e os pesos originais têm perda zero. As hipóteses do
OBS valem exatamente, e as fórmulas são exatas [Frantar 2022, §3].

O Optimal Brain Quantizer (OBQ) troca a restrição "o peso vira zero" por "o peso vira o valor
quantizado". Na Lagrangiana do OBS, o alvo da restrição passa a ser $\mathrm{quant}(w_p) - w_p$
[Frantar 2022, §5, Eq. 6], e as fórmulas ficam [Frantar 2022, §5, Eq. 7]:

$$w_p = \arg\min_{w_p} \frac{(\mathrm{quant}(w_p) - w_p)^2}{[H^{-1}]_{pp}}, \qquad \delta_p = -\frac{w_p - \mathrm{quant}(w_p)}{[H^{-1}]_{pp}}\, H^{-1}_{:,p}$$

Se $\mathrm{quant}(\cdot)$ levasse todo peso a zero, voltaria o OBS original. O OBQ quantiza um peso
por vez, sempre o que menos aumenta o erro, e corrige os pesos ainda não quantizados. Por causa
dessas correções, o valor final de um peso pode diferir do arredondamento direto [Frantar 2022, §5].

Depois de quantizar o peso $q$, a linha e a coluna $q$ saem de $H$. O OBQ faz isso direto na
inversa, com um passo de eliminação gaussiana [Frantar 2023, §3, Eq. 3]:

$$H^{-1}_{-q} = \Big(H^{-1} - \frac{1}{[H^{-1}]_{qq}}\, H^{-1}_{:,q} H^{-1}_{q,:}\Big)_{-q}$$

Para uma matriz $d_{row} \times d_{col}$, o OBQ custa $O(d_{row} \cdot d_{col}^3)$, caro demais para
modelos grandes [Frantar 2023, §3].

### 4.3 As três mudanças do GPTQ

1. Ordem fixa [Frantar 2023, §4, Step 1]. A ordem gulosa do OBQ ganha pouco sobre uma ordem
   arbitrária, sobretudo em camadas grandes. Os autores atribuem isso aos pesos de erro grande, que
   ficam para o fim, quando restam poucos pesos para compensar. Se todas as linhas seguem a mesma
   ordem, coluna a coluna, o conjunto de pesos não quantizados é igual em todas, e $H^{-1}$ só
   precisa ser atualizada uma vez por coluna. O custo cai para
   $O(\max\{d_{row} \cdot d_{col}^2,\ d_{col}^3\})$.
2. Atualização em lote preguiçosa, ou lazy batch [Frantar 2023, §4, Step 2]. A decisão de
   arredondamento de uma coluna só depende das atualizações feitas nela. O algoritmo trata blocos
   de $B = 128$ colunas e só atualiza o resto da matriz no fim de cada bloco. O número de operações
   é o mesmo; o ganho é de acesso à memória da GPU.
3. Cholesky e amortecimento [Frantar 2023, §4, Step 3]. Aplicar a Eq. 3 muitas vezes acumula erro
   numérico e pode deixar $H^{-1}$ indefinida, o que estraga a quantização da camada. Para a coluna
   $q$, o algoritmo só precisa da linha $q$ de $H^{-1}$, restrita aos pesos ainda não quantizados e
   a partir da diagonal. Essas linhas são as do fator de Cholesky de $H^{-1}$, a menos de uma divisão
   por $([H^{-1}]_{qq})^{1/2}$, e podem ser calculadas todas de uma vez. Antes, soma-se à diagonal
   de $H$ um amortecimento $\lambda$ de 1 % da média da diagonal.

O algoritmo completo [Frantar 2023, Algoritmo 1, p. 5], para $H^{-1} = (2XX^T + \lambda I)^{-1}$ e
bloco de tamanho $B$:

```
Q ← 0                                  // saída quantizada
E ← 0                                  // erros do bloco
H⁻¹ ← Cholesky(H⁻¹)ᵀ                   // fator superior
para i = 0, B, 2B, ...
    para j = i, ..., i + B − 1
        Q[:, j] ← quant(W[:, j])                       // quantiza a coluna
        E[:, j−i] ← (W[:, j] − Q[:, j]) / H⁻¹[j, j]    // erro da coluna
        W[:, j:i+B] ← W[:, j:i+B] − E[:, j−i] · H⁻¹[j, j:i+B]
    W[:, i+B:] ← W[:, i+B:] − E · H⁻¹[i:i+B, i+B:]     // resto da matriz
```

### 4.4 A implementação deste trabalho

```python
def gptq(W, X, damp=0.01):
    _, s = quantize(W, "row")
    s64 = s.astype(np.float64)[:, None]
    H = X.T @ X
    H += damp * np.mean(np.diag(H)) * np.eye(len(H))  # amortecimento: H inversível e bem condicionada
    U = np.linalg.cholesky(np.linalg.inv(H)).T  # fator superior de H⁻¹, como no artigo
    W = np.asarray(W, dtype=np.float64).copy()
    q = np.zeros(W.shape, dtype=np.int8)
    for c in range(W.shape[1]):
        q[:, c] = np.clip(np.rint(W[:, c] / s64[:, 0]), -Q, Q)
        e = (W[:, c] - s64[:, 0] * q[:, c]) / U[c, c]
        W[:, c + 1:] -= np.outer(e, U[c, c + 1:])
    return q, s
```

Aqui $X$ tem uma amostra por linha ($N \times IN$), então o $X^T X$ do código é o $XX^T$ do artigo,
que põe uma amostra por coluna. A correspondência com o Algoritmo 1:

| Artigo | `gptq()` |
|---|---|
| $H = 2XX^T + \lambda I$ | `H = X.T @ X` mais `damp * mean(diag(H))`, sem o fator 2 |
| $\lambda$ = 1 % da média da diagonal | `damp=0.01` |
| $\mathrm{Cholesky}(H^{-1})^T$ | `np.linalg.cholesky(np.linalg.inv(H)).T` |
| `quant(W[:, j])` | `np.clip(np.rint(W[:, c] / s), -Q, Q)` |
| erro dividido pela diagonal do fator | `e = (W[:, c] - s * q[:, c]) / U[c, c]` |
| atualização das colunas seguintes | `W[:, c + 1:] -= np.outer(e, U[c, c + 1:])` |

O que muda em relação ao artigo:

- Fator 2. Multiplicar $H$ por 2 escala $H^{-1}$ e o fator de Cholesky por constantes, que se
  cancelam no produto `e · U[c, c+1:]`, já que `e` é dividido por `U[c, c]`. O amortecimento é
  relativo à diagonal e também não muda.
- Sem blocos. O lazy batch resolve um gargalo de memória de GPU. Com no máximo 32 entradas por
  camada, o laço simples basta e dá o mesmo resultado.
- Grade. Nos experimentos do artigo, a grade é assimétrica, min-max por linha [Frantar 2023, §5].
  Aqui é a grade simétrica do método max, com as mesmas escalas $s_r$. O algoritmo vale para
  qualquer grade fixada antes do processo (seção 4.1).
- Entradas. No artigo, as entradas de cada bloco vêm do modelo já parcialmente quantizado
  [Frantar 2023, §5]. Aqui todas as camadas usam as entradas do modelo float. É a compressão
  independente por camada do OBC, que os autores dizem empatar com a sequencial em quantização
  uniforme, depois de corrigidas estatísticas básicas [Frantar 2022, §2]. O AdaRound usa a
  sequencial e observa que a independente não considera o erro das camadas anteriores
  [Nagel 2020, §3.3]. A independente foi mantida porque todas as variantes usam o mesmo $X$, o que
  deixa a comparação determinística.

### 4.5 Consequência para o erro por peso

O GPTQ minimiza o erro na saída da camada e, para isso, aceita erros maiores em pesos individuais.
Ao compensar o erro de uma coluna nas seguintes, ele afasta os pesos ainda não quantizados do valor
original, e o arredondamento seguinte parte do peso já corrigido. O limite $s/2$ da seção 3.2 deixa
de valer: no `deq_b8_row_gptq`, o erro máximo chegou a 2,04 passos (seção 8). Em troca, a ação da
rede ficou mais próxima da float, com |Δa| médio 2,5 vezes menor que no max.

## 5. Algoritmo 3: bias correction e calibração

### 5.1 O erro de quantização tem média

É comum supor que o erro de quantização tem média zero e se cancela na saída da camada. O DFQ
mostra que o erro nos pesos pode deslocar a média da saída e, com ela, a distribuição de entrada da
camada seguinte [Nagel 2019, §3.2]. O deslocamento pode ser estimado com $N$ entradas
[Nagel 2019, §3.2, Eq. 1]:

$$\mathbb{E}[\tilde y_j - y_j] \approx \frac1N \sum_n (\tilde W x_n)_j - (W x_n)_j$$

### 5.2 A correção

Numa camada densa com pesos quantizados $\tilde W$ e erro $\epsilon = \tilde W - W$, vale
$\tilde y = y + \epsilon x$ [Nagel 2019, §4.2]. Então

$$\mathbb{E}[y] = \mathbb{E}[\tilde y] - \mathbb{E}[\epsilon x] = \mathbb{E}[\tilde y] - \epsilon\, \mathbb{E}[x]$$

[Nagel 2019, §4.2, Eq. 16 e 17]. Subtrair $\epsilon\,\mathbb{E}[x]$ preserva a média de cada unidade
de saída, e como esse vetor tem a forma da saída, a subtração vai para o bias [Nagel 2019, §4.2].
Com $\tilde W = s\,q$:

$$b'_r = b_r + \sum_c (W_{rc} - s_r q_{rc})\, \mathbb{E}[x_c]$$

```python
def bias_correction(W, q, s, b, X):
    return (b + (W.astype(np.float64) - dequantize(q, s)) @ X.mean(axis=0)).astype(np.float32)
```

### 5.3 De onde vem $\mathbb{E}[x]$

O DFQ calcula $\mathbb{E}[x]$ sem dados, a partir da batch normalization da camada anterior.
Quando a rede não tem batch normalization, ou quando há dados, $\mathbb{E}[x]$ é medido nas
ativações [Nagel 2019, §4.2.1]. A política deste trabalho não tem batch normalization, então
$\mathbb{E}[x]$ é a média das entradas de calibração de cada camada.

O ACIQ também tem uma bias correction, mas sobre os próprios pesos: ela ajusta a média e a variância
de cada canal quantizado às do canal original, sem usar entradas [Banner 2019, §4, Eq. 12 e 13]. A
correção usada aqui é a do DFQ, que atua na saída da camada.

### 5.4 GPTQ com bias correction (`gptq_bc`)

O `gptq_bc` aplica o GPTQ e depois a bias correction sobre o $\hat W$ do GPTQ:

```python
for (W, b, _), X in zip(layers, xs):
    q, s = gptq(W, X)
    out.append((q, s, bias_correction(W, q, s, b, X)))
```

O GPTQ minimiza o erro quadrático da saída da camada, e a bias correction zera o erro médio da
saída nas entradas de calibração. Nenhum dos artigos combina os dois; a combinação é deste
trabalho, e o método max fica como linha de base.

### 5.5 Calibração

O conjunto de calibração vem de 10 rollouts da política float, nas seeds 30000 a 30009, separadas
das de avaliação (10000+). As entradas de cada camada são calculadas no modelo float
(`calibration_inputs` em `w8a32.py`). Para comparar: o GPTQ calibra com 128 segmentos de texto
[Frantar 2023, §5], e Ferraro et al. calibram uma política de RL com 1000 imagens
[Ferraro 2022, §3.3].

## 6. Do peso quantizado ao kernel

### 6.1 A escala sai da soma

Com $\hat W_{rc} = s_r q_{rc}$, a saída de uma linha é

$$y_r = \mathrm{act}\Big(\sum_c s_r q_{rc}\, x_c + b_r\Big) = \mathrm{act}\Big(s_r \sum_c q_{rc}\, x_c + b_r\Big)$$

A escala é a mesma em toda a linha e sai da soma. Com ativações inteiras, o mesmo argumento deixa a
soma inteira e junta as escalas num multiplicador [Jacob 2018, §2.2, Eq. 3 e 4]. No W8A32, as
ativações são float, então o kernel acumula em float e multiplica pela escala uma vez por linha:

```cpp
T acc = 0;
for(TI i = LAYER_SPEC::INPUT_DIM >> 2; i > 0; i--){
    acc += (T)*q++ * *x++;   // 4x, desenrolado
    ...
}
for(TI i = LAYER_SPEC::INPUT_DIM % 4; i > 0; i--){
    acc += (T)*q++ * *x++;
}
acc = acc * *scale++ + *bias++;
*y++ = activation<...>(acc);
```

O laço é o do kernel float do RLtools (`nn/layers/dense/operations_arm/opt.h`). O kernel W8A32
(`operations_w8a32.h`, no fork) acrescenta a conversão `(T)q` e a escala por linha.

### 6.2 Exatidão da conversão

Um float32 tem 24 bits de significando e representa exatamente todo inteiro de módulo até $2^{24}$.
Como $|q| \le 127$, a conversão `(float)q` é exata. As diferenças entre o kernel W8A32 e o mesmo
modelo no kernel float vêm da ordem das somas e do arredondamento de float32.

### 6.3 O artefato `deq` como oráculo

O `deq` é o modelo quantizado em forma de checkpoint float, com $W = s\,q$ (quantização simulada,
seção 2.4), e roda no kernel float que já existia. Com ele dá para medir o efeito da quantização no
controle antes de o kernel int8 existir. Ele também é a referência do kernel int8, que deve
reproduzi-lo com $\max |\Delta| \le 10^{-5}$. Usar o `deq` como oráculo é escolha deste trabalho.

### 6.4 Custo do kernel

Sem SIMD, cada peso passa por uma carga de int8 e uma conversão para float antes da multiplicação,
e o W8A32 fica mais lento que o float na ESP32-S3 (seção 8). Em modelos pequenos, o kernel pesa
pouco no tempo total. No TFLite Micro, os kernels otimizados do CMSIS-NN aceleram mais de 4 vezes
um modelo de visão e só 25 % o modelo Hotword, porque nele pouco tempo vai para os cálculos dos
kernels [David 2021, §5.2].

## 7. Quantização em aprendizado por reforço

O QuaRL avaliou PTQ em políticas de vários algoritmos e ambientes. Os pesos e as ativações são
quantizados e desquantizados, simulando o erro, e o erro relativo médio no retorno fica entre 2 % e
5 % em int8 e fp16 [Krishnan 2022, §3.2, Tab. 2].

Ferraro et al. aplicaram PTQ a um agente robótico de RL baseado em imagens, calibrado com 1000
imagens. Em simulação, a política quantizada e a float tiveram desempenho parecido
[Ferraro 2022, Tab. 2].

Este trabalho quantiza só os pesos, a 8 bits, e mede a diferença em malha fechada com episódios
pareados. A diferença de sucesso ficou dentro do piso de ruído de 1 p.p. em todas as variantes
(seção 8).

## 8. Resultados em resumo

Os números abaixo vêm de `quantizacao/resultados/*.json` e `quantizacao/artefatos/*/artefato.json`,
os mesmos do `quantizacao/RESULTADOS.md`. O controle foi medido em 100 episódios em malha fechada,
seeds 10000 a 10099, iguais para todos os artefatos.

| Artefato | Sucesso | Retorno | Δretorno | \|Δa\| médio | max \|W − s·q\| / s |
|---|---|---|---|---|---|
| `float` | 0,98 | 945,9 | base | base | |
| `deq_b8_row` | 0,98 | 944,7 | −0,12 % | 2,61 × 10⁻³ | 0,500 |
| `deq_b8_tensor` | 0,98 | 945,1 | −0,08 % | 3,20 × 10⁻³ | 0,500 |
| `deq_b8_row_gptq` | 0,98 | 945,9 | +0,01 % | 1,05 × 10⁻³ | 2,04 |
| `w8a32_b8_row` | 0,98 | 944,6 | −0,14 % | 2,61 × 10⁻³ | |
| `w8a32_b8_row_gptq` | 0,98 | 946,0 | +0,01 % | 1,05 × 10⁻³ | |

Na ESP32-S3 a 240 MHz:

| | float | `w8a32_b8_row` |
|---|---|---|
| Ciclos por inferência (mediana, N = 1024) | 11 086 | 12 488 (+12,6 %) |
| Tempo | 46,2 µs | 52,0 µs |
| Flash da política | 6618 B | 3261 B (−50,7 %) |
| Flash total | | −4,0 % |
| Parâmetros | 5508 B | 1832 B |

Em 300 episódios pareados (diário técnico, `quantizacao/w8a32/IMPLEMENTACAO.md`), o max ficou em
+0,0 p.p. e −0,03 % contra a float, e o `gptq_bc` em +0,3 p.p. e +0,06 %. Na política anterior,
`td3_s0`, o max teve +3,7 p.p. de sucesso sobre a float (McNemar, p = 0,007), e esse ganho não se
repetiu na `td3_s1_40k`.

## 9. Referências

Arquivos em `~/quant-doc` (a pasta `quant/` aparece abreviada como `q/`):

- [Banner 2019] R. Banner, Y. Nahshan, D. Soudry. *Post-training 4-bit quantization of convolutional networks for rapid-deployment.* NeurIPS 2019. `q/NeurIPS-2019-post-training-4-bit-quantization-of-convolutional-networks-for-rapid-deployment-Paper.pdf`
- [David 2021] R. David et al. *TensorFlow Lite Micro: Embedded Machine Learning on TinyML Systems.* MLSys 2021. `q/MLSys-2021-tensorflow-lite-micro-embedded-machine-learning-for-tinyml-systems-Paper.pdf`
- [Ferraro 2022] S. Ferraro et al. *Computational Optimization of Image-Based Reinforcement Learning for Robotics.* Sensors 22(19):7382, 2022. `q/sensors-22-07382-v2.pdf`
- [Frantar 2022] E. Frantar, D. Alistarh. *Optimal Brain Compression: A Framework for Accurate Post-Training Quantization and Pruning.* NeurIPS 2022. `q/NeurIPS-2022-optimal-brain-compression-a-framework-for-accurate-post-training-quantization-and-pruning-Paper-Conference.pdf`
- [Frantar 2023] E. Frantar, S. Ashkboos, T. Hoefler, D. Alistarh. *OPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers* (GPTQ). ICLR 2023. `5595_optq_accurate_quantization_for.pdf`
- [Gray 1998] R. M. Gray, D. L. Neuhoff. *Quantization.* IEEE Transactions on Information Theory 44(6), 1998. `q/Quantization.pdf`
- [Hasanpour 2025] M. A. Hasanpour, X. Fafoutis, M. Roveri. *A Survey of Quantization Techniques in Embedded AI Toolchains.* IEEE AIoT 2025. `q/A_Survey_of_Quantization_Techniques_in_Embedded_AI_Toolchains.pdf`
- [Krishnan 2022] S. Krishnan et al. *QuaRL: Quantization for Fast and Environmentally Sustainable Reinforcement Learning.* TMLR, 2022. `q/36_QuaRL_Quantization_for_Fast.pdf`
- [Nagel 2019] M. Nagel, M. van Baalen, T. Blankevoort, M. Welling. *Data-Free Quantization Through Weight Equalization and Bias Correction.* ICCV 2019. `q/Data-Free_Quantization_Through_Weight_Equalization_and_Bias_Correction.pdf`
- [Nagel 2020] M. Nagel, R. A. Amjad, M. van Baalen, C. Louizos, T. Blankevoort. *Up or Down? Adaptive Rounding for Post-Training Quantization.* ICML 2020. `q/nagel20a.pdf`

Fora de `~/quant-doc`, também citadas nos slides:

- [LiteRT] Google. *LiteRT 8-bit quantization specification.* ai.google.dev/edge/litert/models/quantization_spec (acesso em 18/11/2026).
- [Jacob 2018] B. Jacob et al. *Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference.* CVPR 2018. arXiv:1712.05877.

## 10. Como compilar e de onde vêm os números

Slides em Typst com o template [`black-angular-frame`](https://github.com/mntsx/black-angular-frame)
0.1.1 (MIT), copiado em `vendor/black-angular-frame/`. A única mudança é `_nav-compact-threshold`, de 4
para 20, para a barra superior sempre mostrar uma bolinha por slide em vez do contador numérico.

```bash
# da raiz do repositório (o --root deixa o Typst ler quantizacao/resultados e quantizacao/artefatos)
typst compile --root . --font-path quantizacao/apresentacao/fonts quantizacao/apresentacao/main.typ
```

- `main.typ`: os slides.
- `dados.typ`: lê `quantizacao/resultados/*.json` e `quantizacao/artefatos/*/artefato.json`, e calcula
  os Δ com as mesmas fórmulas do `quantizacao/validacao/resultados.py`. Se os resultados forem
  regerados, basta recompilar.
- `fonts/`: IBM Plex (OFL 1.1), copiadas do repositório do template; sem elas o Typst cai em fontes
  de reserva. Os avisos de "liberation sans/serif" são das fontes de reserva do template e não
  afetam o PDF.
- `assets/ufal-extenso-cor.png`: brasão colorido da UFAL, baixado de ufal.br (identidade visual,
  `brasao/por-extenso/png.png`).

### Números que não vêm dos JSON

Aparecem só nos slides "max × gptq_bc" e "Correção numérica do kernel", e são da `td3_s1_40k`:
- 300 episódios;
- oráculo ≤ 4,5e-7.

Eles vêm de `quantizacao/w8a32/IMPLEMENTACAO.md`, seção "Troca da política de origem". O resultado da
`td3_s0` (+3,7 p.p., p = 0,007) vem de `quantizacao/resultados/deq_row_x_gptq/README.md`.

### Onde cada citação foi conferida

| Citação | Trecho conferido |
|---|---|
| [Gray 1998] | p. 2325: quantizador uniforme, níveis equiespaçados e limiares no meio; regiões granular e de saturação. p. 2326: distorção média Δ²/12 em alta resolução e a regra de 6 dB por bit |
| [Hasanpour 2025, §III] | Eq. 1 e 2, $x_{int} = \mathrm{round}(x/s) + z$ e $\hat x = s(x_{int} - z)$; simétrico com $z = 0$; por tensor e por canal; PTQ e QAT; fake e real quantization |
| [Hasanpour 2025, §V-A] | TFLite: pesos simétricos por canal, ativações assimétricas por tensor; dynamic-range quantization com pesos INT8 e ativações em float |
| [LiteRT] | especificação de quantização 8 bits: *"Weights are symmetric: forced to have zero-point equal to 0"*, faixa `[-127, 127]`, `FULLY_CONNECTED` com pesos *per-axis (dim = 0)* |
| [Jacob 2018, §2.2, Eq. 3 e 4] | as escalas saem da soma ($M = S_1 S_2 / S_3$); §2.1, Eq. 1, $r = S(q - Z)$ |
| [Banner 2019, §3; §4; §5.1] | p. 3: clip em $[-\alpha, \alpha]$, $\Delta = 2\alpha/2^M$ e Eq. 3 do erro quadrático médio. p. 5 e 6: correção de média e variância por canal (Eq. 12 e 13). p. 6: *"We found no advantage in doing any kind of weight clipping"* |
| [Nagel 2020, §2; §3.2; §3.3] | p. 2: Taylor de segunda ordem (Eq. 2 a 4), exemplo da Hessiana, 48 de 100 arredondamentos estocásticos melhores que o mais próximo (Tab. 1). p. 4: Eq. 20, objetivo por linha. p. 5: a versão independente *"does not account for the quantization error introduced due to the previous layers"* |
| [Frantar 2022, §2; §3; §4; §5] | p. 3: *"independent compression of each layer"*, *"performs on par to sequential ones for uniform quantization"*. p. 4: Eq. 2 (problema por camada) e Eq. 3 (OBS). p. 5: linhas sem interação, $H = 2XX^T$. p. 7: OBQ, Eq. 6 e 7 |
| [Frantar 2023, §3 a §5, Alg. 1] | p. 3: Eq. 1 e grade *"fixed before the process"*. p. 4: Eq. 2 e 3, custo $O(d_{row} d_{col}^3)$, Step 1 e o custo reduzido. p. 5: Step 2 ($B = 128$), Step 3 (amortecimento de *"1% of the average diagonal value"*, Cholesky) e Algoritmo 1. p. 6: 128 segmentos de calibração, grade assimétrica min-max por linha, entradas do bloco já quantizado |
| [Nagel 2019, §3.1; §3.2; §4.2] | p. 3: exemplo $[-128, 128]$ e $(-0{,}5;\ 0{,}5)$ a 8 bits; erro com média não nula e Eq. 1. p. 5: $\tilde y = y + \epsilon x$, Eq. 16 e 17, subtração no bias; §4.2.1: $E[x]$ medido quando há dados ou não há batch normalization |
| [Krishnan 2022, §3.2, Tab. 2] | p. 7: *"The mean of int8 and fp16 relative errors ranges between 2% and 5%"*; pesos e ativações quantizados e desquantizados para simular o erro |
| [Ferraro 2022, §3.3; Tab. 2] | p. 12: PTQ (calibração com 1000 imagens), *"both systems perform similarly"* em simulação |
| [David 2021, §5.2] | p. 9: CMSIS-NN *"more than a 4x speedup"* no VWW e *"only 25% better"* no Hotword, *"because less time goes to the kernel calculations"* |
