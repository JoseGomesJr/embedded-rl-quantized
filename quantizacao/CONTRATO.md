# Contrato W8A32 — artefatos de política

Este documento fixa o que o **Dev A** (quantização) entrega e o que o ambiente do **Dev B**
(validação) consome. As atividades estão em [`w8a32/README.md`](w8a32/README.md). Toda mudança aqui
precisa ser avisada ao outro dev e obriga a regerar as referências afetadas.

Caminhos do RLtools são relativos a `rl-tools/include/rl_tools/` (fork `JoseGomesJr/rl-tools`).

## 1. Política de origem

| Item | Valor |
|---|---|
| Run | `td3_s1_40k` (ator TD3 do balancer, rltools pip 2.2.1; seed de treino 1, checkpoint do passo 40 000, escolhido nas seeds 40000+; ver `sim/balancer/out/td3_s1_40k/ORIGEM.md`) |
| Arquivo | `app/src/checkpoint.h` (igual a `sim/balancer/out/td3_s1_40k/checkpoint.h`) |
| sha1 (12) | `b574e1fe797d` |
| Até 28/11/2026 | `td3_s0` (sha1 `9a499535a830`); os resultados anteriores a essa data são dela |
| Modelo | sequential(MLP 8 → 32 → 32 → 1 com FAST_TANH, FAST_TANH, TANH; `td3_sampling`) |
| Parâmetros | 1312 pesos e 65 bias, float32 (5508 B) |

Se a política de origem mudar, todos os artefatos e referências são regerados. Seeds de **seleção** de checkpoint: 40000+ (separadas de avaliação, referência e calibração).

## 2. O que é um artefato

Um **artefato de política** é um diretório `quantizacao/artefatos/<id>/` com:

| Arquivo | Quem gera | Conteúdo |
|---|---|---|
| `checkpoint.h` | Dev A (o float é cópia da origem) | política no formato RLtools (§4) |
| `artefato.json` | Dev A | manifesto (§3) |
| `reference.h` | Dev B (#7) | pares de referência (§6) |

Os artefatos são versionados no git (são headers pequenos). Os `.so` gerados dentro deles não são
(o `.gitignore` já ignora `*.so`).

### Identificadores

| `id` | Tipo | Kernel | Para quê |
|---|---|---|---|
| `float` | `float` | `opt.h` | linha de base |
| `deq_b8_{row,tensor}` | `deq` | `opt.h` | método `max`: impacto no controle, exato e sem kernel (#8): W = s·q em float |
| `deq_b8_row_gptq` | `deq` | `opt.h` | método `gptq_bc` (GPTQ + bias correction, §5) |
| `w8a32_b8_row` | `w8a32` | `operations_w8a32.h` | a política quantizada de verdade (#11), método `max` |
| `w8a32_b8_row_gptq` | `w8a32` | `operations_w8a32.h` | idem, método `gptq_bc` |

São 3 variantes `deq` e 2 `w8a32`, todas em int8 (o que vai para a placa). O sufixo `_gptq` sempre quer dizer GPTQ **e** bias correction. O
kernel é o mesmo para as duas `w8a32_*`: muda só o conteúdo de `q`, `s` e dos bias.

## 3. Manifesto `artefato.json`

```json
{
  "id": "w8a32_b8_row",
  "tipo": "w8a32",                    // "float" | "deq" | "w8a32"
  "define": "POLICY_W8A32",           // null para "float" e "deq"
  "origem": {"run": "td3_s1_40k", "sha1": "b574e1fe797d"},
  "quantizacao": {"bits": 8, "granularidade": "row", "metodo": "max"},  // null para "float"; metodo: "max" | "gptq_bc"
  "calibracao": null,                 // gptq_bc: {"seed0": 30000, "episodios": 10}
  "bytes_parametros": 1832,           // pesos + escalas + bias, como gravados
  "erro_pesos": {"max_abs": 0.0, "max_rel_escala": 0.5}, // max |W − s·q| e max |W − s·q| / s (> 0,5 no gptq_bc)
  "gerado_por": "quantizacao/ptq/w8a32.py",
  "rltools_fork": "<commit do fork onde está o tipo/kernel; null se não usa>"
}
```

O ambiente do Dev B lê **só** o manifesto para saber como compilar: `define` vira `-D<define>` e
entra na chave de cache do `.so`.

## 4. Formato do `checkpoint.h`

### Comum a todos
- O namespace raiz é `policy`, com `policy::TYPE` e `policy::module`, como no `checkpoint.h` atual.
- Entrada `[1,1,8]` e saída `[1,1,1]` em float; `T = TYPE::SPEC::TYPE_POLICY::DEFAULT = float`.
- Compila com `RL_TOOLS_DISABLE_DYNAMIC_MEMORY_ALLOCATIONS` (tensores `CONST`, sem `malloc`).
- Floats emitidos em hexfloat com sufixo `f`, como o RLtools (`float.hex()` em maiúsculas), para que o valor seja exato.

### `float` e `deq`
- A mesma estrutura do `checkpoint.h` de origem.
- No `deq`, só mudam os `memory[]` dos blocos `weights` das 3 densas: `W_deq = float32(s_r) · float32(q_rc)`, calculado em float32.
- No `deq_*_gptq`, mudam também os `memory[]` dos blocos `biases` (os bias corrigidos, §5). A estrutura não muda.

### `w8a32`
Partindo do `checkpoint.h` de origem:
1. `#include <rl_tools/nn/parameters/quantized_w8a32.h>` no topo.
2. Toda ocorrência de `nn::capability::Forward<true, true>` vira `nn::capability::Forward<true, true, nn::parameters::QuantizedW8A32>`: as 3 densas, o MLP e o `model_definition`. A `td3_sampling` (`Forward<true, false>`) não muda.
3. Em cada `namespace weights { ... }` das 3 densas, o bloco `parameters_memory` dá lugar a:
   - `namespace values_memory`: `constexpr int8_t memory[] = {...}` (decimais), com `SHAPE = Shape<unsigned long, OUT, IN>` e `RowMajorStride`, `CONST = true`;
   - `namespace scales_memory`: `constexpr float memory[] = {...}` (hexfloat), com `SHAPE = Shape<unsigned long, OUT>`;
   - `constexpr ...QuantizedW8A32::Instance<PARAMETER_SPEC> parameters = {values_memory::container, scales_memory::container};`
4. Os blocos `biases` ficam **idênticos** à origem no método `max`. No `gptq_bc`, só o `memory[]` deles muda, igual ao `deq` do mesmo método.

### Tipo no fork (Dev A, #3/#4)

| Símbolo | Arquivo | Definição |
|---|---|---|
| `nn::capability::Forward<DYN, CONST, PARAMETER_TYPE = nn::parameters::Plain>` | `nn/capability/capability.h` | `CHANGE_PARAMETERS` preserva o `PARAMETER_TYPE` |
| `nn::parameters::QuantizedW8A32` | `nn/parameters/quantized_w8a32.h` | `Specification` = `Plain::Specification`; `Instance<SPEC>` = `Plain::Instance<SPEC>` se `SPEC::CATEGORY_TAG` for `categories::Biases`, senão a struct de pesos |
| Pesos | idem | `Tensor<int8_t, [OUT,IN], RowMajor, CONST> values;` e `Tensor<float, [OUT], CONST> scales;`, nessa ordem |
| Kernel | `nn/layers/dense/operations_w8a32.h` | `evaluate` para `DEVICE&` e para `devices::arm::OPT&`; inclui `operations_generic.h` e é incluído **no lugar** do `opt.h` |

## 5. Esquema de quantização

Para cada camada densa, em int8, com $Q = 127$ (faixa restrita $[-127, 127]$, sem o −128):

- **Por linha (`row`):** $s_r = \max_c |W_{rc}| / Q$. **Por tensor (`tensor`):** $s_r = \max_{r,c} |W_{rc}| / Q$, igual para todas as linhas.
- $q_{rc} = \mathrm{clip}(\mathrm{rint}(W_{rc} / s_r), -Q, Q)$, com `np.rint` (meio para o par), em float64; o resultado é guardado em int8.
- $s_r$ é guardado em float32. Uma linha toda zero tem $s_r = 1$ e $q = 0$.
- A conta é feita uma vez, offline, no Dev A. **O int8 e o $s_r$ emitidos são a definição** (não há reimplementação do arredondamento em C++).
- **Método `gptq_bc`** (só `row`), calibrado nas entradas de cada camada em 10 rollouts da política float (seeds 30000–30009, ≈ 10000 obs):
  - **GPTQ** (Frantar et al., 2023): mesmas escalas $s_r$ do `max`; as colunas são quantizadas em ordem, e o erro de cada uma é compensado nas seguintes com $H^{-1}$, $H = X^\top X + 0{,}01\,\overline{\mathrm{diag}(H)}\,I$. Minimiza $\lVert X W^\top - X \hat W^\top \rVert$, não $|W - \hat W|$; por isso $|W - s q|$ pode passar de $s/2$.
  - **Bias correction** (Nagel et al., 2019): $b'_r = b_r + \sum_c (W_{rc} - s_r q_{rc})\,\mathbb{E}[x_c]$, em float32, com a média das mesmas entradas de calibração.
- A semântica do kernel: $y_r = \mathrm{act}\big(\sum_c (\mathrm{float})q_{rc}\, x_c \cdot s_r + b_r\big)$, acumulando em float na ordem do `opt.h`.

## 6. Referência (`reference.h`, Dev B)

- Gerada pelo `CheckpointPolicy` do artefato com `arm_opt=True` (`-O3 -ffast-math -DHOST_ARM_OPT`, mais o `define` do manifesto): o mesmo device e as mesmas flags do firmware.
- As obs são as **mesmas para todos os artefatos**: 32 passos do episódio com seed 20000, controlado pela política **float**. Assim as ações são comparáveis entre artefatos.
- Formato igual ao atual: namespace `balancer_reference`, com `run`, `rltools_version`, `N`, `OBS_DIM`, `ACTION_DIM`, `input`, `output`, mais `artifact[] = "<id>"`. Valores com 9 dígitos significativos (`%.9e`), reaproveitando o `write_reference` do `sim/balancer/train_td3.py`.
- Para `float`, o `reference.h` gerado tem de bater com o atual (`app/src/reference.h`).

## 7. Como o ambiente consome um artefato

| Onde | Como |
|---|---|
| `CheckpointPolicy` (host) | `CheckpointPolicy("quantizacao/artefatos/<id>/checkpoint.h", arm_opt=True, define=<do manifesto>)`; o nome do `.so` inclui o define |
| `app/` (Z1/Z2) | `west build ... -- -DPOLICY_ARTIFACT=<caminho do diretório>`: o diretório entra no include path, `policy.cpp` inclui `checkpoint.h` e `reference.h` dele, e o `define` vira `-D`. Sem `POLICY_ARTIFACT`, usa `artefatos/float` |
| `host-selftest/` (H2) | o mesmo, com `-I<diretório> -D<define>` |

## 8. Critérios

| Teste | Quem | Critério |
|---|---|---|
| Oráculo do kernel (#4) | Dev A | cada `w8a32_*` contra o `deq` do mesmo método (`w8a32_b8_row` × `deq_b8_row`, `w8a32_b8_row_gptq` × `deq_b8_row_gptq`), no host (`DefaultCPU` e `arm_opt`), nas obs do `reference.h` + 1000 obs aleatórias: max \|Δ\| ≤ 1e-5 |
| Self-test (#9, #11) | Dev B | artefato contra o seu `reference.h`: média de \|Δ\| < 1e-5 (o mesmo limiar de hoje), max \|Δ\| reportado; em H2, Z1 e Z2 |
| V4 (#6, #8, #11) | Dev B | 100 episódios, seeds 10000–10099, `randomize=True`, `disturbances=True` (os defaults do `evaluate`) |
| V3 (#6, #8, #11) | Dev B | obs registradas nos rollouts **da política float** nas seeds do V4; ação do artefato × ação do float nessas obs: média, máximo, P99 de \|Δa\| |
| S3 (#8) | Dev B | `deq_b8_row`: Δsucesso ≤ 2 p.p. e Δretorno ≤ 2 % contra o `float`. Piso de ruído 1 p.p.; entre 1 e 2 p.p., repetir com 300 episódios |
| `w8a32_*` × `deq` do mesmo método (#11) | Dev B | V4 com a mesma taxa de sucesso e retorno dentro de 0,5 % |

Seeds: avaliação 10000+, referência 20000, calibração 30000+. Nunca usar seeds de avaliação para gerar artefatos.

## 9. Resultados

- Um JSON por artefato e ambiente em `quantizacao/resultados/<id>.<host|z2>.json`:
  - **host:** `{"id", "v4": {success, return, rms_theta_deg, final_abs_x, mean_abs_a, episodes, seed0}, "v3": {mean, max, p99}}`;
  - **z2:** `{"id", "clock_hz", "ciclos": {mediana, min, max, p99, desvio, n, descartadas}, "flash_politica_b", "ram_politica_b", "flash_total_b", "ram_total_b", "abs_diff", "max_abs_diff"}`.
- `quantizacao/RESULTADOS.md` tem uma linha por artefato, gerada a partir desses JSON, e a seção de método (clock, N, descarte, seeds, flags, commit do fork).

