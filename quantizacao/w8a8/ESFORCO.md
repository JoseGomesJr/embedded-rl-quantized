# Esforço: W8A32 × W8A8 no RLtools

Avaliação para decidir por onde começar. As horas são estimativas, não medidas, para o Dev A
(quantização). O trabalho do Dev B (ambiente de validação, [#7–#11](README.md)) é **o mesmo nos
dois casos**, porque o fluxo recebe qualquer artefato de política.

## O que cada um exige

| Peça | W8A32 (só pesos int8) | W8A8 (pesos e ativações int8) |
|---|---|---|
| Capability com `PARAMETER_TYPE` | igual | igual |
| Tipo de parâmetro | pesos `values` int8 + `scales` float `[OUT]`; bias continua `Plain` float | pesos int8 + `multiplier`/`shift` + zero-point + `inv_scale`/`output_scale` + LUT; bias int32 |
| Overloads (genérico + `arm::OPT`) | igual | igual |
| Kernel | cópia do laço do `opt.h` com `(float)w`, e `acc·scale[r] + bias` no fim; ativação float igual | acumulação int32, requantização gemmlowp, LUT, quantização na entrada, desquantização na saída |
| Buffers entre camadas do MLP | continuam float, sem mudança | int8 via `UseCase<mlp::BuffersTag, int8_t>` |
| Dataset de calibração (#2) | **não precisa** | precisa |
| Calibração | só absmax por linha dos pesos | min/max e P99,9 das ativações, S/Z, M0/shift, LUT encadeada com `fast_tanh` |
| Emissor | header com valores e escalas | header com todos os campos acima |
| Testes C++ | escala e kernel contra o float | requantização (casos gemmlowp), saturação, zero-point, LUT, fronteiras |
| Risco na malha fechada (S3) | baixo: o erro só vem dos pesos | médio: ativações quantizadas + tanh por LUT; plano B possível |

## Estimativa (Dev A)

| Item | W8A32 | W8A8 |
|---|---|---|
| Capability + tipo | 1,5–2,5 h | 2,5–4,5 h |
| Kernel | 1–2 h | 4–7 h |
| Coletor | — | 1–2 h |
| Calibração e parâmetros | 0,5–1 h | 4–6 h |
| Emissor | 1–2 h | 2–3 h |
| Testes C++ | 1 h | 2–3 h |
| Ajuste até passar na S3 | 0–1 h | 2–6 h |
| **Total** | **≈ 5–9 h** | **≈ 18–31 h** |

O W8A8 custa **cerca de 3×** o W8A32 no lado do Dev A. A diferença inteira está no que só existe
com ativações int8: a calibração, a requantização, a LUT e as fronteiras.

## O que se aproveita ao fazer W8A32 antes

Vale para o W8A8, sem retrabalho:
- o 3º parâmetro da capability;
- o esqueleto do tipo por `CATEGORY_TAG`;
- os dois overloads (o maior risco de template, porque compila ou não no Zephyr);
- o esqueleto do emissor;
- o define `POLICY_*` no fluxo do Dev B.

Fica só no W8A32 (descartável): o kernel com escala float e os campos `scales`, ≈ 2–4 h.

## O que cada um responde da pergunta

| | W8A32 | W8A8 |
|---|---|---|
| Memória dos parâmetros | ≈ 5,5 kB → ≈ 1,8 kB (≈ 3×) | ≈ 1,8 kB + requant e LUTs |
| Controle | impacto de quantizar **os pesos** | impacto de quantizar **pesos e ativações** (aritmética inteira) |
| Latência no M7 (sem SIMD) | provavelmente **igual ou pior** que o float: cada peso precisa de extensão de sinal + `VCVT` antes da FMA | ganho modesto, vindo mais da LUT no lugar do FAST_TANH (que tem divisão) do que dos MACs |

Ponto importante para as expectativas: no M7 com FPU, o ganho de latência do int8 vem do SIMD
(`SMLAD`, 2 MAC/ciclo), que está fora do escopo da 1ª versão. **Sem SIMD, nenhum dos dois deve
acelerar muito.** O resultado de latência, nos dois casos, é sobretudo "o que a quantização custa
ou economiza sem otimização específica".

## Recomendação

**Fazer o W8A32 primeiro, como degrau do W8A8**, e não como alternativa a ele:
- o esforço não é parecido (≈ 5–9 h contra ≈ 18–31 h);
- em ~1 semana o Dev A entrega um artefato quantizado real, e o Dev B passa a ter uma 2ª política no fluxo bem antes;
- valida cedo, com a parte mais simples, o encanamento de templates no RLtools, que é a maior incerteza;
- se o prazo apertar, o W8A32 já dá um resultado completo (memória, controle, latência) para a dissertação;
- o custo extra para chegar ao W8A8 por esse caminho é de ≈ 2–4 h.

Partir direto para o W8A8 só compensa se a S3 do W8A32 não interessar como resultado e o Dev A
tiver folga para absorver o risco de template e de calibração ao mesmo tempo.
