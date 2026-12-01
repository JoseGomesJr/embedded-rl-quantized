# Resultados W8A32

> Gerado por `quantizacao/validacao/resultados.py` a partir de `quantizacao/resultados/*.json`.
> Não edite à mão.

## Método

- **Controle (V4):** `evaluate.evaluate` do `sim/balancer`, `randomize=True`, `disturbances=True`, seeds de avaliação 10000+ (contrato §8).
- **V3:** obs registradas nos rollouts da política `float` nas mesmas seeds; |Δa| = |ação do artefato − ação da float| nessas obs.
- **Inferência no host:** kernel real do RLtools via `CheckpointPolicy(..., arm_opt=True)` = `g++ -O3 -ffast-math -DHOST_ARM_OPT` + o `define` do manifesto (as flags do firmware).
- **Fork do RLtools:** `f6290eea2a1c`.
- **Δ:** contra o `float` com o mesmo número de episódios. S3: Δsucesso ≥ −2 p.p. e Δretorno ≥ −2 % (piso de ruído 1 p.p.; entre 1 e 2 p.p., 300 episódios).
- **Placa (Z2):** ESP32-S3 DevKitC-1U a 240 MHz.
- **Ciclos (Z2):** `timing_counter_get` do Zephyr (CCOUNT no ESP32-S3, DWT no STM32) em volta de um `rlt::evaluate`, IRQs desligadas, N = 1024 execuções medidas, depois de 100 de aquecimento descartadas; valores brutos. `-O3 -ffast-math`.
- **Memória (Z2):** *política* = pesos, escalas, bias, código da inferência e buffers (sem o gabarito, o self-test e a `tanhf` da libc); *total* = `rom_report`/`ram_report`, sem as seções `*dummy` do ESP32.

### Controle (host, V4 + V3) — 100 episódios, seeds 10000+

| id | sucesso | Δsucesso (p.p.) | retorno | Δretorno (%) | RMS θ (°) | \|x\| final (m) | \|a\| médio | V3 \|Δa\| média | V3 máx | V3 P99 |
|---|---|---|---|---|---|---|---|---|---|---|
| `float` | 0,98 | — | 945,9 | — | 3,82 | 0,209 | 0,320 | 0,00e+00 | 0,00e+00 | 0,00e+00 |
| `deq_b8_row` | 0,98 | +0,0 | 944,7 | -0,12 | 3,75 | 0,212 | 0,317 | 2,61e-03 | 2,56e-02 | 1,29e-02 |
| `deq_b8_tensor` | 0,98 | +0,0 | 945,1 | -0,08 | 3,74 | 0,210 | 0,317 | 3,20e-03 | 2,64e-02 | 8,52e-03 |
| `deq_b8_row_gptq` | 0,98 | +0,0 | 945,9 | +0,01 | 3,83 | 0,209 | 0,321 | 1,05e-03 | 6,06e-03 | 3,64e-03 |
| `w8a32_b8_row` | 0,98 | +0,0 | 944,6 | -0,14 | 3,76 | 0,212 | 0,318 | 2,61e-03 | 2,56e-02 | 1,29e-02 |
| `w8a32_b8_row_gptq` | 0,98 | +0,0 | 946,0 | +0,01 | 3,83 | 0,209 | 0,321 | 1,05e-03 | 6,06e-03 | 3,64e-03 |

### Análise do controle (#8, 100 episódios)

Critério S3 (contrato §8): Δsucesso ≥ −2 p.p. e Δretorno ≥ −2 %; entre −1 e −2 p.p., repetir com 300 episódios. O S3 decide sobre o `deq_b8_row`; as demais variantes usam o mesmo critério como referência.

| id | Δsucesso (p.p.) | Δretorno (%) | veredito |
|---|---|---|---|
| `deq_b8_row` | +0,0 | -0,12 | passa |
| `deq_b8_tensor` | +0,0 | -0,08 | passa |
| `deq_b8_row_gptq` | +0,0 | +0,01 | passa |

**S3 (`deq_b8_row`): passa.**

#### `gptq_bc` × `max` (mesma granularidade e bits)

| par | \|Δsucesso\| max → gptq (p.p.) | \|Δretorno\| max → gptq (%) | V3 média max → gptq | V3 P99 max → gptq | V3 média: redução |
|---|---|---|---|---|---|
| `deq_b8_row` → `deq_b8_row_gptq` | 0,0 → 0,0 | 0,12 → 0,01 | 2,61e-03 → 1,05e-03 | 1,29e-02 → 3,64e-03 | 2,5× |

### Alvo (Z2): ciclos, memória e self-test

| id | clock (MHz) | ciclos mediana | mín | máx | P99 | desvio | N | flash política (B) | RAM política (B) | flash total (B) | RAM total (B) | self-test média \|Δ\| | máx \|Δ\| |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `float` | 240 | 11086 | 11063 | 11112 | 11110 | 23,5 | 1024 | 6618 | 312 | 83916 | 27488 | 6,74e-08 | 1,79e-07 |
| `w8a32_b8_row` | 240 | 12488 | 12465 | 12514 | 12512 | 23,5 | 1024 | 3261 | 312 | 80564 | 27488 | 8,95e-08 | 2,38e-07 |
| `w8a32_b8_row_gptq` | 240 | 12488 | 12465 | 12514 | 12512 | 23,5 | 1024 | 3261 | 312 | 80568 | 27488 | 9,28e-08 | 2,68e-07 |

### Impactos: float × W8A32 (#12)

| medida | `float` | `w8a32_b8_row` | `w8a32_b8_row_gptq` |
|---|---|---|---|
| sucesso | 0,98 | 0,98 (+0,0 p.p.) | 0,98 (+0,0 p.p.) |
| retorno | 945,9 | 944,6 (-0,1 %) | 946,0 (+0,0 %) |
| V3 \|Δa\| média | 0,00e+00 | 2,61e-03 | 1,05e-03 |
| ciclos (mediana) | 11086 | 12488 (+12,6 %) | 12488 (+12,6 %) |
| tempo (µs) | 46,2 | 52,0 (+12,6 %) | 52,0 (+12,6 %) |
| jitter máx − mín (ciclos) | 49 | 49 | 49 |
| flash política (B) | 6618 | 3261 (-50,7 %) | 3261 (-50,7 %) |
| RAM política (B) | 312 | 312 (+0,0 %) | 312 (+0,0 %) |
| flash total (B) | 83916 | 80564 (-4,0 %) | 80568 (-4,0 %) |
| RAM total (B) | 27488 | 27488 (+0,0 %) | 27488 (+0,0 %) |

**Leitura (#10).** Modelo pequeno: a política float ocupa 7,9 % da flash do firmware, então a economia da política (-50,7 %) vira -4,0 % no total. O TFLite Micro (David et al., MLSys 2021, §5.2) mostra cautela parecida para a latência: em modelo pequeno, o kernel pesa menos. Os ciclos são só da inferência, sem a inicialização, como no TFLM. No `w8a32_b8_row`, a inferência leva 52,0 µs, 1,0 % do passo de 5 ms do simulador.
