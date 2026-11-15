# Atividades, fase 2: kernel W8A8 próprio (um desenvolvedor)

Depois do checkpoint **CK** da [fase 1](ATIVIDADES-CMSIS-NN.md), o objetivo é um kernel W8A8
especializado em tempo de compilação que elimine o overhead do CMSIS-NN nestas camadas pequenas.
O estudo completo (onde o CMSIS-NN gasta tempo, o que o M7 permite, o desenho e as estimativas)
está em [KERNEL-PROPRIO.md](KERNEL-PROPRIO.md). As variantes **Q0, Q1, Q2 e Q2-SR** são definidas
no [§5.3](KERNEL-PROPRIO.md#53-escada-de-variantes-ablação).

**Prazo:** esta fase fica fora da entrega de 09/12/2026 (ver o
[corte da fase 1](ATIVIDADES-CMSIS-NN.md#escopo-até-09122026-corte)). Como o B5 foi cortado, a
referência bit-exata da fase 2 é o CK reduzido, validado contra o NumPy da B2.

Toda a fase é de **um desenvolvedor**. Os testes V0–V6 estão no
[README §5](README.md#5-testes-de-validação).

## O que a fase 1 entrega e esta fase usa

| Da fase 1 | Usado em |
|---|---|
| App a 480 MHz e medição com `timing.h` (B3) | todas as medições |
| Tipo `Quantized` W8A8, conversor e V0 W8A8 (B4, A4, B2) | K4 |
| Kernel W8A8 genérico bit-exato (B5) | referência em x86 de K5–K7 |
| CK medido por camada, na placa | linha de base de K2, K5, K6, K8 |
| `RESULTADOS.md` com float, W8A32 e CK | K8 |

## Ordem

```
K1 ─ K2 ─ K3 ─ K4 ─ K5 ─ K6 ─ K7 ─ K8
```

K1 (microbenchmarks) pode começar antes do fim da fase 1, porque não depende do CK. K2 e K3 vêm
antes do kernel porque fixam como e contra o que tudo será medido: sem elas, um ganho do Q2 pode
ser só posicionamento de memória ou uma linha de base float fraca.

Depois do CK, o objetivo é um kernel W8A8 especializado em tempo de compilação que elimine o
overhead do CMSIS-NN nestas camadas pequenas. O estudo completo (onde o CMSIS-NN gasta tempo, o que
o M7 permite, o desenho e as estimativas) está em [KERNEL-PROPRIO.md](KERNEL-PROPRIO.md). As
variantes **Q0, Q1, Q2 e Q2-SR** são definidas no [§5.3](KERNEL-PROPRIO.md#53-escada-de-variantes-ablação).

### K1 — Microbenchmarks no alvo e fallback das intrínsecas

**Objetivo:** substituir a tabela de ciclos que a ARM não publica por medições próprias, e ter
as intrínsecas funcionando também em x86.

**Passos:**
1. App de bancada (`quantizacao/bench/`, Zephyr) com `CONFIG_TIMING_FUNCTIONS=y`, seguindo o
   [protocolo do §9](KERNEL-PROPRIO.md#9-protocolo-de-medição): IRQs desligadas, DSB/ISB,
   quente e frio, N ≥ 1000, mediana/mín/máx/P99.
2. Blocos desenrolados com dados em DTCM: `LDR+SXTB16+SMLAD`, `LDR+SMLAD`, `VLDR+VFMA` com 1 e 4
   acumuladores, `fast_tanh` float, `tanh` float, LUT int8, requantização double × single rounding.
3. Para cada bloco, guardar o disassembly (`objdump -d`) ao lado do número.
4. Comparar intrínseca ACLE (`__smlad`, `__sxtb16`) contra asm sem `volatile` e contra o
   `asm volatile` do CMSIS-NN; e `__SXTB16_RORn` contra `__sxtb16(__ror(x, 8))` (o GCC 14 não
   funde).
5. Header `q8_intrinsics.h` com fallback em C sob `#if !defined(__ARM_FEATURE_DSP)`, validado
   contra os vetores de `modules/hal/cmsis_6/CMSIS/Core/Test/src/simd.c:322-366`.

**Pronto quando:** tabela de ciclos por bloco no `RESULTADOS.md` e o fallback passa nos vetores
do CMSIS 6 em x86.

**Armadilhas:** sem `asm volatile("" ::: "memory")`, o compilador move ou elimina o código medido.
Sem o overlay da K2, "DTCM" não existe: até lá, medir com dados em AXI e cache quente e anotar.

### K2 — TCM e posicionamento

**Objetivo:** poder colocar pesos, LUTs e código nas TCM e medir o efeito.

**Passos:**
1. Overlay da app (o mesmo arquivo do clock de 480 MHz do B3) com
   `chosen { zephyr,dtcm = &dtcm; zephyr,itcm = &itcm; }` (molde:
   `zephyr/boards/st/nucleo_h743zi/nucleo_h743zi.dts`).
2. Conferir no `.map` que as seções `.dtcm_data` e `.itcm` existem e que o boot copia os dados.
3. Variantes de posicionamento: pesos/LUT em flash (`const`), em DTCM (`__dtcm_data_section`);
   código em flash ou em ITCM (`__itcm_section` ou `zephyr_code_relocate(... ITCM_TEXT)`).
4. Medir o float atual e o CK em cada posicionamento, quente e frio.

**Pronto quando:** a app sobe com as TCM habilitadas e há uma tabela posicionamento × ciclos
para float e CK.

**Armadilhas:** dados `const` em DTCM precisam ser copiados no boot (vão para `.dtcm_data`, não
ficam em flash). A DTCM não é cacheável: com cache quente, AXI pode empatar com ela. A 480 MHz,
flash e AXI custam mais ciclos de CPU, então a diferença para a DTCM deve aparecer mais que a 240.

### K3 — Linha de base float justa

**Objetivo:** comparar o int8 com o melhor float razoável, não com o `opt.h` como está.

**Passos:**
1. Medir o `opt.h` atual separando GEMV de ativação (64 FAST_TANH com divisão + 1 `tanh`).
2. Variante do `opt.h` com 2–4 acumuladores independentes (o atual tem cadeia dependente de
   VFMA, ~3 ciclos por FMA).
3. FAST_TANH sem divisão (por exemplo, recíproco aproximado ou polinômio) e conferir o erro contra
   o V0 float e o V4.
4. Registrar as duas linhas (float atual e float justo) no V6.

**Pronto quando:** as duas linhas float estão medidas, com erro de ação e V4 do float justo
dentro do critério do README.

**Armadilhas:** trocar a ordem das somas muda o `abs_diff` em alguns ULP: o self-test float da
app continua com limiar 1e-5, então passa, mas registrar.

### K4 — Conversor emite o formato do kernel

**Depende de:** B4.

**Objetivo:** todo o trabalho offline do [§4](KERNEL-PROPRIO.md#4-o-que-o-conversor-passa-a-fazer-offline)
feito pelo conversor.

**Passos:**
1. Bias com o zero-point dobrado: $b'_r = b_r - Z_x \sum_c q_{w,rc}$ (int32).
2. Pesos em dois formatos: int8 em ordem natural (Q0/Q1) e int16 em pares na ordem "unordered"
   (Q2), conferindo a permutação com um teste que expande a entrada do mesmo jeito.
3. $M_{0,r}$ e $n_r$ como `constexpr`; asserção de que todo $n_r$ tem o sinal esperado.
4. LUTs encadeadas por camada ([§4.4](KERNEL-PROPRIO.md#44-tanh-por-lut-encadeada)); última camada
   com $S_x S_w$ em float.
5. Estender o V0 do B2 com: entrada expandida, acumuladores int32 por camada (antes da
   requantização) e o V0 do single rounding.

**Pronto quando:** o conversor gera um `checkpoint_q8.h` com todos esses campos e um teste em
NumPy, refazendo a rede com eles, bate bit a bit com o V0.

### K5 — Q0: porta especializada do CMSIS-NN

**Objetivo:** medir quanto se ganha **só** com especialização, sem mudar o algoritmo.

**Passos:**
1. Copiar a estrutura do laço DSP do CMSIS-NN (2 linhas × 4 colunas, `SXTAB16` com offset) para
   um template com dimensões constantes.
2. Epílogo especializado: requantização double rounding com constantes, `SSAT`, LUT; sem laço de
   resto.
3. Rede fundida numa função no `policy.cpp` (três camadas em sequência, buffers locais).
4. Teste em x86 (com o fallback da K1) contra o V0: acumuladores, int8 de cada camada e saída.
5. Na placa: V5 e ciclos por camada e da rede, no mesmo posicionamento do CK.

**Pronto quando:** Q0 bit-exato com o CK e linha Q0 no V6.

### K6 — Q1, Q2 e Q2-SR

**Objetivo:** a escada completa de otimizações, cada degrau medido.

**Passos:**
1. **Q1:** entrada expandida uma vez por camada (4 ou 16 palavras), bias com zero-point, 4 linhas
   por iteração. Conferir no assembly que não sobrou `SXTAB16` no laço interno e que não há
   spill de registradores.
2. **Q2:** pesos int16 do K4, laço só com `LDR` + `SMLAD`. Conferir que o compilador não gerou
   `LDRD`/`LDM` (single-issue no M7) no laço interno; se gerar, forçar `LDR` simples.
3. **Q2-SR:** single rounding, testado contra o V0 próprio, com V3/V4 refeitos (pode mudar ±1 LSB).
4. Cada variante: teste em x86 contra o V0, V5 na placa, ciclos por camada e da rede, quente e frio,
   nos posicionamentos da K2.
5. Guardar o assembly do laço interno de cada variante (o [§6](KERNEL-PROPRIO.md#6-contagem-no-gcc-143-protótipo)
   tem a contagem do protótipo como referência).

**Pronto quando:** Q1 e Q2 bit-exatos com o CK, Q2-SR dentro do critério do V4, e as três linhas no V6.

**Armadilhas:** desenrolar tudo pode estourar a I-cache na medição fria; com 4 linhas, a camada
32 → 1 tem uma linha só e precisa de um caminho próprio (é o mesmo do epílogo float).

### K7 — Integração no RLtools

**Objetivo:** a variante escolhida dentro da biblioteca, no padrão dos outros devices.

**Passos:**
1. Device tag `devices::arm::Q8` derivado de `OPT` em `devices/arm.h:66-73` (molde
   `devices/esp32.h` + `nn/layers/dense/operations_esp32/`).
2. `nn/layers/dense/operations_arm/q8.h`: overload de `evaluate` para `arm::Q8` + layer W8A8, com
   as intrínsecas da K1 (fallback em x86).
3. Decidir se a rede fundida fica no `policy.cpp` ou vira especialização do `evaluate` do
   `nn_models::sequential`; documentar a decisão.
4. GTest no padrão de `rl-tools/tests/src/nn/arm.cpp`, rodando o fallback em x86 contra o V0.
5. `app/src/policy.cpp` com `DEVICE = arm::Q8<…>`; `host-selftest` atualizado.

**Pronto quando:** V1 (x86) e V5 (placa) passam com o kernel dentro do RLtools, com os mesmos
ciclos da K6 (±2 %).

### K8 — Resultado final

**Objetivo:** a tabela que vai para a dissertação.

**Passos:**
1. Linhas: float atual, float justo (K3), W8A32 (A5), CK, Q0, Q1, Q2, Q2-SR.
2. Colunas: ciclos por camada e da rede (mediana, P99, frio e quente), µs a 480 MHz, fração do
   período de 5 ms, Flash e RAM (`rom_report`/`ram_report`), tamanho do blob de pesos, Δsucesso e
   Δretorno no V4.
3. Decompor o ganho por técnica (Q0 → Q1 → Q2) e por posicionamento (K2).
4. Escrever as conclusões em `RESULTADOS.md`, separando o que foi medido do que foi estimado no
   [KERNEL-PROPRIO §7](KERNEL-PROPRIO.md#7-estimativas-para-a-rede-inteira-a-480-mhz-e).

**Pronto quando:** tabela completa e conclusões revisadas com o orientador.

---

## Fora desta fase

Kernel em assembly escrito à mão (só se a K6 mostrar que o compilador é o limite), integração do
blob quantizado com a troca A/B, W8A8 em outras arquiteturas de rede.
