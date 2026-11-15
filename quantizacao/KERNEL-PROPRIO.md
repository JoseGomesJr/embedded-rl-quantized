# Kernel W8A8 próprio para o Cortex-M7

Estudo do que é preciso para substituir o CMSIS-NN por um kernel int8 próprio, especializado em
tempo de compilação para a política do balancer. O CMSIS-NN continua no plano como **checkpoint
CK**: é menos trabalho, dá uma linha de base comparável ao TFLM e serve de referência bit-exata.
Depois dele, a fase K das [atividades da fase 2](ATIVIDADES-KERNEL-PROPRIO.md) constrói e mede o
kernel próprio.

Marcação: **[V]** verificado (código, compilação ou documento citado); **[C]** medição ou relato
de comunidade; **[E]** estimativa nossa, ainda não medida. Nenhum número de ciclos deste documento
foi medido na placa.

## 1. Onde o CMSIS-NN gasta tempo nesta rede

A rede tem três camadas pequenas: 8 → 32 (256 MAC), 32 → 32 (1024 MAC) e 32 → 1 (32 MAC). O
CMSIS-NN foi feito para camadas grandes e genéricas. Lendo o caminho DSP (sem MVE) da versão
v8.0.0 [V]:

| Etapa | O que o CMSIS-NN faz | Custo | Evitável? |
|---|---|---|---|
| Chamada | `arm_fully_connected_per_channel_s8` → `arm_nn_vec_mat_mult_t_per_ch_s8` com **15 argumentos** (11 na pilha), structs `cmsis_nn_*`, laço de batch | ~60–120 ciclos por camada [E]; dentro do TFLM, mais algumas centenas | sim: rede fundida numa função |
| Laço interno | 2 linhas × 4 colunas: 3 LDR + 6 extensões (`SXTAB16`/`SXTB16`) + 4 `SMLAD` ≈ 1,9 instr/MAC | ~1,3–1,5 ciclos/MAC [E] | parcialmente |
| Entrada | **reexpandida a cada par de linhas** (`SXTAB16` com o offset) | ~0,375 instr/MAC [E] | sim: expandir uma vez por camada |
| Zero-point da entrada | somado no `SXTAB16`; o `kernel_sum` pré-calculado só é usado no MVE | ~0 extra no DSP | vira grátis de outro jeito (§4.2) |
| Laços | `#pragma GCC optimize("unroll-loops")` com contagem em runtime ⇒ prólogo e laço de resto | relevante com 8 colunas [E] | sim: dimensões em template |
| Epílogo por saída | `arm_nn_requantize` genérico (double rounding, shift com sinal decidido em runtime), offset, clamp por ternários, `STRB` | **~20–28 ciclos por saída** [E] | sim: ~10–12 instr (§6) |
| tanh | **não existe tanh s8** no CMSIS-NN; só `arm_nn_activation_s16` (LUT + interpolação, ~12–20 ciclos/elem [E]). O TFLM int8 usa ponto fixo do gemmlowp, ~100–200 ciclos/elem [E], **não LUT** | — | sim: LUT de 256 bytes fundida |

Estimativa [E] para o CMSIS-NN puro (sem TFLM), por camada:

| Camada | MAC | Total | Ciclos/MAC | Fração útil |
|---|---|---|---|---|
| 8 → 32 | 256 | ~1300 | ~5 | ~27 % |
| 32 → 32 | 1024 | ~2350 | ~2,3 | ~60 % |
| 32 → 1 | 32 | ~180 | ~5,6 | ~30 % |

**Conclusão:** nesta rede, o que pesa são a requantização por saída, a chamada e os laços
genéricos, mais do que os MACs. É exatamente o que um kernel especializado elimina. A literatura vai
na mesma direção: o TinyEngine (MCUNet) atribui +22 % à geração de código e +22 % à especialização
de kernels sobre o CMSIS-NN, embora em CNNs. Números independentes da Plumerai mostram ganhos
menores. Não há estudo publicado para MLP pequeno no M7: essa lacuna é uma contribuição possível.

**Versão:** o `zephyr/west.yml` local fixa o `cmsis-nn` em `d20117c9`. A análise acima foi feita
sobre o main (`4b04e48`) e a v8.0.0. Confirmar na atividade CK que o caminho DSP é o mesmo.

## 2. O que o hardware oferece (e cobra)

### Esta placa [V]

| Item | Valor | Fonte |
|---|---|---|
| CPU | **480 MHz**. Atenção: o DTS de placa do Zephyr configura só 240 MHz (HSE 25 MHz, M=5, **N=96**, P=2), então a app precisa de um overlay de clock (atividade B3 da [fase 1](ATIVIDADES-CMSIS-NN.md)) | `zephyr/boards/weact/mini_stm32h743/mini_stm32h743.dts:123-137` |
| AXI/HCLK | 240 MHz a 480 MHz de CPU (`hpre = 2`); APB a 120 MHz (`d*ppre = 2`); flash com 4 wait states em VOS0 (configurados pelo driver de clock a partir do HCLK) | molde: `zephyr/boards/st/nucleo_h743zi/nucleo_h743zi.dts:106-115` |
| Caches | I e D ligadas no boot (`soc_m7.c`) | `soc/st/stm32/stm32h7x` |
| TCM | DTCM 128 KB em 0x20000000, ITCM 64 KB em 0x0; **não habilitadas**: o `chosen` do DTS só tem `zephyr,sram` e `zephyr,flash` | `mini_stm32h743.dts:17-21` |
| Toolchain | Zephyr SDK 1.0.1, GCC 14.3; `-mcpu=cortex-m7 -mfpu=fpv5-d16 -mfloat-abi=hard` define `__ARM_FEATURE_DSP`, `__ARM_FEATURE_SIMD32`, `__ARM_FEATURE_SAT` | compilado |

Para usar as TCM: overlay com `chosen { zephyr,dtcm = &dtcm; zephyr,itcm = &itcm; }` (como o
`nucleo_h743zi.dts`), depois `__dtcm_data_section` / `__itcm_section`
(`zephyr/include/zephyr/linker/section_tags.h:34-37`) ou `zephyr_code_relocate(... ITCM_TEXT)`.

### O núcleo Cortex-M7

A ARM **não publica** tabela de ciclos por instrução do M7 [C]. O que se sabe:

| Recurso | Fato | Fonte |
|---|---|---|
| Emissão | dual-issue, em ordem, pipeline de 6 estágios | datasheet ARM [V]; LLVM `ARMScheduleM7.td` [V] |
| MAC | **uma** pipe MAC, `SMLAD` com latência 2 e 1 por ciclo ⇒ teto de **2 MAC int8/ciclo** | datasheet [V], LLVM [V] |
| SIMD | só **uma** das duas ALUs faz SIMD ⇒ dois `SXTB16` não pareiam | datasheet [V] |
| Loads | dois canais de 32 bits; `LDR` + MAC pareiam; **`LDRD`/`LDM` são single-issue** | LLVM [V], fórum ARM [C] |
| Float | `VFMA.F32` 1/ciclo se independentes, latência 5; **não pareia com `VLDR`** (~2 ciclos/MAC); acumulador único ⇒ ~3 ciclos por FMA | fórum ARM [C] |
| Memória | DTCM sem espera e não cacheável; AXI e flash dependem da D-cache. Medições da comunidade variam (cache quente pode empatar com DTCM) | AN4839, fóruns ST [C] |

**Consequência para o desenho [E]:** o recurso escasso é o par "ALU SIMD + pipe MAC". Cada
`SXTB16` que sai do laço interno vale mais que qualquer outra otimização. Por isso a estratégia é
expandir uma vez e reaproveitar muito (entrada), ou expandir offline (pesos em int16).

### Intrínsecas disponíveis [V]

- CMSIS 6 (`modules/hal/cmsis_6/CMSIS/Core/Include/cmsis_gcc.h`): inclui `<arm_acle.h>` (`:30`);
  `__SXTB16`, `__SXTAB16`, `__SMUAD`, `__SMLAD`, `__SMLALD` são aliases dos builtins ACLE
  (`:938-944`); `__SXTB16_RORn` (`:975`) é asm. Não existe `__SMMUL`.
- ACLE do GCC 14.3 (`arm_acle.h` do SDK): `__sxtb16`, `__sxtab16`, `__smlad`, `__smuad`, `__ssat`.
- **O GCC 14 não funde `__ror(x, 8)` com `__sxtb16`** e gera duas instruções [V, compilado]. Para
  ter `sxtb16 r, r, ror #8` numa instrução, usar `__SXTB16_RORn` ou asm próprio.
- O CMSIS-NN usa **`asm volatile`** no GCC (`arm_nn_compiler.h`), porque o comentário diz que os
  builtins causaram queda de desempenho no GCC 11/12. Só que `volatile` impede o escalonador de
  reordenar. Comparar builtins contra asm sem `volatile`, olhando o disassembly.

## 3. Princípios do kernel próprio

1. **Tudo em tempo de compilação.** Dimensões, escalas, multiplicadores e shifts são parâmetros
   de template ou `constexpr` gerados pelo conversor. Sem laço de resto, sem contagem em runtime.
2. **A rede inteira numa função.** As três camadas em sequência, ativações intermediárias em
   arrays locais (≤ 64 bytes). Sem structs de contexto e sem chamadas por camada.
3. **Trabalho offline é de graça.** Tudo que depende só dos pesos vai para o conversor (§4).
4. **Mínimo de `SXTB16` no laço interno** (§2).
5. **Epílogo especializado e fundido:** requantização com shift constante, saturação com `SSAT`
   e tanh por LUT, no mesmo laço do acumulador.
6. **Bit-exato e portátil:** fallback em C das intrínsecas, para que os mesmos testes rodem em
   x86 (V1) e na placa (V5), contra os vetores do V0.

## 4. O que o conversor passa a fazer (offline)

### 4.1 Pesos reempacotados

| Formato | Laço interno (por 4 MAC de uma linha) | Memória dos pesos |
|---|---|---|
| int8, ordem natural | `LDR` + `SXTB16` + `SXTB16 ROR8` + 2 `SMLAD` | 1312 B |
| **int16 pré-expandido** | `LDR` + `SMLAD` (+ `LDR` + `SMLAD`) | 2624 B |

Com os pesos em int8, a entrada precisa estar na mesma permutação que o par `SXTB16` /
`SXTB16 ROR8` produz (pares dos bytes 0,2 e 1,3): é a ordem "unordered" que o CMSIS-NN já usa em
`arm_s8_to_s16_unordered_with_offset`. Como o produto escalar é comutativo, basta aplicar a mesma
permutação nos dois lados. Nenhuma reordenação de pesos é necessária.

Com os pesos em int16, o conversor grava cada par já como `int16x2` na mesma ordem da entrada
expandida. O laço interno não tem nenhuma extensão: só load e MAC, que pareiam.

### 4.2 Zero-point da entrada dobrado no bias

$$
\sum_c (q_{x,c} - Z_x)\,q_{w,rc} + b_r = \sum_c q_{x,c}\,q_{w,rc} + \underbrace{\big(b_r - Z_x \textstyle\sum_c q_{w,rc}\big)}_{b'_r\ (\text{int32, offline})}
$$

Exato em int32. A entrada passa a ser expandida sem offset. No caminho DSP isso não economiza
instrução sozinho (o `SXTAB16` já soma o offset de graça), mas é o que permite expandir a entrada
uma única vez e reaproveitá-la (§5) e é obrigatório no formato int16.

### 4.3 Requantização como constantes

Por canal: $M_r = S_x S_{w,r} / S_y = M_{0,r} \cdot 2^{-n_r}$. O conversor emite $M_{0,r}$ (Q31) e
$n_r$. Como todos os $n_r$ desta rede devem ser positivos (escalas pequenas), o ramo de shift à
esquerda some.

Dois modos de arredondamento:
- **double rounding** (padrão do CMSIS-NN e do TFLite): bit-exato com o CK; ~8–10 instruções com
  expoente constante [E];
- **single rounding** (`CMSIS_NN_USE_SINGLE_ROUNDING`): `SMLAL` com a constante de arredondamento +
  shift, ~3–4 instruções [E]. Muda os resultados em ±1 LSB em alguns casos: tem V0 próprio.

### 4.4 tanh por LUT encadeada

A saída da camada $\ell$ depois da requantização é um int8 $q$ com 256 valores possíveis. A LUT da
camada $\ell$ leva $q$ direto ao int8 **na escala de entrada da camada $\ell+1$**:

$$
\mathrm{LUT}_\ell[q] = \mathrm{sat}_8\Big(\mathrm{round}\big(\tanh(S_y(q - Z_y)) / S_{x,\ell+1}\big) + Z_{x,\ell+1}\Big)
$$

Com isso a requantização da saída do tanh desaparece. Se $S_{x,\ell+1} = 1/128$ e
$Z_{x,\ell+1} = 0$ (a escala natural da spec), a LUT reproduz o tanh da spec. Na camada oculta, o
FAST_TANH do float vira esta mesma LUT; a diferença entra no V3/V4. A última camada (32 → 1) pode
devolver float direto: $y = S_x S_w \cdot \mathrm{acc} + b$, seguido do `tanh` float e do `clamp`
da `td3_sampling`. É um único neurônio.

## 5. Desenho do laço

### 5.1 Expansão da entrada uma vez por camada

Antes de cada camada, a entrada int8 (8 ou 32 valores) é expandida para int16 na ordem "unordered":
2 `SXTB16` a cada 4 valores, ou seja, 4 ou 16 palavras. A entrada da 1ª camada (8 valores) cabe
em 4 registradores; a da 2ª (32 valores) em 16 palavras na pilha (DTCM).

### 5.2 Quatro linhas por iteração

Cada palavra de entrada carregada é usada por 4 linhas. Orçamento de registradores [E]: 4
acumuladores + 2 palavras de entrada + 1–2 de peso + ponteiro ≈ 9 dos ~13 disponíveis. O CMSIS-NN
usa 2 linhas.

### 5.3 Escada de variantes (ablação)

Cada degrau isola uma técnica, para a tese poder dizer de onde vem cada ganho:

| Variante | O que muda | Bit-exata com |
|---|---|---|
| **Q0** | Laço do CMSIS-NN (2 linhas, `SXTAB16` com offset) portado e especializado em template: só remove chamada, structs, laço de resto e epílogo genérico | CK |
| **Q1** | Q0 + zero-point no bias + entrada expandida uma vez + 4 linhas por iteração | CK |
| **Q2** | Q1 com pesos em int16 pré-expandidos (laço só com `LDR` + `SMLAD`) | CK |
| **Q2-SR** | Q2 com single rounding | V0 próprio |

Em todas: epílogo especializado + LUT, rede fundida numa função.

## 6. Contagem no GCC 14.3 (protótipo)

[`estudo/k_proto.c`](estudo/k_proto.c) tem os laços de uma camada 32 → 32 com 4 linhas por
iteração e o epílogo, compilados com as flags do Zephyr (`-O3`). Contagem estática do assembly
[V, compilado]:

| Trecho | Instruções | `SMLAD` | `SXTB16` | Loads | Por 128 MAC |
|---|---|---|---|---|---|
| Q1 (pesos int8, entrada expandida, corpo de 4 linhas) | 196 | 64 | 64 | 52 | ≈ 1,5 instr/MAC |
| Q2 (pesos int16, corpo de 4 linhas) | 159 | 64 | 0 | 83 | ≈ 1,2 instr/MAC |
| Epílogo por saída (requant single rounding + `SSAT` + LUT + store) | ≈ 12 no laço | — | — | 3 | — |

O compilador fundiu o shift na saturação (`ssat r0, #8, r0, asr #5`) e usou `smlal` para a
requantização. Contra os ~20–28 ciclos do epílogo genérico do CMSIS-NN, este é o maior ganho
isolado nestas camadas.

**Limites teóricos [E]:** a pipe MAC dá no máximo 2 MAC int8/ciclo (um `SMLAD`/ciclo). O Q2 tem 64
`SMLAD` e 83 loads por 128 MAC; se loads e MACs pareiam, fica perto de ~0,6–0,8 ciclo/MAC. O Q1
divide a ALU SIMD entre 64 `SXTB16`, ~1–1,2 ciclo/MAC. Só os microbenchmarks da atividade K1 confirmam.

## 7. Estimativas para a rede inteira a 480 MHz [E]

Nenhum destes números foi medido. Eles servem para dimensionar a expectativa e dizer o que medir.
Os ciclos não dependem do clock da CPU; o tempo, sim. A 480 MHz, os acessos à flash e à AXI
custam mais ciclos de CPU que a 240 MHz, o que favorece ainda mais pesos em DTCM (K2).

| Variante | GEMV (1312 MAC) | Epílogos (65 saídas) | Fixo | Total | Tempo |
|---|---|---|---|---|---|
| Float `opt.h` (1 acumulador) | ~3–4 k | 64 FAST_TANH com divisão + 1 `tanh` | ~100 | ~4–6 k | ~8–13 µs |
| CK (CMSIS-NN puro) | ~2,3 k | ~1,5 k + tanh | ~300 | ~3,8 k + tanh | ~8 µs + tanh |
| Q0 | ~2 k | ~0,7 k | ~50 | ~2,8 k | ~6 µs |
| Q1 | ~1,4 k | ~0,7 k | ~50 | ~2,1 k | ~4,4 µs |
| Q2 | ~0,9 k | ~0,7 k | ~50 | ~1,6 k | ~3,3 µs |

Duas leituras honestas:
- Em microssegundos absolutos o ganho é pequeno: a malha roda a 200 Hz (5 ms por período). O
  resultado vale como **fração do período**, como **energia** e como método (especialização de
  kernel para políticas pequenas), mais do que como necessidade da malha atual.
- A ativação float pode dominar a linha de base. É obrigatório medir GEMV e ativação separados, e
  comparar também com um **float justo** (2–4 acumuladores, tanh sem divisão), senão o ganho do
  int8 fica superestimado.

## 8. Integração no RLtools

| Peça | Onde | Observação |
|---|---|---|
| Device tag | `devices/arm.h:66-73`: `template<typename T_SPEC> struct Q8: OPT<T_SPEC>{};` | Derivar de `OPT` mantém o caminho float para o que não for quantizado. Molde: `devices/esp32.h` + `nn/layers/dense/operations_esp32/` |
| Kernel | `nn/layers/dense/operations_arm/q8.h` (novo) | Overload de `evaluate` para `arm::Q8` + layer quantizado W8A8 (o tipo do B4) |
| Rede fundida | especialização de `evaluate` do `nn_models::sequential` para o ator quantizado, ou função no `policy.cpp` | Começar no `policy.cpp` (menos templates); subir para o RLtools quando estiver medido |
| Intrínsecas | `#if defined(__ARM_FEATURE_DSP)` → ACLE/asm; `#else` → C puro com a mesma semântica | O fallback é validado contra os testes do CMSIS 6 (`CMSIS/Core/Test/src/simd.c:322-366`) |
| Medição | `zephyr/timing/timing.h` com `CONFIG_TIMING_FUNCTIONS` (DWT `CYCCNT`) | O `k_cycle_get_32` vem do SysTick, mais caro de ler |

Hoje o RLtools não usa nenhuma intrínseca SIMD (grep sem resultados): este seria o primeiro kernel
int8 com SIMD da biblioteca.

## 9. Protocolo de medição

1. `CONFIG_TIMING_FUNCTIONS=y`; `timing_init()`/`timing_start()`; `timing_counter_get()` em volta
   do trecho; descontar o custo de duas leituras seguidas.
2. IRQs desligadas na janela; `__DSB(); __ISB();` antes da primeira leitura;
   `__asm volatile("" ::: "memory")` para o compilador não mover código para fora da janela.
3. **Quente:** descartar as primeiras execuções, N ≥ 1000, reportar mediana, mínimo, máximo e P99.
4. **Frio:** `SCB_CleanInvalidateDCache()` + `SCB_InvalidateICache()` antes de cada amostra.
5. Medir separado: GEMV de cada camada, epílogo/ativação, rede inteira.
6. Variar posicionamento: pesos em flash × DTCM; código em flash × ITCM.
7. Guardar o disassembly da janela medida (`arm-zephyr-eabi-objdump -d`) junto do número.
8. Registrar clock (480 MHz, conferido em runtime com `sys_clock_hw_cycles_per_sec()`), versão do GCC, flags e revisão do silício (a rev Y é limitada a 400 MHz).

**Microbenchmarks** (atividade K1), cada um em laço desenrolado com dados em DTCM: `LDR+SXTB16+SMLAD`,
`LDR+SMLAD`, `VLDR+VFMA` com 1 e 4 acumuladores, `fast_tanh` float, LUT int8, requant double ×
single rounding. Eles substituem a tabela de ciclos que a ARM não publica.

## 10. Riscos

| Risco | Mitigação |
|---|---|
| Ganho absoluto pequeno (µs) | apresentar como fração do período, energia e ablação; não prometer necessidade |
| `asm volatile` ou builtins mal escalonados | comparar as duas formas no disassembly; microbenchmark |
| Unroll total estourar a I-cache (16 KB) | o código da rede inteira fica na casa de 2–4 KB [E]; medir frio; ITCM se preciso |
| TCM desabilitada / overlay quebrar o boot | começar por flash + cache; TCM como variação medida |
| Perder bit-exatidão ao otimizar | todo degrau Q0–Q2 é testado contra o CK/V0 no host e na placa |
| Versão do CMSIS-NN local diferente da analisada | conferir o caminho DSP de `d20117c9` no CK |

## 11. Referências

- CMSIS-NN, código-fonte: `Source/FullyConnectedFunctions/arm_fully_connected_per_channel_s8.c`,
  `Source/NNSupportFunctions/arm_nn_vec_mat_mult_t_per_ch_s8.c`, `Include/arm_nnsupportfunctions.h`,
  `Include/Internal/arm_nn_compiler.h` — <https://github.com/ARM-software/CMSIS-NN>
- ACLE (Arm C Language Extensions), intrínsecas SIMD32 — `arm_acle.h` do GCC
- Modelo de escalonamento do M7 no LLVM, `ARMScheduleM7.td` —
  <https://llvm.googlesource.com/llvm-project/+/cd9864892553166300a6ac8fec6d2445d30fa513/llvm/lib/Target/ARM/ARMScheduleM7.td>
- Datasheet do Cortex-M7 (ARM) —
  <https://www.arm.com/-/media/Arm%20Developer%20Community/PDF/Processor%20Datasheets/Arm-Cortex-M7-Processor-Datasheet.pdf>
- ST AN4891 (arquitetura e desempenho do H74x/75x) e AN4839 (cache L1 do F7/H7)
- Fóruns: VFMA no M7 <https://community.arm.com/support-forums/f/architectures-and-processors-forum/9930/cortex-m7-vfma-usage>;
  pareamento LDR/MAC <https://community.arm.com/support-forums/f/architectures-and-processors-forum/6081/cortex-m7-load-instruction-latency-and-pairing>;
  DTCM × AXI × flash <https://community.st.com/stm32-mcus-products-25/big-difference-in-execution-time-with-data-in-dtcm-axi-flash-71830>
- Lin et al., *MCUNet* (TinyEngine) — <https://arxiv.org/abs/2007.10319>
- Plumerai, comparação de engines no Cortex-M — <https://blog.plumerai.com/2021/10/cortex-m-inference-software/>
- microTVM no STM32F746 — <https://tvm.apache.org/2020/06/04/tinyml-how-tvm-is-taming-tiny>
- TFLite, `kernels/activations.cc` (LUT de 8 bits) e TFLM, `micro/kernels/tanh.cc` (ponto fixo)
- Zephyr: timing functions — <https://docs.zephyrproject.org/latest/kernel/timing_functions/index.html>
