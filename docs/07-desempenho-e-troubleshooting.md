# 7. Desempenho e troubleshooting

## 7.1 Números de referência

Do paper (JMLR 25 / arXiv:2306.03530), Tabela 1 — rede totalmente conectada **[64, 64]**,
uma inferência:

| Plataforma | MCU | Clock | Genérico | `arm::OPT` / otimizado | Ganho |
|---|---|---|---|---|---|
| Crazyflie | STM32F405 (Cortex-M4) | 168 MHz | 743 µs (1,3 kHz) | **293 µs (3,4 kHz)** | 2,5× |
| Pixhawk 6C | STM32H743 (Cortex-M7) | 460 MHz | 133 µs (7,5 kHz) | **53 µs (18,8 kHz)** | 2,5× |
| Teensy 4.1 | i.MX RT1060 (Cortex-M7) | 600 MHz | 64 µs (15,5 kHz) | **41 µs (24,3 kHz)** | 1,6× |
| ESP32 | Xtensa LX7 | — | 4282 µs (234 Hz) | 333 µs (3 kHz) | 12,9× |
| ESP32-C3 | RISC-V | — | 8716 µs (115 Hz) | 6645 µs (150 Hz) | 1,3× |

Leitura prática para os alvos STM32:

- **H743 @ 460 MHz, [64,64]: 53 µs.** Uma malha a 1 kHz tem 1000 µs de orçamento — a
  política consome ~5%. Confortável.
- **F405 @ 168 MHz, [64,64]: 293 µs.** A 1 kHz consome ~30% do orçamento; a 500 Hz, ~15%.
  Viável, mas já pede atenção ao resto da malha.
- O `example/` usa `ACTOR_HIDDEN_DIM = 32`, ou seja **[32, 32]** — cerca de 4× menos
  MACs que [64,64]. Trate os números acima como teto.

Estes números pressupõem FPU de hardware ativa e `-O3`. Sem `CONFIG_FPU=y` o ponto
flutuante é emulado em software e o custo sobe uma ordem de grandeza.

## 7.2 Footprint

Não há número universal — depende da topologia. Estime assim:

- **Flash (`.rodata`)**: `n_parâmetros × sizeof(T)`. Medido no `checkpoint.h` gerado
  pelo `example/` deste workspace (standardize + MLP [3→32→32→1], `ACTOR_HIDDEN_DIM=32`):
  **1224 parâmetros = 4896 bytes**. Os pesos são `constexpr` e ficam em Flash, não em RAM.
  O `checkpoint.h` em si tem 44 KB de texto, mas isso é código-fonte — o que conta é o
  binário.
- **RAM (`.bss`)**: buffers de ativação (`POLICY::Buffer<false>`) + estado recorrente
  (`POLICY::State<false>`, zero se não houver GRU) + os tensores de observação/ação
  + o `Executor` (que carrega `TIMESTAMP control_dt[100]` e `control_original_dt[100]`,
  ou seja 2 × 100 × 8 = **1,6 KB só de estatísticas de temporização**).

Meça de verdade:

```bash
west build -t rom_report
west build -t ram_report
~/zephyr-sdk-1.0.1/gnu/arm-zephyr-eabi/bin/arm-zephyr-eabi-nm \
    --print-size --size-sort -r build/zephyr/zephyr.elf | head -30
```

### Medido em `app/` (mini_stm32h743, Zephyr 4.4.99, SDK 1.0.1 / gcc 14.3.0)

Aplicação de self-test com o ator `standardize → mlp_unconditional_stddev [3→32→32→1]`:

```
FLASH:  71040 B / 2 MB    (3,39%)
RAM:    27556 B / 512 KB  (5,26%)
```

Atribuição por arquivo (`rom_report`/`ram_report`):

| Item | Flash | RAM |
|---|---|---|
| `policy.cpp` (código de inferência) | 1904 B | 3704 B |
| `main.c` | 280 B | — |
| Pesos do checkpoint em `.rodata` | ~4,7 KB | 0 |
| `meta::name` + `meta::commit_hash` | — | 132 B |
| Resto (kernel, USB CDC ACM, picolibc, libstdc++) | ~64 KB | ~23 KB |

Confirmação de que os pesos estão em Flash — endereços `0x0800…`, seção `r` (rodata):

```
0800f944 00001000 r ...checkpoint5actor7layer_114hidden_layer_07weights...   # 32×32×4
080109c4 00000180 r ...checkpoint5actor7layer_111input_layer7weights...      #  3×32×4
0800f8c4 00000080 r ...hidden_layer_06biases...                              #    32×4
08010944 00000080 r ...input_layer6biases...                                 #    32×4
```

Os arrays menores (output_layer, `log_std`, mean/precision do `standardize`) somem do
`nm`: sendo `constexpr` sob `-O3`, o compilador os propaga como constantes. Já
`meta::name` e `meta::commit_hash` são `char[]` (não `const char[]`) no código gerado e
por isso caem em `.data` na **RAM** — 132 B; se a RAM apertar, é um alvo fácil.

Overhead do console por RTT em vez de USB CDC ACM (`-S rtt-console`):
**+760 B de Flash, +1280 B de RAM**.

Para reduzir: baixe `ACTOR_HIDDEN_DIM`, use `float` (não `double`) via
`numeric_types::Policy<float>`, e reduza `TIMING_STATS_NUM_STEPS` se precisar dos
1,6 KB de volta (é `static constexpr TI TIMING_STATS_NUM_STEPS = 100` em
`inference/executor/executor.h` — exige editar/derivar o `Specification`).

## 7.3 Medindo no alvo

```c
#include <zephyr/timing/timing.h>

uint32_t t0 = k_cycle_get_32();
policy_control(t_ns, obs, act);
uint32_t dt_cycles = k_cycle_get_32() - t0;
printk("inferencia: %u ciclos = %llu ns\n",
       dt_cycles, k_cyc_to_ns_floor64(dt_cycles));
```

Meça o **pior caso**, não a média: o `Executor` só roda o forward pass nos passos de
controle; nos passos intermediários ele apenas acumula a observação, e o custo é
ordens de grandeza menor. Uma média sobre todos os passos esconde o pico.

Cuidado com a cache do H7: a primeira inferência depois de um reset paga o custo de
trazer os pesos da Flash para a I/D-cache. Descarte as primeiras iterações.

## 7.4 Erros comuns

### `fatal error: cmath: No such file or directory`
Falta `CONFIG_REQUIRES_FULL_LIBCPP=y` + `CONFIG_PICOLIBC=y` (ou `CONFIG_NEWLIB_LIBC=y`).
O default do Zephyr é `MINIMAL_LIBCPP`, que não tem STL.
`rl_tools/math/operations_arm.h` inclui `<cmath>`.

### `error: ... only available with -std=c++17`
Falta `CONFIG_STD_CPP17=y`. O default do Zephyr é `STD_CPP11`.

### `undefined reference to __cxa_throw` / `__cxa_pure_virtual`
Alguma unidade foi compilada com exceções mas o suporte não está ligado. Confirme
`CONFIG_CPP_EXCEPTIONS=n` e que você não está incluindo nenhum `operations_cpu.h`
do RLtools no firmware.

### `undefined reference to std::__throw_length_error` (ou símbolos de `std::string`)
Você incluiu um header de host. Os culpados típicos: `rl_tools/operations/cpu.h`,
qualquer `persist_code.h`, `rl/loop/steps/*/operations_cpu.h`, ou o `operations_cpu.h`
do seu ambiente. No firmware, inclua apenas `operations/arm.h`, os
`operations_generic.h` / `operations_arm/opt.h` das camadas, e
`inference/executor/operations_generic.h`.

### `static assertion failed` em `INPUT_SPEC::COL_PITCH == 1`
`arm::OPT` exige matrizes densas row-major. Ou o tensor foi criado com stride não
contíguo (uma `view`, por exemplo), ou você passou um sub-tensor. Passe o tensor
completo, ou troque para `arm::Generic`, que não tem essa restrição.

### `static assertion failed: The TIMESTAMP should be unsigned and at least 8 bytes`
O `Specification` do executor recebeu `uint32_t`. Use `uint64_t`.

### Stack overflow / `MPU FAULT` na thread de controle
Objetos do RLtools declarados como locais de função. Mova `Executor`, tensores e
buffers para `static` de escopo de arquivo. Se ainda faltar, aumente `CTRL_STACK`
e `CONFIG_MAIN_STACK_SIZE`.

### Ponto flutuante absurdamente lento
Falta `CONFIG_FPU=y`. E se mais de uma thread usa float, falta `CONFIG_FPU_SHARING=y`
— sem ele os registradores FP não são salvos na troca de contexto e você tem
corrupção silenciosa de valores, não só lentidão.

### `no matching function for call to 'save(...)'` ou `'save_code_split(...)'` no build de TREINO
Falta um header de serialização, ou a ordem dos includes está errada
(`mlp_unconditional_stddev` **antes** de `sequential`). Ver
[doc 04, seção 4.4](https://github.com/JoseGomesJr/embedded-rl/blob/main/docs/04-loop-interface-treinamento.md) — é o erro mais provável ao ligar
o step de checkpoint pela primeira vez.

### `no matching function for call to 'json(device, environment)'` no build de TREINO
Falta a sobrecarga `json(DEVICE&, const ENV&)` no `operations_cpu.h` do seu ambiente.
Ver [doc 03, seção 3.3](https://github.com/JoseGomesJr/embedded-rl/blob/main/docs/03-ambiente-customizado.md).

### `abs_diff` do selftest muito maior que `1e-5`
Nessa ordem de investigação:
1. Rode o mesmo teste **no host** (seção 5.5). Se falhar lá, o `checkpoint.h` está errado.
2. Endianness do host ≠ endianness do alvo. O `checkpoint.h` avisa disso no topo.
   x86-64 e Cortex-M little-endian coincidem.
3. `-ffast-math` reordena operações; a diferença costuma ficar bem abaixo de `1e-5`,
   mas se estiver na fronteira, teste sem. Ordem de grandeza saudável, medida neste
   projeto com a política [32,32] do `example/` e o mesmo `checkpoint.h` nas duas pontas:
   **3,794065e-07 no host x86-64** e **3,496042e-07 no Cortex-M7** — 1,06 e 0,97 ULP de
   float32, ~29× abaixo do limiar. A decomposição (device × flags) está na
   [doc 08](08-validacao-no-alvo.md). Divergência de **ordens de grandeza** é outro
   problema, não `-ffast-math`.
4. `CHANGE_BATCH_SIZE`/`CHANGE_SEQUENCE_LENGTH` aplicados de forma inconsistente entre
   o modelo usado no selftest e o usado no controle.
5. Política recorrente sem `reset()` antes do teste — o estado da GRU está sujo.

### `#error "Group 1 already imported"`
Dois `operations/<device>.h` na mesma unidade de tradução. No firmware só deve haver
`operations/arm.h`.

### A política se comporta bem no simulador e mal na placa
Quase sempre **não é** o RLtools. Verifique, nesta ordem:
1. A observação montada no firmware está na mesma ordem, unidade e escala do
   `observe()` do ambiente? (radianos vs. graus, m/s vs. mm/s, sinal invertido)
2. `CONTROL_INTERVAL_NATIVE_NS` bate com o `DT` do treino?
3. `status.timing_jitter.OK` / `timing_bias.OK` estão verdadeiros?
4. A ação está sendo desnormalizada de `[-1,1]` para a faixa do atuador com a mesma
   fórmula usada no `step()` do ambiente?
5. Se treinou com `NORMALIZE_OBSERVATIONS = true`, a camada `standardize` está
   incluída — mas confirme que você **não** normalizou de novo por fora.

## 7.5 Checklist antes de fechar a malha

- [ ] `west build -t rom_report` / `ram_report` dentro do orçamento da placa
- [ ] selftest do checkpoint passando **no alvo** com `abs_diff < 1e-5`
- [ ] `policy_checkpoint_name()` logado no boot (rastreabilidade da política gravada)
- [ ] tempo de pior caso da inferência medido com `k_cycle_get_32`
- [ ] `status.OK` verificado a **cada** iteração, com caminho de fallback seguro
- [ ] `timing_jitter` / `timing_bias` monitorados por algumas horas de operação
- [ ] `CONFIG_FPU=y` (+ `FPU_SHARING` se houver mais de uma thread com float)
- [ ] nenhum `operations_cpu.h` do RLtools no build do firmware
- [ ] `RL_TOOLS_DISABLE_DYNAMIC_MEMORY_ALLOCATIONS` definido e o build passando
- [ ] limites de atuador saturados em hardware/driver, não confiando só na política
