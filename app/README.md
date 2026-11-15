# Self-test da política RLtools na MiniSTM32H743

Aplicação Zephyr mínima que prova que a política treinada no host (x86-64) e exportada
como `checkpoint.h` reproduz **numericamente** a mesma saída rodando no Cortex-M7.

Nenhum interpretador, nenhum blob: os pesos são arrays `constexpr` compilados dentro do
firmware, em `.rodata` (Flash).

## O que ele faz

1. Avalia `rl_tools::checkpoint::actor::module` sobre o par de referência
   `checkpoint::example::input` gravado durante o treino.
2. Compara com `checkpoint::example::output` e calcula o erro absoluto médio.
3. Imprime o nome do checkpoint, o commit do RLtools, as dimensões da política, o
   `abs_diff` e `PASS`/`FAIL`.

Limiar de aceite: `abs_diff < 1e-5` — o mesmo critério de
`rl-tools/src/rl/zoo/load_checkpoint_code.cpp`. Para este mesmo checkpoint:
**3,794065e-07 no host** (`-O3`) e **3,496042e-07 no alvo** — 1,06 e 0,97 ULP de float32.
A leitura completa está na [doc 08](../docs/08-validacao-no-alvo.md).

## Estrutura

| Arquivo | Papel |
|---|---|
| `src/checkpoint.h` | Política exportada pelo treino (gerada por `example/`, ver `docs/05`) |
| `src/policy.cpp` | Única unidade que inclui o RLtools; expõe uma ABI C |
| `src/policy.h` | A ABI C — nenhum tipo C++ atravessa |
| `src/main.c` | C puro; espera a enumeração USB e imprime o relatório |
| `../rltools-module/` | Módulo Zephyr que só acrescenta `rl-tools/include` ao include path |

## Build

```bash
cd <topdir do west>                 # diretório que contém embedded-rl-quantized/ e zephyr/
source .venv/bin/activate
export ZEPHYR_SDK_INSTALL_DIR=~/zephyr-sdk-1.0.1

west build -b mini_stm32h743 embedded-rl-quantized/app -d build/stm32 --pristine
west build -d build/stm32 -t rom_report
west build -d build/stm32 -t ram_report

# native_sim (toolchain do host): roda o self-test sem placa
west build -b native_sim embedded-rl-quantized/app -d build/native_sim --pristine
build/native_sim/zephyr/zephyr.exe --stop_at=4
```

`CONFIG_FPU` e `CONFIG_PICOLIBC` ficam em `boards/mini_stm32h743.conf`, aplicado só
nesse board; no `native_sim` valem a libc e a libstdc++ do host.

```
```

O módulo do RLtools é registrado pelo próprio `CMakeLists.txt` da app
(`list(APPEND ZEPHYR_EXTRA_MODULES ...)` antes do `find_package(Zephyr)`), então não é
preciso passar `-DZEPHYR_EXTRA_MODULES` nem editar o `west.yml`.

### Footprint medido (Zephyr 4.4.99, SDK 1.0.1 / gcc 14.3.0)

```
FLASH:  71040 B / 2 MB    (3,39%)
RAM:    27556 B / 512 KB  (5,26%)
```

Do total, `policy.cpp` responde por **1904 B de Flash** (código) e **3704 B de RAM**
(buffers de ativação estáticos). Os pesos ocupam ~4,7 KB de `.rodata`, confirmados em
endereços `0x0800…` (Flash) via `arm-zephyr-eabi-nm`.

## Gravar e ler o resultado

```bash
west flash --runner openocd   # ST-Link no header SWD  <-- caminho padrão aqui
west flash --runner jlink     # J-Link (--device=STM32H743VI vem do board.cmake)
west flash --runner dfu-util  # USB DFU: segurar BOOT0, pulsar RESET, soltar
```

O runner `openocd` **não** vem do Zephyr: o `board.cmake` upstream da placa só registra
`dfu-util` e `jlink`. Ele é acrescentado por
[`../boards/weact/mini_stm32h743/`](../boards/weact/mini_stm32h743/) — uma *board
extension* (`board.yml` com `extend: mini_stm32h743`), cujo board root é registrado pelo
`list(APPEND BOARD_ROOT ...)` deste `CMakeLists.txt`. Nada na árvore do Zephyr é editado,
então um `west update` não desfaz isso. Conferir com:

```bash
sed -n '/^runners:/,/^$/p' build/zephyr/runners.yaml   # deve listar openocd
```

> O `.cfg` é passado por `--cmd-pre-init=source <path>`, e **não** por `--config`:
> `runners/openocd.py:95` chama `path.samefile(dirname(cfg), <board_dir>/support)` sem
> checar antes se esse diretório existe — e a placa upstream não tem `support/`, então o
> runner morre com `FileNotFoundError` antes de chamar o openocd. Para o openocd,
> `source <path absoluto>` e `-f <path>` são equivalentes, e os comandos de
> `--cmd-pre-init` também saem antes do `init`.

Com ST-Link o passe de BOOT0/RESET deixa de ser necessário e `west debug --runner
openocd` passa a funcionar (o `doc/index.rst` upstream diz que a porta não suporta
debug — isso vale para o caminho DFU). Se preferir não depender do build system:

```bash
openocd -f interface/stlink.cfg -f target/stm32h7x.cfg \
        -c "program build/zephyr/zephyr.hex verify reset exit"

st-flash --reset write build/zephyr/zephyr.bin 0x08000000
```

Console: **USB CDC ACM** — pela porta USB da placa, não pelo ST-Link (o probe não
fornece VCP aqui). O `mini_stm32h743.dts` já inclui
`boards/common/usb/cdc_acm_serial.dtsi` e o `Kconfig.defconfig` do board liga
`USB_DEVICE_STACK_NEXT` + `CDC_ACM_SERIAL_INITIALIZE_AT_BOOT`. Não há código de USB na
aplicação.

```bash
picocom -b 115200 /dev/ttyACM0     # ou screen/minicom
```

A enumeração leva ~2 s. O `main.c` dorme 3 s antes de imprimir e repete o relatório 3
vezes, então basta abrir o terminal logo depois de gravar.

### Alternativa: console por RTT (J-Link)

Evita a corrida de enumeração do USB por completo. O módulo `segger` já está no
workspace:

```bash
west build -b mini_stm32h743 app -S rtt-console --pristine
west flash --runner jlink
JLinkRTTLogger -Device STM32H743VI -If SWD -Speed 4000 -RTTChannel 0 /dev/stdout
```

Custo: +760 B de Flash, +1280 B de RAM.

## Saída esperada

Capturado na placa em 2026-09-05 (gravado por ST-Link/openocd):

```
=== RLtools policy self-test =========================
board          : mini_stm32h743/stm32h743xx
checkpoint     : experiments/2026-09-05_20-53-51/b32d998_example_default/default/0000/steps/000000000000970
rl_tools commit: b32d9985c65a5e098a6bbf190fd994962d288b99
policy         : 3 -> 1
reference pair : 13 values
abs_diff       : 3.496042e-07  (limiar 1.000000e-05)
result         : PASS
======================================================
```

O `abs_diff` do alvo (**3,496042e-07**) não bate com o do host (**3,794065e-07**), e não
deveria bater: `policy.cpp` é compilado com `-O3 -ffast-math` sobre `arm::OPT`, então a
ordem das somas na camada densa muda e o M7 contrai multiplicação+soma em FMA. Medindo as
duas pontas com o mesmo `checkpoint.h`, tudo cai numa faixa de **0,62 a 1,06 ULP** de
float32 — e o alvo (0,97) fica mais perto da referência de treino que o host baseline
(1,06). O verificador de host é
[`../host-selftest/main.cpp`](../host-selftest/main.cpp); a decomposição das quatro
variantes e o que ela prova estão na
[doc 08](../docs/08-validacao-no-alvo.md).

Latência de inferência: **não medida** — os 20–30 µs citados na doc 06 são estimativa a
partir do paper.

## Trocar a política

1. Treinar em `example/` (o step de checkpoint já está ligado).
2. Escolher o passo com melhor retorno em `experiments/.../steps/<N>/`.
3. `cp .../checkpoint.h app/src/checkpoint.h`
4. `west build -b mini_stm32h743 app --pristine`

Se a nova política tiver camadas diferentes (GRU, `sample_and_squash` para SAC/TD3),
acrescentar o `operations_generic.h` correspondente no topo de `src/policy.cpp`.

## Detalhes que fazem o build funcionar

- `CONFIG_STD_CPP17=y` — o default do Zephyr é C++11.
- `CONFIG_REQUIRES_FULL_LIBCPP=y` + `CONFIG_PICOLIBC=y` — `math/operations_arm.h` inclui
  `<cmath>`, ausente do `MINIMAL_LIBCPP`. Picolibc vem do SDK, não do módulo do manifesto.
- `CONFIG_CBPRINTF_FP_SUPPORT=y` — sem isso o `%e` do `printk` imprime lixo.
- `nn/layers/dense/operations_arm/opt.h` — a implementação "optimized" do paper. O
  `evaluate` do `sequential` passa `Tensor`, e `dense/operations_generic.h:362` converte
  com `matrix_view()` e chama a sobrecarga de `Matrix`, que é a especializada em
  `devices::arm::OPT`. Sem CMSIS-DSP.
- `RL_TOOLS_DISABLE_DYNAMIC_MEMORY_ALLOCATIONS` — rede de segurança contra heap.

Contexto completo em [`../../docs/06-zephyr-integracao.md`](../docs/06-zephyr-integracao.md).
