# Bancada de teste da política RLtools (ESP32-S3)

Aplicação Zephyr que roda um **artefato de política** (`quantizacao/artefatos/<id>/`) na placa e
mede três coisas:

1. **Self-test (#9):** compara as ações com o `reference.h` do artefato (média de \|Δ\| < 1e-5).
2. **Ciclos (#10):** `src/bench.c` mede N = 1024 inferências quentes, depois de 100 de aquecimento
   descartadas, com IRQs desligadas.
3. **Memória:** pelo `rom_report`/`ram_report` e pelo `zephyr.map`, lidos pelo
   `quantizacao/validacao/alvo.py`.

**Alvo:** ESP32-S3-DevKitC-1U (Xtensa LX7, 240 MHz, FPU de precisão simples), board target
`esp32s3_devkitc/esp32s3/procpu`.

Não há interpretador nem blob: os pesos são arrays `constexpr` compilados dentro do firmware, em
`.rodata`.

## Estrutura

| Arquivo | Papel |
|---|---|
| `src/policy.cpp` | única unidade que inclui o RLtools; expõe uma ABI C. Compila com `-O3 -ffast-math` |
| `src/policy.h` | a ABI C: nenhum tipo C++ atravessa |
| `src/bench.{c,h}` | medição de ciclos (`timing_counter_get`, CCOUNT na ESP32-S3) |
| `src/main.c` | C puro; roda o self-test e o benchmark, espera o console e imprime o relatório 3 vezes |
| `boards/esp32s3_devkitc_esp32s3_procpu.{conf,overlay}` | `CONFIG_FPU`, `CONFIG_TIMING_FUNCTIONS` e console no USB Serial/JTAG |
| `../rltools-module/` | módulo Zephyr que só acrescenta `rl-tools/include` ao include path |

O artefato entra pelo `POLICY_ARTIFACT` (contrato §7): o diretório vai para o include path, o
`policy.cpp` inclui o `checkpoint.h` e o `reference.h` dele, e o `define` do `artefato.json` (por
exemplo `POLICY_W8A32`) vira `-D`. Sem `POLICY_ARTIFACT`, usa `quantizacao/artefatos/float`.

## Build, gravação e medição (ESP32-S3)

```bash
cd <topdir do west>                 # diretório que contém embedded-rl-quantized/ e zephyr/
source .venv/bin/activate
export ZEPHYR_SDK_INSTALL_DIR=~/zephyr-sdk-1.0.1
west blobs fetch hal_espressif      # uma vez por workspace

ART=$PWD/embedded-rl-quantized/quantizacao/artefatos/w8a32_b8_row
west build -b esp32s3_devkitc/esp32s3/procpu embedded-rl-quantized/app -d build/esp32s3 --pristine \
    -- -DPOLICY_ARTIFACT=$ART
west build -d build/esp32s3 -t rom_report
west build -d build/esp32s3 -t ram_report
west flash -d build/esp32s3         # se não entrar no bootloader: segurar BOOT, apertar RST, soltar
```

**Console:** o overlay põe o console no `usb_serial` (o periférico USB Serial/JTAG), ou seja, na
porta USB nativa da DevKitC, que aparece como `/dev/ttyACM0`. O `main.c` espera 3 s e repete o
relatório 3 vezes, então dá tempo de abrir o terminal depois de gravar.

```bash
picocom -b 115200 /dev/ttyACM0 | tee /tmp/serial.log
python embedded-rl-quantized/quantizacao/validacao/alvo.py $ART --build build/esp32s3 --log /tmp/serial.log
```

O `alvo.py` confere o artefato e o `PASS` no log, soma as seções da política no `zephyr.map` (sem as
seções `*dummy` do ESP32, que reservam endereço mas não ocupam memória), grava
`quantizacao/resultados/<id>.z2.json` e regera o `quantizacao/RESULTADOS.md`.

### O relatório

```
=== RLtools policy self-test =========================
board          : esp32s3_devkitc/esp32s3/procpu
checkpoint     : <run de origem>
artifact       : <id do artefato>
exportado por  : rltools pip <versão>
policy         : 8 -> 1
reference      : 32 pares, 32 valores
abs_diff       : <média de |Δ|>  (limiar 1.000000e-05)
max |diff|     : <máximo de |Δ|>
result         : PASS
======================================================
=== Ciclos por inferência ============================
clock_hz       : 240000000
sys_clock      : <sys_clock_hw_cycles_per_sec()>
n / descartadas: 1024 / 100
mediana        : ...
min / max / p99 / desvio / jitter
======================================================
```

Os números medidos de cada artefato estão em [`../quantizacao/RESULTADOS.md`](../quantizacao/RESULTADOS.md).

### Particularidades da ESP32-S3

- **FPU só de precisão simples:** um `double` no caminho quente vira emulação em software. A
  política é toda em `float`.
- **Flash externa pelo cache:** `.text` e `.rodata` (os pesos) rodam da flash SPI através do cache.
  O benchmark mede com o cache quente; cache fria está fora do escopo.
- **Device `arm::OPT`:** apesar do nome, o `opt.h` e o `operations_w8a32.h` são laços C++ portáveis,
  sem intrínsecas ARM. Float e W8A32 usam o mesmo caminho (decisão 1 do `CLAUDE.md`). O `devices::esp32::*` do RLtools e o esp-dsp ficam fora.

## native_sim (sem placa)

```bash
west build -b native_sim/native/64 embedded-rl-quantized/app -d build/ns64 --pristine -- -DPOLICY_ARTIFACT=$ART
build/ns64/zephyr/zephyr.exe --stop_at=4
```

O `native_sim` de 32 bits falha nesta máquina (faltam os headers multilib do gcc). Tamanho de código
e latência só valem na placa: no x86-64 o gcc vetoriza a conversão int8 → float.

## Detalhes que fazem o build funcionar

- `CONFIG_STD_CPP17=y`: o default do Zephyr é C++11.
- `CONFIG_REQUIRES_FULL_LIBCPP=y`: `math/operations_arm.h` inclui `<cmath>`, ausente do `MINIMAL_LIBCPP`.
- `CONFIG_CBPRINTF_FP_SUPPORT=y`: sem isso, o `%e` do `printk` imprime lixo.
- `RL_TOOLS_DISABLE_DYNAMIC_MEMORY_ALLOCATIONS`: rede de segurança contra heap.
- O módulo do RLtools é registrado pelo próprio `CMakeLists.txt`
  (`list(APPEND ZEPHYR_EXTRA_MODULES ...)` antes do `find_package(Zephyr)`), sem editar o `west.yml`.
