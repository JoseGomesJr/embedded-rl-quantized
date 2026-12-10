# CLAUDE.md — embedded-rl-quantized

Contexto para quem (humano ou Claude) for trabalhar neste repo. Responder e documentar em
**português do Brasil**, com acentuação correta. Identificadores e termos técnicos ficam no original.

## O que é

Parte de quantização de um mestrado. Uma política TD3, treinada com o RLtools, roda num
**ESP32-S3** (ESP32-S3-DevKitC-1U, Xtensa LX7 a 240 MHz, FPU de precisão simples) com Zephyr. A
STM32H743 foi o alvo inicial, mas saiu do repo; planos e medições são só na ESP32-S3. Este repo saiu do
[embedded-rl](https://github.com/JoseGomesJr/embedded-rl), que continua com o resto: troca A/B de
pesos, transporte e o exemplo PPO.

**Pergunta da pesquisa:** quais os impactos de quantizar uma política de RL treinada com o RLtools,
que só trabalha com float?

**Etapa atual: W8A32** (pesos int8 por linha + escala float; ativações e bias float), **dentro do
RLtools**. O W8A8 é trabalho futuro.

| Documento | Para quê |
|---|---|
| [`quantizacao/w8a32/README.md`](quantizacao/w8a32/README.md) | **plano operacional**: atividades #1–#12, Dev A × Dev B |
| [`quantizacao/w8a32/IMPLEMENTACAO.md`](quantizacao/w8a32/IMPLEMENTACAO.md) | **diário técnico**: por tarefa, a teoria, o que foi feito e como conferir |
| [`quantizacao/CONTRATO.md`](quantizacao/CONTRATO.md) | o que o Dev A entrega e o Dev B consome: artefatos, formato do header, critérios. **Fonte de verdade** para ids, nomes e limiares |
| [`quantizacao/RESULTADOS.md`](quantizacao/RESULTADOS.md) | resultados medidos, regerado pelo `validacao/resultados.py` |
| [`quantizacao/apresentacao/`](quantizacao/apresentacao/README.md) | slides em Typst e a teoria dos algoritmos (max, GPTQ, bias correction), com as citações conferidas |

## Decisões já tomadas (não reabrir sem motivo novo)

1. **Quantizar dentro do RLtools, não com CMSIS-NN.** Com o CMSIS-NN, a comparação float × int8
   mudaria biblioteca, kernel e despacho ao mesmo tempo, e não daria para atribuir o efeito à
   quantização. Float e W8A32 usam o mesmo `rlt::evaluate` → sequential → MLP → densa, o mesmo device
   (`arm::OPT`) e o mesmo formato de laço (`nn/layers/dense/operations_arm/opt.h`).
2. **O "suporte a CMSIS" do RLtools não serve.** Só existe `nn/layers/dense/operations_arm/dsp.h`
   (CMSIS-DSP **f32**), que nem compila na API atual (`LAYER_SPEC::T` e `ROW_PITCH` não existem mais).
   Não há CMSIS-NN nem tipo inteiro no RLtools.
3. **W8A32 antes do W8A8.** O W8A32 custa bem menos, e a infraestrutura (capability, tipo por
   categoria, overloads, emissor, ambiente de validação) é reaproveitada no W8A8, que é trabalho futuro.
4. **Divisão:** o Dev A quantiza (emissor em Python + tipo e kernel no fork). O Dev B monta o
   ambiente que mede o impacto de **qualquer** artefato: começa pela política float e depois roda o
   mesmo fluxo nas quantizadas.
5. **Python não faz inferência int8.** Ele lê/emite checkpoints (`quantizacao/ptq/`). A malha
   fechada roda o **kernel real** do RLtools via `CheckpointPolicy` (ctypes).
6. **Artefato `deq`:** um checkpoint float com W = s·q. Mede o impacto no controle **antes** do
   kernel existir e é o **oráculo** do kernel W8A32 (max |Δ| ≤ 1e-5).
7. **Escopo fora:** CMSIS-NN, esp-dsp, SIMD (`SMLAD` no M7, instruções PIE da ESP32-S3), QAT,
   persistência/conversor em C++ no RLtools, troca A/B quantizada, medição por camada e com cache fria.
8. **Alvo: ESP32-S3** (no lugar da STM32H743). O device continua `arm::OPT`: apesar do
   nome, o `opt.h` e o `operations_w8a32.h` são laços C++ portáveis, sem intrínsecas ARM, e rodam
   iguais no Xtensa. O `devices::esp32::*` e o `nn/layers/dense/operations_esp32/dsp.h` (esp-dsp) do
   RLtools ficam fora pelo mesmo motivo da decisão 1: trocariam kernel e despacho junto com a
   quantização.

## Layout

```
embedded-rl-quantized/       (manifest west; topdir = diretório pai)
├── rl-tools/                SUBMÓDULO: fork JoseGomesJr/rl-tools @ f6290eea
├── quantizacao/             plano, contrato, ptq/ (weights.py: lê checkpoint.h e faz o forward float;
│                            w8a32.py: quantiza e emite os artefatos), artefatos/<id>/, validacao/,
│                            resultados/, apresentacao/ (slides Typst + README com a teoria)
├── sim/balancer/            BalancerEnv, evaluate.py (CheckpointPolicy), train_td3.py, tools/policy_lib.cpp
│   └── out/td3_s0/          run antiga (a de origem atual, td3_s1_40k, está em app/src/checkpoint.h)
├── app/                     firmware Zephyr = bancada de teste (self-test + ciclos em bench.c)
│   └── boards/              esp32s3_devkitc_esp32s3_procpu.{conf,overlay}
├── host-selftest/           mesmo self-test em x86
└── rltools-module/          módulo Zephyr que expõe rl-tools/include (caminho ../rl-tools)
```

Artefatos de política (contrato §2): `quantizacao/artefatos/<id>/{checkpoint.h, artefato.json, reference.h}`,
com ids `float`, `deq_b8_{row,tensor}`, `deq_b8_row_gptq` e `w8a32_b8_row[_gptq]` (`_gptq` = GPTQ + bias correction). Resultados em `quantizacao/resultados/` e
`quantizacao/RESULTADOS.md`.

## Comandos

```bash
# Python (da raiz do repo; venv com sim/balancer/requirements.txt + pytest)
python -m pytest quantizacao/ptq sim/balancer/tests
python quantizacao/ptq/weights.py [--evaluate]          # forward NumPy × reference.h (e V4 float)
python quantizacao/ptq/w8a32.py [--emit-deq] [--emit]   # sem flag: tabela de erro; com flags: regera os artefatos
cd sim/balancer && python evaluate.py --controller td3 --checkpoint out/td3_s0/checkpoint.h

# host-selftest (da raiz)
g++ -std=c++17 -O3 -I rl-tools/include -I quantizacao/artefatos/float host-selftest/main.cpp -o /tmp/hs && /tmp/hs
#   variantes: -ffast-math; -ffast-math -DHOST_ARM_OPT (kernel opt.h do firmware em x86)

# Zephyr (do topdir do west, que tem o Zephyr na revisão do west.yml)
west build -b native_sim/native/64 embedded-rl-quantized/app -d build/ns64 && build/ns64/zephyr/zephyr.exe --stop_at=4
west build -b esp32s3_devkitc/esp32s3/procpu embedded-rl-quantized/app -d build/esp32s3 \
    -- -DPOLICY_ARTIFACT=$PWD/embedded-rl-quantized/quantizacao/artefatos/<id>
west flash -d build/esp32s3
west build -d build/esp32s3 -t rom_report && west build -d build/esp32s3 -t ram_report
python embedded-rl-quantized/quantizacao/validacao/alvo.py embedded-rl-quantized/quantizacao/artefatos/<id> \
    --build build/esp32s3 --log <serial.log>        # grava resultados/<id>.z2.json e regera o RESULTADOS.md
```

## Armadilhas conhecidas

- **`ninja` não está no PATH do sistema** nesta máquina; ele está em `~/mestrado/embedded-rl/.venv/bin`. Use esse venv ou ponha esse diretório no PATH antes do `west build`.
- **`native_sim` de 32 bits falha** (faltam os headers multilib do gcc, `bits/libc-header-start.h`). Use `native_sim/native/64`.
- **ESP32-S3:**
  - O board target é `esp32s3_devkitc/esp32s3/procpu`; os arquivos em `app/boards/` levam esse nome com `_` no lugar de `/`.
  - O `CONFIG_FPU` e o `CONFIG_TIMING_FUNCTIONS` ligam só nesta placa (`app/boards/esp32s3_devkitc_esp32s3_procpu.conf`).
  - **Console:** o overlay põe o console no `usb_serial` (USB Serial/JTAG), ou seja, na porta USB nativa da DevKitC, que aparece como `/dev/ttyACM0`. O `main.c` espera 3 s e repete o relatório.
  - **Clock:** 240 MHz, o padrão da placa, sem overlay. Os ciclos vêm do CCOUNT, pelo `timing_counter_get`.
  - **FPU só de precisão simples:** qualquer `double` no caminho quente vira emulação em software. A política é toda em `float`.
  - **Pesos em flash externa:** `.rodata` e `.text` rodam da flash SPI pelo cache. A medição é com o cache quente (descarte de 100); cache fria está fora do escopo.
  - **Memória:** o `alvo.py` descarta as seções `*dummy` do ESP32, que reservam endereço mas não ocupam memória.
  - Se o `west flash` não entrar no bootloader: segurar **BOOT**, apertar **RST** e soltar.
- **`app/src/policy.cpp` compila com `-O3 -ffast-math`.** Referências geradas no host devem usar as mesmas flags (`CheckpointPolicy(..., arm_opt=True)` = `-ffast-math -DHOST_ARM_OPT`).
- **FAST_TANH ≠ tanh:** as camadas ocultas usam a Padé com clamp ±3 (`math/operations_generic.h:246-251`). Em Python, use `weights.fast_tanh`, nunca `np.tanh`.
- **Checkpoint do pip:** o `train_td3.py` aplica um `fix_checkpoint` por causa de um bug em `nn/layers/td3_sampling/persist_code.h:36` (emite `float` onde espera uma TYPE_POLICY).
- **Inferência do pip rltools 2.2.1:** não usa `Mode<Evaluation>`, e a `td3_sampling` soma ruído. Por isso a avaliação usa o `policy_lib.cpp` compilado contra o fork.
- **`CheckpointPolicy` grava o `.so`** no diretório do checkpoint, nomeado pelo sha1 do header. Um define de kernel precisa entrar no nome do arquivo (contrato §7). Os `.so` são ignorados pelo git.

## RLtools por dentro (fork, caminhos em `rl-tools/include/rl_tools/`)

- **Capability:** `nn/capability/capability.h:29-38`. `Forward` fixa `PARAMETER_TYPE = Plain`; o W8A32 acrescenta um 3º parâmetro com default `Plain`.
- **Parâmetros da densa:** `nn/layers/dense/layer.h:96-102` instancia pesos e bias com `SPEC::PARAMETER_TYPE::Specification<7 args>` + `CATEGORY_TAG` (`Weights`/`Biases`).
- **Despacho:**
  - O evaluate genérico fica em `nn/layers/dense/operations_generic.h:95`, e a ponte Tensor→Matrix em `:362`.
  - O `opt.h:13` especializa `devices::arm::OPT&`.
  - Um kernel novo para camada quantizada precisa de **dois overloads**: `DEVICE&`, que ganha no host porque `operations_cpu.h` está vazio, e `arm::OPT&`, sem o qual a chamada fica ambígua com o `opt.h`.
- **A sequential monta as camadas a partir da sua própria capability** (`nn_models/sequential/model.h:233-243`). No checkpoint, **todas** as `capability::Forward<true, true>` têm de mudar juntas; a `td3_sampling` (`Forward<true, false>`) não usa `PARAMETER_TYPE`.
- **Checagens de tipo entre camadas:** estão comentadas (`dense/layer.h:21-22`, `mlp/operations_generic.h:70-71`). Os buffers do MLP usam `GET<mlp::BuffersTag>` (`mlp/network.h:86-97`), o que é útil para o W8A8.
- **Persistência:** o `get_type_string` não aceita `signed char`/`int8_t`, e o `data_ss << int8` imprime caractere. Por isso o emissor é em Python, por transformação de texto do `checkpoint.h`.
- **Mudanças no fork:** devem ir numa branch própria (por exemplo `quantized`) no `JoseGomesJr/rl-tools`, e o submódulo deste repo passa a apontar para ela. Não mexer no `main` do fork.

## Linhas de base medidas (política de origem `td3_s1_40k`)

| Onde | float | `w8a32_b8_row` |
|---|---|---|
| ESP32-S3, 240 MHz (Z2) | self-test PASS, abs_diff 6,7e-8, max 1,8e-7; 11 086 ciclos (46,2 µs) | PASS, 9,0e-8; 12 488 ciclos (52,0 µs, +12,6 %) |
| ESP32-S3, flash da política | 6618 B | 3261 B (−50,7 %) |
| native_sim/64 | PASS, abs_diff 3,2e-8 | PASS, 0 |
| host-selftest (`-O3`) | PASS, abs_diff 7,5e-8 | — |
| V4, 100 episódios, seeds 10000+ | 0,98 / 945,9 | 0,98 / 944,6. **Piso de ruído:** 1 p.p. de sucesso |

Parâmetros: 1312 pesos + 65 bias = 5508 B em float → ≈ 1832 B em W8A32. Sem SIMD, o W8A32 é mais
lento que o float (carga do int8 + conversão para float antes da FMA). Isso também é resultado.

## Convenções

- **Planos e READMEs de atividades:** formato de issue do GitHub (título, labels, checklist, aceite, dependências). **Sem horas nem datas** no README de atividades; estimativas ficam em documentos à parte.
- **Seeds:** avaliação 10000+, referência 20000, calibração (`gptq_bc`) 30000+. Nunca misturar.
- **Mudanças no contrato:** precisam ser avisadas ao outro dev e obrigam a regerar os artefatos e referências afetados.
- **Prazo da etapa:** 09/12/2026, com dois devs.
