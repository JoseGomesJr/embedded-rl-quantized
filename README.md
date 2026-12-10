# embedded-rl-quantized

Quantização de uma política de RL treinada com o [RLtools](https://github.com/JoseGomesJr/rl-tools)
e embarcada numa ESP32-S3 (Xtensa LX7, 240 MHz) com Zephyr. Este repo separa do
[embedded-rl](https://github.com/JoseGomesJr/embedded-rl) só o que essa parte do trabalho precisa.

**Pergunta da pesquisa:** quais os impactos de quantizar uma política de RL treinada com o RLtools,
que só trabalha com float?

- Etapa atual, W8A32 (pesos int8, ativações float, dentro do RLtools): [atividades](quantizacao/w8a32/README.md), [diário técnico](quantizacao/w8a32/IMPLEMENTACAO.md) e [contrato entre os devs](quantizacao/CONTRATO.md).
- Resultados: [`quantizacao/RESULTADOS.md`](quantizacao/RESULTADOS.md).
- Apresentação e teoria dos algoritmos: [`quantizacao/apresentacao/`](quantizacao/apresentacao/README.md).
- Trabalho futuro: W8A8 (pesos e ativações int8).

## Layout

```
<topdir>/                       ← workspace west
├── embedded-rl-quantized/      ← este repositório (manifest west)
│   ├── rl-tools/               submódulo: fork do RLtools
│   ├── quantizacao/            plano, contrato, ptq/ (quantização em Python), artefatos, resultados, apresentação
│   ├── sim/balancer/           simulação do robô, avaliação em malha fechada, run td3_s0
│   ├── app/                    firmware Zephyr: self-test da política (bancada de teste)
│   ├── host-selftest/          o mesmo self-test em x86, sem Zephyr
│   └── rltools-module/         módulo Zephyr que expõe rl-tools/include
├── zephyr/
└── modules/hal/{cmsis,cmsis_6,espressif}/
```

## Setup

```bash
mkdir rlq && cd rlq
git clone --recursive git@github.com:JoseGomesJr/embedded-rl-quantized.git
python3 -m venv .venv && source .venv/bin/activate
pip install west -r embedded-rl-quantized/sim/balancer/requirements.txt pytest
west init -l embedded-rl-quantized
west update
pip install -r zephyr/scripts/requirements-base.txt
west blobs fetch hal_espressif
export ZEPHYR_SDK_INSTALL_DIR=~/zephyr-sdk-1.0.1
```

Clonou sem `--recursive`? Rode `git submodule update --init` dentro do repo.

## Uso

```bash
# testes Python (da raiz do repo)
python -m pytest quantizacao/ptq sim/balancer/tests

# avaliação em malha fechada da política float
cd sim/balancer && python evaluate.py --controller td3 --checkpoint out/td3_s0/checkpoint.h && cd -

# self-test no host (da raiz do repo)
g++ -std=c++17 -O3 -I rl-tools/include -I quantizacao/artefatos/float host-selftest/main.cpp -o /tmp/hs && /tmp/hs

# firmware (do topdir do west); -DPOLICY_ARTIFACT escolhe o artefato (padrão: float)
west build -b esp32s3_devkitc/esp32s3/procpu embedded-rl-quantized/app -d build/esp32s3
west flash -d build/esp32s3                # console em /dev/ttyACM0 (USB Serial/JTAG)
west build -b native_sim/native/64 embedded-rl-quantized/app -d build/native_sim
build/native_sim/zephyr/zephyr.exe --stop_at=4
```

Também compila a partir de um workspace west existente que já tenha o Zephyr nessa revisão
(por exemplo, o do embedded-rl): basta clonar este repo dentro do topdir e passar
`embedded-rl-quantized/app` ao `west build`.
