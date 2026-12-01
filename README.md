# embedded-rl-quantized

Quantização de uma política de RL treinada com o [RLtools](https://github.com/JoseGomesJr/rl-tools)
e embarcada num STM32H743 com Zephyr. Este repo separa do
[embedded-rl](https://github.com/JoseGomesJr/embedded-rl) só o que essa parte do trabalho precisa.

**Pergunta da pesquisa:** quais os impactos de quantizar uma política de RL treinada com o RLtools,
que só trabalha com float?

- **Etapa atual — W8A32** (pesos int8, ativações float, dentro do RLtools): [atividades](quantizacao/w8a32/README.md) e [contrato entre os devs](quantizacao/CONTRATO.md).
- **Trabalho futuro — W8A8:** [plano](quantizacao/w8a8/README.md) e [avaliação de esforço](quantizacao/w8a8/ESFORCO.md).
- Contexto e estudos: [`quantizacao/README.md`](quantizacao/README.md).

## Layout

```
<topdir>/                       ← workspace west
├── embedded-rl-quantized/      ← este repositório (manifest west)
│   ├── rl-tools/               submódulo: fork do RLtools
│   ├── quantizacao/            plano, contrato, ptq/ (quantização em Python)
│   ├── sim/balancer/           simulação do robô, avaliação em malha fechada, run td3_s0
│   ├── app/                    firmware Zephyr: self-test da política (bancada de teste)
│   ├── host-selftest/          o mesmo self-test em x86, sem Zephyr
│   ├── rltools-module/         módulo Zephyr que expõe rl-tools/include
│   ├── boards/                 board extension da WeAct MiniSTM32H743 (runner openocd)
│   └── docs/                   docs herdadas do embedded-rl (Zephyr, desempenho, validação)
├── zephyr/
└── modules/hal/{cmsis,cmsis_6,stm32}/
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

# firmware (do topdir do west)
west build -b mini_stm32h743 embedded-rl-quantized/app -d build/stm32
west flash -d build/stm32                  # se o núcleo não conectar: BOOT0 + RST antes
west build -b native_sim/native/64 embedded-rl-quantized/app -d build/native_sim
build/native_sim/zephyr/zephyr.exe --stop_at=4
```

Também compila a partir de um workspace west existente que já tenha o Zephyr nessa revisão
(por exemplo, o do embedded-rl): basta clonar este repo dentro do topdir e passar
`embedded-rl-quantized/app` ao `west build`.
