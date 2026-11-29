# `BalancerEnv`: robô de autoequilíbrio (pêndulo invertido sobre rodas, 2D)

Simulação barata do [Yahboom MicroROS self-balancing robot](https://www.yahboom.store/products/microros-self-balancing-robot)
para treinar uma política de equilíbrio com o **TD3 do RLtools** (pacote pip `rltools`) e
embarcá-la no firmware. A ideia segue o [learning-to-fly](https://github.com/arplaboratory/learning-to-fly)
(L2F): o modelo é simples, mas inclui o que pesa na transferência para o robô real. São eles a
dinâmica do atuador, os sensores com ruído e quantização, a latência, o histórico de ações na
observação, a randomização de domínio, a recompensa quadrática e a terminação por queda.

A política nunca vê o estado verdadeiro, só o que o firmware consegue medir. O contrato
observação/ação está em [`balancer/interface.py`](balancer/interface.py) e é o mesmo que o
firmware vai implementar em C na fase de RL online (arquitetura híbrida, com troca A/B de
pesos).

## Execução

Da raiz do repositório:

```bash
source .venv/bin/activate
pip install -r sim/balancer/requirements.txt
cd sim/balancer

pytest -q tests                                     # sanidade da planta (equilíbrio, energia, sinais, encoder, determinismo)
python evaluate.py --controller lqr                 # baseline LQR em 100 episódios randomizados
python evaluate.py --controller yahboom             # controlador de fábrica da Yahboom
python train_td3.py --seed 0 --steps 300000         # treina (~12 min); saída em out/<run>/
python train_td3.py --seeds 1,2,3,4,5,6 --eval-every 5000 --extrack-checkpoints --name td3_struts  # um processo por seed, em paralelo; saída em out/td3_struts_s<seed>/
python evaluate.py --controller all --checkpoint out/<run>/checkpoint.h --plot out/<run>/cmp.png
```

A primeira chamada do `rltools.TD3` compila a interface C++ (cerca de 1 min, com cache em
`/tmp/rltools`).

Para usar o ambiente direto:

```python
from balancer import make                      # Gymnasium, com TimeLimit de 1000 passos
env = make(randomize=True, disturbances=True)
obs, info = env.reset(seed=0)
obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
info["theta"], info["x"]                       # estado verdadeiro, só para análise
```

Para conferir o checkpoint contra o **fork** do RLtools usado no firmware, a partir do topdir
`~/mestrado`:

```bash
RUN=sim/balancer/out/<run>
g++ -std=c++17 -O3 -ffast-math -DHOST_ARM_OPT -I rl-tools/include -I $RUN \
    sim/balancer/tools/check_checkpoint.cpp -o build/cc && build/cc
```

`-DHOST_ARM_OPT` usa o mesmo kernel denso do firmware (`devices::arm::OPT`). O teste avalia as
32 observações do `reference.h` e exige `abs_diff < 1e-5`.

### Acompanhar o treino no navegador (ExTrack UI do RLtools)

O `train_td3.py` grava cada run no layout da **ExTrack UI**, a interface web de experimentos do
RLtools (`rl-tools/static/extrack_ui`). A cada avaliação (`--eval-every`), ele salva os 5
primeiros episódios e um ponto da curva de aprendizado. A UI anima os episódios do passo mais
recente com a função de render [`web/ui.esm.js`](web/ui.esm.js) e plota o retorno × passo.

```bash
# terminal 1, no topdir ~/mestrado: baixa as dependências JS (1ª vez), reindexa a cada 10 s e serve na porta 8000
mkdir -p sim/balancer/experiments
rl-tools/tools/serve.sh . sim/balancer/experiments

# terminal 2
cd sim/balancer && python train_td3.py --eval-every 5000
```

Abra <http://localhost:8000/rl-tools/static/extrack_ui/?experiments=/sim/balancer/experiments/>.
Recarregue a página para ver o passo mais novo: o `serve.sh` refaz o índice a cada 10 s.

| Na página | O que é |
|---|---|
| Latest Run | player dos episódios de avaliação do último passo (política determinística, parâmetros randomizados). Botões para trocar de episódio |
| Learning Curves | retorno médio × passo de treino (`return.json`) |
| Tabela | todas as runs, agrupadas por *algorithm* (`td3`) e *environment* (`balancer`) |

Na animação:

| Elemento | Significado |
|---|---|
| corpo azul | ângulo verdadeiro θ |
| linha tracejada laranja | estimativa $\hat\theta$ do Kalman, que é o que a política vê |
| ponto amarelo | CG |
| raios da roda | rolamento |
| barra no canto | PWM $a_t$ |
| seta vermelha | empurrão |
| fundo vermelho | queda |

Layout gravado em `experiments/<run>/56fd71a_balancer_algorithm_environment/td3_balancer/<seed>/`:

| Arquivo | Conteúdo |
|---|---|
| `ui.esm.js` | função de render |
| `return.json` | curva de aprendizado |
| `description.txt` | descrição da run |
| `steps/<passo>/trajectories.json.gz` | mesmo formato do step C++ `save_trajectories` |
| `steps/<passo>/checkpoint.h` | só com `--extrack-checkpoints` |

Para desligar, use `--no-extrack`. A render pode ser editada e testada interativamente em
<https://studio.rl.tools>, colando o conteúdo do `ui.esm.js`.

### Vídeo e janela local (Gymnasium)

O `BalancerEnv` implementa `render_mode="rgb_array"` e `"human"`, com o mesmo desenho, feito com
Pillow. Assim o `gymnasium.wrappers.RecordVideo` funciona:

```bash
python evaluate.py --controller td3 --checkpoint out/<run>/checkpoint.h --video out/videos --video-episodes 3
```

```python
env = make(render_mode="human")    # janela matplotlib
```

### Arquivos

| Arquivo | Conteúdo |
|---|---|
| `balancer/params.py` | parâmetros físicos com fonte e tag C/E, faixas de randomização |
| `balancer/dynamics.py` | equações de Lagrange, RK4, linearização |
| `balancer/actuator.py` | ponte H + motor 520 (reta torque×velocidade, atrito, atraso) |
| `balancer/sensors.py` | MPU6050 (gyro, acelerômetro), filtro de Kalman do pitch, encoder |
| `balancer/interface.py` | **contrato** da observação e da ação (escalas, ordem) |
| `balancer/env.py` | `BalancerEnv`: reset, step, recompensa, terminação |
| `balancer/baselines.py` | LQR e controlador de fábrica da Yahboom |
| `train_td3.py` | treino TD3, export do `checkpoint.h` + `reference.h` + `config.json` |
| `evaluate.py` | métricas em N episódios; gráficos |
| `tools/check_checkpoint.cpp` | self-test do checkpoint contra o fork (`rl-tools/include`) |
| `tools/policy_lib.cpp` | a política compilada contra o fork como `.so`, usada pelo `evaluate.py` |
| `balancer/extrack.py` | grava a run no layout da ExTrack UI do RLtools |
| `web/ui.esm.js` | função de render da ExTrack UI / studio.rl.tools |
| `balancer/render.py` | `render()` do Gymnasium (Pillow), para `RecordVideo` e janela local |

## Descrição

O problema é um POMDP $(\mathcal S, \mathcal A, \mathcal O, P, r, \gamma)$. O estado da planta é
$s = (x, \dot x, \theta, \dot\theta)$, em que $x$ é a posição do eixo das rodas (m, positiva para a frente) e
$\theta$ é o pitch do corpo a partir da vertical (rad, positivo inclinado para a frente). A política
recebe apenas a observação $o_t$ montada a partir de sensores simulados.

### Dinâmica

O corpo tem massa $M$, CG a $l$ do eixo e inércia $I_b$. Ele se apoia em duas rodas com massa total
$m_w$, raio $r$ e inércia $I_w$, que rolam sem deslizar. Os rotores dos dois motores giram com a
velocidade **relativa** roda–corpo vezes a redução $n$, e a inércia deles vista na saída é
$J_m = 2n^2 J_{rotor}$. As equações de Lagrange, com o torque $\tau$ do eixo e uma força horizontal de
perturbação $F$ no CG, são:

$$
\begin{bmatrix} M_{11} & M_{12} \\ M_{12} & M_{22} \end{bmatrix}
\begin{bmatrix} \ddot x \\ \ddot\theta \end{bmatrix}
=
\begin{bmatrix} Ml\sin\theta\,\dot\theta^2 + \tau/r + F \\ Mgl\sin\theta - \tau + Fl\cos\theta \end{bmatrix}
$$

$$
M_{11} = M + m_w + \frac{I_w + J_m}{r^2},\qquad
M_{12} = Ml\cos\theta - \frac{J_m}{r},\qquad
M_{22} = I_b + Ml^2 + J_m
$$

$\tau$ age entre roda e corpo: empurra a roda para a frente e o corpo para trás. A integração usa
RK4 com $\Delta t_{sim} = 1$ ms. A política age a cada $\Delta t = 5$ ms (200 Hz, o período da malha do
firmware Yahboom), com a tensão constante entre decisões (ZOH), o que dá 5 subpassos por ação.

Com os parâmetros nominais, a linearização tem um polo instável em $\approx +7{,}2$ rad/s. Sem
controle, o robô vai de 3° a 40° em cerca de 0,46 s.

### Atuador

A ação $a_t$ vira tensão em cada motor:

$$
V_t = \mathrm{clip}(a_{t-k}, -1, 1)\cdot\frac{2600}{2880}\cdot V_{bat}
$$

O fator $2600/2880$ é a saturação de PWM do firmware (ARR 2880). O atraso de transporte é
$k \in \{0, 1\}$ períodos.

Cada motor 520 (1:30) segue a reta torque×velocidade do datasheet, com a indutância desprezada
($L/R \ll 5$ ms):

$$
\tau_m = \tau_{stall}\left(\frac{V_t}{V_{nom}} - \frac{\omega_{rel}}{\omega_{nl}}\right),
\qquad \omega_{rel} = \frac{\dot x}{r} - \dot\theta,\qquad |\tau_m| \le \tau_{stall}\frac{V_{bat}}{V_{nom}}
$$

A caixa de redução acrescenta atrito viscoso e seco:
$\tau_f = -b\,\omega_{rel} - \tau_c\tanh(\omega_{rel}/\varepsilon)$. O torque total no eixo é
$\tau = 2(\tau_m + \tau_f)$. O atrito seco $\tau_c$ é o que cria a zona morta do PWM.

### Sensores

| Sensor | Modelo |
|---|---|
| Gyro (MPU6050) | $\omega^{gyro}_t = \dot\theta_t + b_g + \eta$, com $b_g$ sorteado por episódio e $\eta \sim \mathcal N(0, \sigma_g^2)$ |
| Acelerômetro | força específica no ponto da IMU, no referencial do corpo, com ruído. Inclui a aceleração linear do corpo, então o ângulo do acelerômetro, $\theta^{acc} = \mathrm{atan2}(-a_f, a_u)$, erra quando o robô acelera |
| Pitch $\hat\theta_t$ | filtro de Kalman 1D com estado (ângulo, bias do gyro). Prediz com o gyro e corrige com $\theta^{acc}$, a 200 Hz, a mesma estrutura do firmware Yahboom |
| Encoder | 1320 contagens por volta da roda (11 linhas × 4 × 30), só valores inteiros. Mede a rotação da roda **relativa ao corpo**, $\varphi_{rel} = x/r - \theta$, porque o motor está preso no corpo |

## Espaço de ações

$\mathcal A = [-1, 1]$ (`Box(-1, 1, (1,), float32)`): o duty normalizado, aplicado igual às duas rodas.

| Índice | Ação | Mín | Máx | No firmware |
|---|---|---|---|---|
| 0 | $a_t$ | −1 | 1 | PWM $= a_t \cdot 2600$ (de 2880) |

O RLtools exige ações normalizadas em $[-1, 1]$. O ator do TD3 termina em `tanh`, seguido de
um `clamp`.

## Espaço de observações

$\mathcal O \subset \mathbb R^8$ (`Box(-inf, inf, (8,), float32)`). Cada componente é dividido por uma
escala fixa, definida em `interface.py`. Não há camada de normalização na rede: o firmware aplica
as mesmas escalas.

| Índice | Observação | Origem | Escala |
|---|---|---|---|
| 0 | $\hat\theta_t$ | Kalman (gyro + acelerômetro) | 0,7 rad |
| 1 | $\omega^{gyro}_t$ | gyro com ruído e bias | 5 rad/s |
| 2 | $\hat v_t = \Delta n_t \cdot \frac{2\pi r}{1320} / \Delta t$ | contagens do encoder em 5 ms; resolução ≈ 0,032 m/s | 1 m/s |
| 3 | $\hat p_t = n_t \cdot \frac{2\pi r}{1320}$ | contagens acumuladas desde o reset | 1 m |
| 4–7 | $a_{t-1}, a_{t-2}, a_{t-3}, a_{t-4}$ | histórico de ações, como no L2F; dá à política o que ainda está "em trânsito" no atraso | 1 |

## Recompensa

A recompensa é um custo quadrático sobre o estado verdadeiro, com um bônus constante, no formato
da `reward_functions/squared.h` do L2F:

$$
r_t = c - \left(w_\theta\theta_t^2 + w_{\dot\theta}\dot\theta_t^2 + w_x x_t^2 + w_{\dot x}\dot x_t^2
+ w_a a_t^2 + w_{\Delta a}(a_t - a_{t-1})^2 + w_{\Delta^2 a}(a_t - 2a_{t-1} + a_{t-2})^2\right)
$$

| Termo | Peso | Papel |
|---|---|---|
| $c$ | 1,0 | bônus de sobrevivência, **só fora da haste**; cair zera toda a recompensa futura, então manter-se em pé domina, e ficar na haste ou arrastá-la nunca compensa |
| $w_\theta$ | 1,0 | ficar em pé |
| $w_{\dot\theta}$ | 0,05 | amortecer a oscilação |
| $w_x$ | 0,5 | segurar a posição |
| $w_{\dot x}$ | 0,1 | não derivar |
| $w_a$ | 0,01 | esforço |
| $w_{\Delta a}$ | 0,1 | suavidade, contra chattering no PWM |
| $w_{\Delta^2 a}$ | 0,1 | tremor: vale zero numa rampa (a manobra de levantar) e $4A$ num PWM que alterna $\pm A$ a cada passo |

O $w_{\Delta a}$ sozinho deixava o tremor barato: um PWM alternando $\pm 0{,}3$ custava 0,036 por passo
(3,6 % do bônus). Com o $w_{\Delta^2 a}$, custa 0,18. A `td3_s0` tremia: o $\Delta a$ trocava de sinal em
53 % dos passos. O `evaluate.py` mede o tremor como `mean_abs_da` (média de $|a_t - a_{t-1}|$).

Todos os termos usam grandezas que os sensores estimam. No RL online, o host calcula $r_t$ a
partir das observações enviadas pela placa.

## Estado inicial

Metade dos episódios (`InitRanges.p_strut = 0,5`) parte **apoiada na haste**, e a outra metade parte **perto da vertical**:

| Variável | Na haste | Perto da vertical |
|---|---|---|
| $\theta_0$ | $\pm\theta_{rest}$, lado sorteado | $\mathcal U(-0{,}3;\ 0{,}3)$ rad |
| $\dot\theta_0$ | 0 | $\mathcal U(-1;\ 1)$ rad/s |
| $x_0$ | $\mathcal U(-0{,}2;\ 0{,}2)$ m | $\mathcal U(-0{,}2;\ 0{,}2)$ m |
| $\dot x_0$ | 0 | $\mathcal U(-0{,}3;\ 0{,}3)$ m/s |

$\theta_{rest}$ vale 30° e é randomizado em [28°; 32°]. O valor foi deduzido do firmware de fábrica,
que levanta o robô a partir da base: com os motores ligados, o PD satura na direção da inclinação.
No modelo, o `YahboomController` levanta e equilibra com $\theta_{rest}$ entre 28° e 32°, e falha a
partir de 34°. A 30°, o PWM a pleno para o lado da inclinação leva o corpo à vertical em cerca de
0,2 s.

O Kalman começa convergido ($\hat\theta_0 = \theta_0 + \mathcal N(0, 0{,}02^2)$) e o histórico de ações
começa zerado.

### Randomização de domínio, sorteada a cada `reset`

| Parâmetro | Nominal | Faixa | |
|---|---|---|---|
| massa total | 1,02 kg | ×[0,8; 1,2] | C |
| altura do CG $l$ | 55 mm | [40; 70] mm | **E** (medir) |
| inércia do corpo $I_b$ | 2,5·10⁻³ kg m² | ×[0,7; 1,3] | E |
| inércia do rotor $J_{rotor}$ | 1·10⁻⁶ kg m² | ×[0,5; 1,5] | E |
| $\tau_{stall}$, $\omega_{nl}$ | 0,47 N m, 34,9 rad/s | ×[0,85; 1,15] cada | C (datasheet) |
| atrito seco $\tau_c$ | 0,05 N m | [0,01; 0,10] N m | E |
| atrito viscoso $b$ | 10⁻³ N m s | ×[0,5; 2] | E |
| $V_{bat}$ | 12 V | [11,1; 12,6] V | C (pack 3S) |
| bias do gyro $b_g$ | 0 | [−0,02; 0,02] rad/s | E |
| ruído do gyro, do acelerômetro | 0,01 rad/s, 0,05 m/s² | ×[0,5; 2] | E |
| atraso $k$ | 0 | {0, 1} período | E |
| força constante no CG | 0 | $\mathcal N(0, 0{,}1^2)$ N | — |
| empurrões | — | prob. 0,4%/passo, $\mathcal N(0, 1)$ N por 0,1 s | — |

## Fim do episódio

| Tipo | Condição | `d` no alvo do TD3 |
|---|---|---|
| Terminação | queda: voltar à haste ($\lvert\theta\rvert \ge \theta_{rest} - 1°$) depois de ter saído dela, ou continuar na haste depois de 200 ms (`STANDUP_STEPS`; o Yahboom e o LQR saem em 35 ms de mediana e 60 ms no máximo, arrastando 0,3 cm); ou $\lvert x\rvert > 1$ m | 1 (sem bootstrap) |
| Truncamento | 1000 passos (5 s) | 0 (com bootstrap) |

Na ponte Python do rltools, o truncamento é feito pelo próprio laço C++, a partir de
`env.spec.max_episode_steps`. Por isso o ambiente é criado com `make()`, que registra o
`TimeLimit`.

## Treinamento (TD3)

O TD3 (Fujimoto et al., 2018) usa um ator determinístico $\mu_\phi(o)$, dois críticos
$Q_{\psi_1}, Q_{\psi_2}$ e cópias-alvo $\phi', \psi'_1, \psi'_2$.

**Coleta.** Os primeiros `N_WARMUP_STEPS` passos usam ações aleatórias. Depois:

$$
a_t = \mathrm{clip}\big(\mu_\phi(o_t) + \epsilon,\,-1,\,1\big),\qquad \epsilon\sim\mathcal N(0,\sigma^2)
$$

A transição $(o_t, a_t, r_t, o_{t+1}, d_t)$ vai para o replay buffer $\mathcal D$.

**Crítico, a cada passo.** Para um lote amostrado de $\mathcal D$, o alvo usa *target policy smoothing*
e o mínimo dos dois críticos (*clipped double-Q*):

$$
\tilde a = \mathrm{clip}\big(\mu_{\phi'}(o') + \mathrm{clip}(\tilde\epsilon, -c, c),\,-1,\,1\big),\qquad \tilde\epsilon\sim\mathcal N(0,\tilde\sigma^2)
$$

$$
y = r + \gamma(1-d)\min_{i=1,2} Q_{\psi'_i}(o', \tilde a),\qquad
\mathcal L(\psi_i) = \mathbb E_{\mathcal D}\big[(Q_{\psi_i}(o,a) - y)^2\big]
$$

**Ator, com atraso.** A cada `ACTOR_TRAINING_INTERVAL` passos, o ator segue o gradiente

$$
\nabla_\phi J = \mathbb E_{\mathcal D}\big[\nabla_a Q_{\psi_1}(o,a)\big|_{a=\mu_\phi(o)}\nabla_\phi\mu_\phi(o)\big]
$$

e os alvos são atualizados por Polyak: $\theta' \leftarrow \rho\,\theta' + (1-\rho)\,\theta$.

O laço (replay buffer, redes, Adam) roda em C++, compilado pelo `rltools`, e chama `env.step` em
Python a cada passo. São cerca de 450 passos/s numa CPU de 16 núcleos, dominados pelas
atualizações das redes.

| Hiperparâmetro | Valor | Nome no `rltools.TD3` |
|---|---|---|
| $\gamma$ | 0,99 | `GAMMA` |
| $\sigma$ (exploração) | 0,1 | `EXPLORATION_NOISE` |
| $\tilde\sigma$, $c$ | 0,2, 0,5 | `TARGET_NEXT_ACTION_NOISE_STD`, `_CLIP` |
| $\rho$ | 0,995 | `ACTOR_POLYAK`, `CRITIC_POLYAK` |
| atraso do ator e dos alvos | 2 | `ACTOR_TRAINING_INTERVAL`, `*_TARGET_UPDATE_INTERVAL` |
| lote | 256 | `ACTOR_BATCH_SIZE`, `CRITIC_BATCH_SIZE` |
| passos | 3·10⁵ (≈ 25 min de robô) | `STEP_LIMIT` |
| aquecimento | 10⁴ | `N_WARMUP_STEPS` |
| replay buffer | 3·10⁵ | `REPLAY_BUFFER_CAP` |
| ator | 8 → 32 → 32 → 1, `FAST_TANH` nas ocultas, `tanh` na saída (1 377 parâmetros) | `ACTOR_HIDDEN_DIM`, `ACTOR_NUM_LAYERS=3` |
| críticos | 9 → 64 → 64 → 1, `RELU` | `CRITIC_*` |
| otimizador | Adam, $\alpha = 10^{-3}$ | `OPTIMIZER_ALPHA` |

O ator é pequeno de propósito: ele vai rodar a 200 Hz no Cortex-M.

### Saída (`out/<run>/`)

| Arquivo | Conteúdo |
|---|---|
| `checkpoint.h` | ator exportado (`state.export_policy()`), no namespace `policy`, modelo `sequential(mlp, td3_sampling)` |
| `reference.h` | 32 pares observação → ação, de um episódio real, para o self-test |
| `config.json` | hiperparâmetros, parâmetros da simulação, contrato da observação, avaliação final |
| `eval.json`, `progress.csv`, `trajectories.png` | métricas e curvas |

**Bug do RLtools, contornado no `train_td3.py`.** O `nn/layers/td3_sampling/persist_code.h:36`
grava `TYPE_POLICY::DEFAULT` (`float`) como primeiro argumento de `td3_sampling::Configuration`,
que espera `numeric_types::Policy<float>`. Sem a correção, nenhum checkpoint TD3 compila. O bug
está tanto no pip 2.2.1 quanto no fork `b32d998`; `fix_checkpoint()` corrige o texto exportado.

**Versões.** O pip `rltools==2.2.1` traz o próprio `rl_tools`. O checkpoint gerado com ele compila
e reproduz as ações no fork `b32d998` (verificado com `tools/check_checkpoint.cpp`).

## Resultados

Avaliação em 100 episódios randomizados com perturbações, seeds 10000–10099, diferentes das do
treino:

| Controlador | Sucesso | Retorno | RMS θ | \|x\| final | \|a\| médio |
|---|---|---|---|---|---|
| LQR (modelo nominal, estado reconstruído dos sensores) | 0,99 | 965 | 3,8° | 0,11 m | 0,29 |
| Yahboom de fábrica (com +1300 de zona morta) | 0,96 | 886 | 4,4° | 0,11 m | 0,59 |
| TD3, `td3_s0` (300 mil passos, 11,5 min) | 0,87 | 854 | 4,5° | 0,44 m | 0,38 |

`python evaluate.py --controller all --checkpoint out/td3_s0/checkpoint.h --plot out/td3_s0/cmp.png`

- No modelo **nominal**, sem randomização nem perturbações, o TD3 tem 100% de sucesso. Sob
  randomização, as 13 falhas são 7 quedas e 6 derivas além de \|x\| = 1 m: a política segura o
  ângulo, mas segura mal a posição.
- A ação do TD3 é a mais suave das três. O LQR e o controlador da Yahboom fazem chattering, porque
  a velocidade do encoder é quantizada em ~0,032 m/s e o ganho é alto. No controlador da Yahboom,
  a compensação de zona morta piora o efeito.
- O retorno de avaliação oscila bastante ao longo do treino: 0,35 a 0,95 de sucesso entre
  checkpoints, com 20 episódios cada. Isso é típico do TD3 sem ajuste de taxa de aprendizado.

**A avaliação usa o código do firmware.** O `evaluate.py` compila o `checkpoint.h` contra o fork
(`tools/policy_lib.cpp`, carregado por `ctypes`) em vez de usar o `rltools.load_checkpoint`.
A interface de inferência do pip 2.2.1 (`rltools/interface/inference/inference.cpp`) chama
`rlt::evaluate` sem `Mode<Evaluation>`. Com isso, a `td3_sampling` soma ruído N(0; 0,1²) à
ação: a política avaliada por ela vira estocástica e cai para ~72% de sucesso.

## Limitações e o que medir no robô

- Altura do CG, inércia do corpo, inércia do rotor e atrito da caixa são estimativas. Eles estão
  randomizados, mas medir reduz a faixa e melhora a política. Para isso, servem um teste de
  pêndulo com o robô de cabeça para baixo (CG e $I_b$) e uma rampa de PWM com a roda no ar (zona
  morta e $\omega_{nl}$).
- O firmware de fábrica soma +1300 de compensação de zona morta, ou seja, 45% do PWM. Isso indica
  um atrito seco maior que o nominal daqui. Com essa compensação, o controlador da Yahboom
  funciona na simulação. Sem ela, não funciona.
- O modelo é 2D: não há yaw nem diferença entre as rodas.
- O contato roda–chão não desliza e o chão é plano.
- Não há saturação de corrente do driver além do limite de torque de stall, nem dinâmica
  elétrica.
- Os parâmetros vêm do firmware do *STM32 Balance Car V2.0* da Yahboom (mesma placa F103 e
  mesmos motores). O firmware próprio do MicroROS não foi inspecionado.

## Fontes dos parâmetros

- Ficha técnica do produto (category.yahboom.net, snapshot do Wayback de 2026-02-13): massa,
  dimensões, motor, bateria.
- [YahboomTechnology/520-DC-Motor](https://github.com/YahboomTechnology/520-DC-Motor),
  "Motor parameters.doc" (MD520Z30_12V): 1:30, 333 rpm, stall 4,8 kg·cm / 3 A, encoder de 11
  linhas.
- Firmware do STM32 Balance Car V2.0, via
  [icuic/rl_balancing_car](https://github.com/icuic/rl_balancing_car), `firmware/yahboom_original`.
  Daí vêm a roda de 67 mm, a malha de 5 ms na interrupção do MPU6050, o Kalman, o PWM
  2880/2600/+1300, o corte em ±40°, o corte da bateria em 9,6 V e os ganhos PID.
- ArduPilot, [`Yahboom-balancebot.param`](https://github.com/ArduPilot/ardupilot/blob/master/Tools/Frame_params/Yahboom-balancebot.param):
  `WENC_CPR 1320`, raio de 0,034 m.
