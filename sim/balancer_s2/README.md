# `BalancerEnv` s2: um PWM por roda, com guinada

Variante do [`sim/balancer`](../balancer/README.md) em que a política comanda **cada roda**, como
o robô real. O firmware Yahboom (`APP/app_control.c`) faz:

```c
Motor_Left  = Balance_Pwm + Velocity_Pwm + Turn_Pwm;
Motor_Right = Balance_Pwm + Velocity_Pwm - Turn_Pwm;   // depois: zona morta, ±2600, Set_Pwm(L, R)
```

Fora o que está listado aqui, o resto é igual ao `sim/balancer`: atuador, Kalman, hastes, partida
mista, terminação, recompensa base, TD3 e ExTrack. Os comandos são os mesmos, rodados de dentro
de `sim/balancer_s2`:

```bash
cd sim/balancer_s2
pytest -q tests
python evaluate.py --controller all
python train_td3.py --seeds-auto 6 --steps 300000 --eval-every 5000 --extrack-checkpoints --name td3_s2
```

A interface do rltools compila com o nome `balancer_s2` (cache em
`/tmp/rltools/build/rltools_td3_balancer_s2`), separada da 1D porque as dimensões mudam.

## O que muda

### Dinâmica: pitch + guinada ([`balancer_s2/dynamics.py`](balancer_s2/dynamics.py))

- **Estado:** (x, ẋ, θ, θ̇, ψ, ψ̇). ψ é positivo girando para a esquerda, e as rodas ficam a ±d/2.
- **Torque:** cada roda tem o seu, τ_L e τ_R, com velocidade relativa (ẋ ∓ (d/2)ψ̇)/r − θ̇.
- **Pitch:** as mesmas equações do 2D com τ = τ_L + τ_R, mais o termo centrífugo M l² sinθ cosθ ψ̇².
- **Guinada:** J_ψ(θ) ψ̈ = (d/2r)(τ_R − τ_L) − 2 M l² sinθ cosθ θ̇ ψ̇, com
  J_ψ = I_z + M l² sin²θ + (m_w + (I_w + J_m)/r²)·d²/4.
- **Equivalência:** com a_L = a_R, motores iguais e ψ̇ = 0, a trajetória (x, θ) é **bit a bit**
  a do modelo 2D (`test_matches_2d_model_with_equal_wheels`).
- **Amortecimento:** a redução 1:30 (back-EMF e atrito) já amortece muito a guinada. Sem
  controle, um giro de 2 rad/s para em cerca de 0,2 s.

### Parâmetros novos ([`balancer_s2/params.py`](balancer_s2/params.py))

| Parâmetro | Nominal | Randomização | Nota |
|---|---|---|---|
| `d`, bitola | 0,17 m | — | E: **medir no robô** |
| `I_z` | 2,3e-3 kg m² | ×0,7–1,3 | E: caixa de 0,16 × 0,06 m |
| `motor_gain_l`, `motor_gain_r` | 1,0 | 0,9–1,1, cada um | motores desiguais: o que faz o robô girar |
| `coulomb_l`, `coulomb_r` | 0,05 N m | 0,01–0,10, cada um | substituem o `coulomb` único |
| `gyro_z_bias` | 0 | ±0,02 rad/s | bias do gyro de guinada |

### Ação e observação ([`balancer_s2/interface.py`](balancer_s2/interface.py))

**Ação** = `[a_L, a_R]` ∈ [−1, 1]². No firmware, `Motor_Left = a_L·2600` e `Motor_Right = a_R·2600`.

**Observação** (14 entradas):

| Índice | Nome | Grandeza | Escala |
|---|---|---|---|
| 0 | `theta_hat` | pitch do Kalman | 0,7 rad |
| 1 | `gyro` | θ̇ do gyro | 5 rad/s |
| 2 | `vel_enc` | velocidade média das duas rodas (encoder) | 1 m/s |
| 3 | `pos_enc` | posição média das duas rodas | 1 m |
| 4 | `gyro_z` | ψ̇ do gyro (`Gyro_Turn` no firmware) | 5 rad/s |
| 5 | `pos_diff` | (pos_R − pos_L)/2 = (d/2)·ψ: o rumo, sem precisar conhecer d | 0,1 m (≈ 67°) |
| 6–9 | `aL_t-1..4` | ações passadas, roda esquerda | 1 |
| 10–13 | `aR_t-1..4` | ações passadas, roda direita | 1 |

### Recompensa

Os termos `action`, `action_rate` e `action_jerk` somam as duas rodas. Entram dois termos novos:

$$-\,w_\psi\,\psi^2 - w_{\dot\psi}\,\dot\psi^2, \qquad w_\psi = 1{,}0,\; w_{\dot\psi} = 0{,}05$$

$w_\psi$ tem o mesmo peso de θ. Num primeiro smoke, com $w_\psi = 0{,}1$ e `pos_diff` na escala de 1 m,
a política equilibrava (0,89) mas mantinha um diferencial constante entre as rodas e o rumo
derivava 50–150°. Com o peso e a escala atuais, o desvio caiu para 10–13° nas mesmas seeds
(2 seeds × 100 mil passos: sucesso 0,91 e 0,81).

**Partida:** ψ = 0. Perto da vertical, ψ̇ ~ U(±0,5 rad/s); na haste, ψ̇ = 0.

### Baselines ([`balancer_s2/baselines.py`](balancer_s2/baselines.py))

**Yahboom:** ganha o `Turn_PD`, `turn = Turn_Kd/100 · gyro_z_LSB`.
- O padrão é `Turn_Kd = 20`, o ganho do firmware no modo Normal andando reto. Parado, o firmware
  usa `myTurn_Kd = 0` e não controla a guinada.
- O termo só tem a parte D: freia a guinada, mas não corrige o rumo.
- Com a zona morta de 1300 aplicada roda a roda, perto de PWM zero ele gera pequenos chutes
  diferenciais.

**LQR:** 6 estados e 2 entradas. Reconstrói ψ ≈ 2·`pos_diff`/d e ψ̇ ≈ `gyro_z`.

Avaliação, 100 episódios randomizados (seeds 10000+):

| Controlador | Sucesso | Retorno | \|ψ\| final | rms ψ̇ |
|---|---|---|---|---|
| LQR | 0,88 | 844,5 | 1,8° | 0,10 rad/s |
| Yahboom | 0,73 | 380,2 | 4,9° | 0,22 rad/s |
| Yahboom sem `Turn_PD` | 0,73 | — | 7,5° | — |

Com 300 episódios, o 1D e o s2 (com motores iguais) ficam dentro do ruído um do outro:

| Controlador | 1D | s2 |
|---|---|---|
| LQR | 0,87 | 0,88 |
| Yahboom | 0,74 | 0,79 |

A guinada não piora o equilíbrio.

## Limitações (além das do 1D)

- **Pneus:** sem arrasto lateral nem deslizamento. O giro no lugar só é amortecido pelos motores.
- **Hastes:** sem efeito na guinada.
- **IMU:** ignora a aceleração centrípeta.
- **Inércia do corpo:** I_z é constante (sem tensor completo).
- **Valores estimados:** `d`, `I_z` e a assimetria real dos motores precisam ser medidos.
- **Quantização:** o pipeline de quantização (`quantizacao/ptq`) ainda assume a política 1D.
