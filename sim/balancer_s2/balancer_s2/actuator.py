"""Atuador: ponte H (AT8236, PWM 25 kHz) + dois motores 520 com redução 1:30, um PWM por roda.

Cadeia, a cada período de controle e para cada roda (como Set_Pwm(Motor_Left, Motor_Right) no firmware):
  a_t ∈ [-1, 1]  --(atraso de k períodos)-->  duty = a·pwm_limit  -->  V = duty·V_bat

Torque no eixo de UMA roda, com a reta torque×velocidade do datasheet (indutância desprezada:
L/R ~ 1 ms ≪ 5 ms da malha), escalada pelo ganho do motor (motores nunca são iguais):
  τ_m = g·τ_stall · (V/V_nom − ω_rel/ω_nl),  saturado em ±g·τ_stall·V_bat/V_nom
mais atrito da caixa de redução:
  τ_f = −b·ω_rel − τ_c·tanh(ω_rel/ε)
O atrito de Coulomb τ_c produz a zona morta: com duty < τ_c/τ_stall·V_nom/V_bat a roda não sai do lugar.
"""

import math
from collections import deque

from .params import Params

COULOMB_EPS = 0.3  # rad/s; suavização do sinal do atrito seco (estável com RK4 a 1 ms)


def motor_torque(v_motor: float, omega_rel: float, gain: float, coulomb: float, p: Params) -> float:
    """Torque entre UMA roda e o corpo, em N m."""
    tau_stall = gain * p.tau_stall
    tau_max = tau_stall * p.v_bat / p.v_nom
    tau_m = tau_stall * (v_motor / p.v_nom - omega_rel / p.omega_nl)
    tau_m = max(-tau_max, min(tau_max, tau_m))
    tau_f = -p.viscous * omega_rel - coulomb * math.tanh(omega_rel / COULOMB_EPS)
    return tau_m + tau_f  # mesma ordem de operações do modelo 2D (o teste de equivalência compara bit a bit)


class Actuator:
    """Converte a ação normalizada (a_L, a_R) em tensão por motor, com atraso de transporte."""

    def __init__(self, p: Params):
        self.p = p
        self.reset()

    def reset(self):
        k = self.p.action_delay
        self.queue = deque([(0.0, 0.0)] * k, maxlen=k + 1)

    def apply(self, action) -> tuple:
        """Recebe (a_L, a_R) e devolve (v_L, v_R), as tensões que valem durante este período."""
        a = tuple(max(-1.0, min(1.0, float(v))) for v in action)
        self.queue.append(a)
        k = self.p.pwm_limit * self.p.v_bat
        aL, aR = self.queue.popleft()
        return aL * k, aR * k
