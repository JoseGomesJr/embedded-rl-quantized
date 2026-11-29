"""Planta: pêndulo invertido sobre duas rodas (TWIP), pitch + guinada, um torque por roda.

Coordenadas generalizadas q = (x, θ, ψ):
  x  posição do ponto médio do eixo (m), positivo para a frente
  θ  pitch do corpo a partir da vertical (rad), positivo inclinado para a frente
  ψ  guinada (rad), positivo girando para a esquerda (anti-horário visto de cima)
Rodas a ±d/2 do centro: x_L = x − (d/2)ψ, x_R = x + (d/2)ψ (rolando sem deslizar).

Energia cinética = a do modelo 2D (sim/balancer/balancer/dynamics.py) mais
  ½ J_ψ(θ) ψ̇²,  J_ψ = I_z + M l² sin²θ + (m_w + I_w/r² + J_m/r²)·d²/4
(rodas e rotores a ±d/2; o CG do corpo fica a l·sinθ do eixo vertical quando inclinado).

Lagrange, com os torques τ_L, τ_R (motor + atritos, cada um entre a sua roda e o corpo),
τ = τ_L + τ_R, Δτ = τ_R − τ_L, e uma força horizontal F no CG:

  [M11 M12] [ẍ]   [ M l sinθ θ̇² + τ/r + F                        ]
  [M12 M22] [θ̈] = [ M g l sinθ − τ + F l cosθ + M l² sinθcosθ ψ̇² ]

  J_ψ ψ̈ = (d/2r)·Δτ − 2 M l² sinθ cosθ θ̇ ψ̇

Com τ_L = τ_R e ψ̇ = 0, as duas primeiras linhas são exatamente as do modelo 2D.

ponytail: sem arrasto lateral dos pneus (giro no lugar) e sem efeito das hastes na guinada;
acrescentar se a guinada medida no robô real amortecer mais que a do modelo.

Tudo em `math` escalar: para 6 estados, é bem mais rápido que numpy.
"""

import math

from .params import Params, G
from .actuator import motor_torque

STRUT_EPS = 0.02  # m/s; suavização do sinal do atrito haste-chão (estável com RK4 a 1 ms)


def derivatives(s, v_motor, force, p: Params):
    """Retorna (ẋ, ẍ, θ̇, θ̈, ψ̇, ψ̈) para o estado s = (x, ẋ, θ, θ̇, ψ, ψ̇).

    v_motor: (v_L, v_R), tensão aplicada em cada motor (V), já depois da ponte H.
    force:   força horizontal externa no CG do corpo (N).
    """
    x, xd, th, thd, psi, psid = s
    v_l, v_r = v_motor
    M = p.M
    l = p.l
    r = p.r
    Jm = p.J_m
    c = math.cos(th)
    sn = math.sin(th)

    half = 0.5 * p.d * psid
    tau_l = motor_torque(v_l, (xd - half) / r - thd, p.motor_gain_l, p.coulomb_l, p)
    tau_r = motor_torque(v_r, (xd + half) / r - thd, p.motor_gain_r, p.coulomb_r, p)
    tau = tau_l + tau_r

    m11 = M + p.m_wheels + p.I_w / (r * r) + Jm / (r * r)
    m12 = M * l * c - Jm / r
    m22 = p.I_b + M * l * l + Jm
    b1 = M * l * sn * thd * thd + tau / r + force
    b2 = M * G * l * sn - tau + force * l * c + M * l * l * sn * c * psid * psid

    # Hastes de apoio (igual ao modelo 2D): ponta a r/sin(θ_rest) do eixo, contato por penalidade
    # quando |θ| > θ_rest, atrito haste-chão na ponta (v_ponta = ẋ − r·θ̇).
    pen = abs(th) - p.theta_rest
    if pen > 0.0:
        sg = 1.0 if th > 0.0 else -1.0
        t_c = p.strut_k * pen + p.strut_c * thd * sg
        if t_c > 0.0:
            b2 -= sg * t_c
            f = -p.strut_mu * (t_c * math.tan(p.theta_rest) / r) * math.tanh((xd - r * thd) / STRUT_EPS)
            b1 += f
            b2 -= r * f

    det = m11 * m22 - m12 * m12
    xdd = (m22 * b1 - m12 * b2) / det
    thdd = (m11 * b2 - m12 * b1) / det

    j_psi = p.I_z + M * l * l * sn * sn + (p.m_wheels + (p.I_w + Jm) / (r * r)) * p.d * p.d / 4.0
    psidd = (p.d / (2.0 * r) * (tau_r - tau_l) - 2.0 * M * l * l * sn * c * thd * psid) / j_psi
    return xd, xdd, thd, thdd, psid, psidd


def _axpy(s, k, h):
    return tuple(a + h * b for a, b in zip(s, k))


def rk4_step(s, v_motor, force, p: Params, dt: float):
    """Um passo RK4 com entrada constante (ZOH: o PWM só muda a cada período de controle)."""
    k1 = derivatives(s, v_motor, force, p)
    k2 = derivatives(_axpy(s, k1, 0.5 * dt), v_motor, force, p)
    k3 = derivatives(_axpy(s, k2, 0.5 * dt), v_motor, force, p)
    k4 = derivatives(_axpy(s, k3, dt), v_motor, force, p)
    w = dt / 6.0
    return tuple(a + w * (b1 + 2 * b2 + 2 * b3 + b4) for a, b1, b2, b3, b4 in zip(s, k1, k2, k3, k4))


def linearize(p: Params, eps: float = 1e-6):
    """Jacobianos (A 6×6, B 6×2) em torno de s = 0, u = 0, por diferenças centrais.

    Entrada u = (v_L, v_R), tensão por motor (V). O atrito de Coulomb é suavizado com tanh, então o
    jacobiano existe; no ponto de operação ele aparece como um amortecimento extra.
    """
    import numpy as np

    f = lambda s, u: np.array(derivatives(s, u, 0.0, p))
    s0, u0 = np.zeros(6), np.zeros(2)
    A = np.column_stack([(f(s0 + e, u0) - f(s0 - e, u0)) / (2 * eps) for e in np.eye(6) * eps])
    B = np.column_stack([(f(s0, u0 + e) - f(s0, u0 - e)) / (2 * eps) for e in np.eye(2) * eps])
    return A, B
