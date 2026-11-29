"""Controladores de referência. Os dois só usam a OBSERVAÇÃO, como a política.

LqrController
  LQR de tempo discreto (5 ms) sobre a linearização do modelo NOMINAL sem atrito de Coulomb,
  6 estados (x, ẋ, θ, θ̇, ψ, ψ̇) e 2 entradas (a_L, a_R).
  O estado é reconstruído a partir dos sensores: o encoder mede rotação relativa roda–corpo,
  então x ≈ pos_enc + r·θ̂, ẋ ≈ vel_enc + r·gyro, ψ ≈ 2·pos_diff/d e ψ̇ ≈ gyro_z.

YahboomController
  O controlador de fábrica do firmware Yahboom (STM32 Balance Car V2.0, app_control.c), com os
  ganhos de pid_control.c, nas unidades dele (graus, LSB do gyro, contagens por 5 ms, PWM 0–2880):
    bal = 96·θ_deg + 0,75·gyro_LSB                       (16,4 LSB por °/s)
    e   = filtro passa-baixa(0,84/0,16) de (encL + encR)
    I   = clamp(I + e, ±8000)
    vel = 60·e + 0,3·I
    turn = Turn_Kd/100 · gyro_z_LSB                      (Turn_PD com Turn_Target = 0)
    pwm_L = bal + vel + turn,  pwm_R = bal + vel − turn  (+ zona morta), saturados em ±2600
  Os termos são somados em paralelo, não em cascata. A ação equivalente é a = pwm/2600, por roda.
  Turn_Kd = 20 é o ganho do firmware no modo Normal andando reto (enRUN/enBACK); parado, ele usa
  myTurn_Kd = 0 e não segura o rumo. Aqui o padrão é 20, para o baseline manter o rumo.
  Sinal: gyro_z > 0 (girando para a esquerda) acelera a roda esquerda, o que gira para a direita.
"""

import math

import numpy as np
from dataclasses import replace

from . import interface
from .dynamics import linearize
from .params import NOMINAL, Params


def _dlqr(A, B, Q, R, iters=5000):
    P = Q.copy()
    for _ in range(iters):
        K = np.linalg.solve(R + B.T @ P @ B, B.T @ P @ A)
        P_new = Q + A.T @ P @ (A - B @ K)
        if np.max(np.abs(P_new - P)) < 1e-10:
            P = P_new
            break
        P = P_new
    return np.linalg.solve(R + B.T @ P @ B, B.T @ P @ A)


class LqrController:
    def __init__(self, p: Params = NOMINAL, q=(20.0, 1.0, 100.0, 1.0, 10.0, 1.0), r=1.0):
        p_lin = replace(p, coulomb_l=0.0, coulomb_r=0.0)
        A, B = linearize(p_lin)
        # discretização ZOH exata via exponencial da matriz aumentada
        from scipy.linalg import expm
        n, m = B.shape
        Maug = np.zeros((n + m, n + m))
        Maug[:n, :n] = A
        Maug[:n, n:] = B
        E = expm(Maug * p.dt_ctrl)
        Ad, Bd = E[:n, :n], E[:n, n:]
        # u em unidades de ação normalizada: V = a·pwm_limit·V_bat
        Bd = Bd * p.pwm_limit * p.v_bat
        self.K = _dlqr(Ad, Bd, np.diag(q), r * np.eye(2))
        self.r, self.d = p.r, p.d

    def reset(self):
        pass

    def __call__(self, obs):
        o = np.asarray(obs, dtype=np.float64) * interface.SCALES
        theta, gyro, vel_enc, pos_enc, gyro_z, pos_diff = o[:6]
        s = np.array([pos_enc + self.r * theta, vel_enc + self.r * gyro, theta, gyro,
                      2.0 * pos_diff / self.d, gyro_z])
        return np.clip(-(self.K @ s), -1.0, 1.0).astype(np.float32)


class YahboomController:
    PWM_MAX = 2600.0
    GYRO_LSB_PER_DPS = 16.4

    def __init__(self, balance_kp=96.0, balance_kd=0.75, velocity_kp=60.0, velocity_ki=0.3,
                 turn_kd=0.20, deadband=1300.0, p: Params = NOMINAL):
        self.bkp, self.bkd = balance_kp, balance_kd
        self.tkd = turn_kd
        self.vkp, self.vki = velocity_kp, velocity_ki
        self.deadband = deadband
        self.m_per_count = 2.0 * math.pi * p.r / p.enc_cpr
        self.dt = p.dt_ctrl
        self.reset()

    def reset(self):
        self.e = 0.0
        self.I = 0.0

    def __call__(self, obs):
        o = np.asarray(obs, dtype=np.float64) * interface.SCALES
        theta, gyro, vel_enc, gyro_z = o[0], o[1], o[2], o[4]
        theta_deg = math.degrees(theta)
        gyro_lsb = math.degrees(gyro) * self.GYRO_LSB_PER_DPS
        enc_sum = 2.0 * vel_enc * self.dt / self.m_per_count  # encL + encR, contagens por 5 ms

        bal = self.bkp * theta_deg + self.bkd * gyro_lsb
        self.e = 0.84 * self.e + 0.16 * enc_sum
        self.I = max(-8000.0, min(8000.0, self.I + self.e))
        vel = self.vkp * self.e + self.vki * self.I

        turn = self.tkd * math.degrees(gyro_z) * self.GYRO_LSB_PER_DPS
        out = []
        for pwm in (bal + vel + turn, bal + vel - turn):
            if pwm > 0:
                pwm += self.deadband
            elif pwm < 0:
                pwm -= self.deadband
            out.append(max(-self.PWM_MAX, min(self.PWM_MAX, pwm)) / self.PWM_MAX)
        return np.array(out, dtype=np.float32)
