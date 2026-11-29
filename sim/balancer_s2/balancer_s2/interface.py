"""Contrato política ↔ planta: o que a política vê e o que ela comanda.

Este arquivo é a ESPECIFICAÇÃO que o firmware terá de reproduzir em C: as mesmas grandezas,
nas mesmas unidades, divididas pelas mesmas escalas, na mesma ordem. Na fase de RL online
(arquitetura híbrida), as transições que a placa envia ao host também seguem este formato.

Nada aqui usa o estado verdadeiro: só leituras de sensor e ações passadas.
"""

import math
from collections import deque

import numpy as np

# ---- formato da observação (índice: grandeza, unidade, escala) ------------------------
THETA_SCALE = 0.7      # rad      (≈ 40°, o corte de segurança)
GYRO_SCALE = 5.0       # rad/s    (pitch e guinada)
VEL_SCALE = 1.0        # m/s      (velocidade máxima do robô ≈ 1,05 m/s)
POS_SCALE = 1.0        # m
POS_DIFF_SCALE = 0.1   # m      ((d/2)·ψ: 0,1 m ≈ 67° de rumo com d = 0,17 m)
ACTION_HISTORY = 4     # ações passadas na observação (cobre o atraso de até 1 período e a inércia)

# vel_enc, pos_enc: média das duas rodas (o firmware usa encL + encR no Velocity_PI)
# pos_diff = (pos_R − pos_L)/2 = (d/2)·ψ: o rumo, sem precisar conhecer a bitola d
OBS_NAMES = (
    ["theta_hat", "gyro", "vel_enc", "pos_enc", "gyro_z", "pos_diff"]
    + [f"aL_t-{i}" for i in range(1, ACTION_HISTORY + 1)]
    + [f"aR_t-{i}" for i in range(1, ACTION_HISTORY + 1)]
)
OBS_DIM = len(OBS_NAMES)
ACTION_DIM = 2         # (a_L, a_R): Motor_Left = a_L·2600, Motor_Right = a_R·2600

SCALES = np.array([THETA_SCALE, GYRO_SCALE, VEL_SCALE, POS_SCALE, GYRO_SCALE, POS_DIFF_SCALE]
                  + [1.0] * (2 * ACTION_HISTORY), dtype=np.float32)


class ObservationBuilder:
    """Monta o vetor de observação a partir das leituras do período de controle."""

    def __init__(self, wheel_radius: float, enc_cpr: int, dt_ctrl: float):
        self.m_per_count = 2.0 * math.pi * wheel_radius / enc_cpr
        self.dt = dt_ctrl
        self.reset()

    def reset(self):
        self.hist_l = deque([0.0] * ACTION_HISTORY, maxlen=ACTION_HISTORY)
        self.hist_r = deque([0.0] * ACTION_HISTORY, maxlen=ACTION_HISTORY)

    def push_action(self, a):
        self.hist_l.appendleft(float(a[0]))
        self.hist_r.appendleft(float(a[1]))

    def build(self, theta_hat: float, gyro: float, gyro_z: float, counts, deltas) -> np.ndarray:
        """counts, deltas: (esquerda, direita), em contagens do encoder."""
        k = self.m_per_count
        raw = [
            theta_hat,
            gyro,
            0.5 * (deltas[0] + deltas[1]) * k / self.dt,   # m/s, quantizado em ~0,016 m/s
            0.5 * (counts[0] + counts[1]) * k,             # m
            gyro_z,
            0.5 * (counts[1] - counts[0]) * k,             # m
            *self.hist_l,
            *self.hist_r,
        ]
        return (np.asarray(raw, dtype=np.float32) / SCALES).astype(np.float32)


def describe() -> dict:
    """Metadados gravados junto do checkpoint (config.json)."""
    return {
        "obs_names": OBS_NAMES,
        "obs_scales": SCALES.tolist(),
        "action": "duty normalizado em [-1, 1] por roda: [a_L, a_R]; Motor_Left = a_L*2600, "
                  "Motor_Right = a_R*2600 (ARR 2880)",
    }
