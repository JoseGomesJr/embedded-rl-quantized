import math
import os
import sys
from dataclasses import replace

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from balancer import NOMINAL, make  # noqa: E402
from balancer.dynamics import derivatives, linearize, rk4_step  # noqa: E402
from balancer.sensors import Encoder  # noqa: E402

FRICTIONLESS = replace(NOMINAL, coulomb=0.0, viscous=0.0)


def test_upright_is_equilibrium():
    assert np.allclose(derivatives((0.0, 0.0, 0.0, 0.0), 0.0, 0.0, NOMINAL), 0.0)


def test_falls_forward_when_leaning_forward():
    s = (0.0, 0.0, 0.02, 0.0)
    for _ in range(200):
        s = rk4_step(s, 0.0, 0.0, NOMINAL, 1e-3)
    assert s[2] > 0.02 and s[3] > 0


def test_one_unstable_pole():
    A, _ = linearize(NOMINAL)
    eig = np.linalg.eigvals(A)
    assert sum(e.real > 1e-6 for e in eig) == 1


def test_energy_conserved_without_motor_and_friction():
    """Sem torque no eixo e sem atrito, a energia mecânica se conserva (com motor desligado,
    o termo de back-EMF ainda age; por isso zeramos o τ_stall também)."""
    p = replace(FRICTIONLESS, tau_stall=0.0)

    def energy(s):
        x, xd, th, thd = s
        M, l, r, Jm = p.M, p.l, p.r, p.J_m
        T = (0.5 * (p.m_wheels + p.I_w / r ** 2) * xd ** 2
             + 0.5 * M * ((xd + l * math.cos(th) * thd) ** 2 + (l * math.sin(th) * thd) ** 2)
             + 0.5 * p.I_b * thd ** 2 + 0.5 * Jm * (xd / r - thd) ** 2)
        V = M * 9.81 * l * math.cos(th)
        return T + V

    s = (0.0, 0.1, 0.3, -0.5)
    e0 = energy(s)
    for _ in range(1000):
        s = rk4_step(s, 0.0, 0.0, p, 1e-3)
    assert abs(energy(s) - e0) < 1e-6 * max(1.0, abs(e0))


def test_positive_voltage_drives_forward():
    _, xdd, _, thdd = derivatives((0.0, 0.0, 0.0, 0.0), 6.0, 0.0, NOMINAL)
    assert xdd > 0 and thdd < 0   # roda acelera para a frente, corpo tomba para trás


def test_encoder_counts_relative_rotation():
    enc = Encoder(NOMINAL)
    enc.reset((0.0, 0.0, 0.0, 0.0))
    one_turn = 2 * math.pi * NOMINAL.r
    count, _ = enc.read((one_turn, 0.0, 0.0, 0.0))
    assert count == NOMINAL.enc_cpr
    count, _ = enc.read((0.0, 0.0, 2 * math.pi, 0.0))   # corpo gira, roda parada no chão
    assert count == -NOMINAL.enc_cpr


def test_same_seed_same_trajectory():
    def rollout():
        env = make()
        obs, _ = env.reset(seed=123)
        out = [obs]
        for _ in range(100):
            obs, *_ = env.step(np.array([0.3], np.float32))
            out.append(obs)
        return np.array(out)
    assert np.array_equal(rollout(), rollout())


def test_observation_contract():
    env = make()
    obs, _ = env.reset(seed=0)
    assert obs.dtype == np.float32 and obs.shape == env.observation_space.shape
    assert env.spec.max_episode_steps == 1000
    obs, r, term, trunc, info = env.step(np.array([0.5], np.float32))
    assert obs[4] == pytest.approx(0.5)  # a_{t-1}
