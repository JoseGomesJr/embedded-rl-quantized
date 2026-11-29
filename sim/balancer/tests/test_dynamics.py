import math
import os
import sys
from dataclasses import replace

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from balancer import NOMINAL, InitRanges, make  # noqa: E402
from balancer.dynamics import derivatives, linearize, rk4_step  # noqa: E402
from balancer.sensors import Encoder  # noqa: E402

FRICTIONLESS = replace(NOMINAL, coulomb=0.0, viscous=0.0, theta_rest=math.inf)  # sem atrito e sem hastes
NO_STRUTS = replace(NOMINAL, theta_rest=math.inf)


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


@pytest.mark.parametrize("side", [1.0, -1.0])
def test_rests_on_strut(side):
    """Apoiado na haste (frente ou trás) com o motor parado, o robô fica parado: θ ≈ θ_rest, x ≈ 0."""
    s = (0.0, 0.0, side * NOMINAL.theta_rest, 0.0)
    for _ in range(2000):
        s = rk4_step(s, 0.0, 0.0, NOMINAL, 1e-3)
    assert abs(s[2] - side * NOMINAL.theta_rest) < math.radians(0.3)
    assert abs(s[0]) < 1e-3 and abs(s[1]) < 1e-3 and abs(s[3]) < 1e-3


def test_struts_do_not_act_below_theta_rest():
    rng = np.random.default_rng(0)
    for _ in range(200):
        s = (rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(-0.99, 0.99) * NOMINAL.theta_rest, rng.uniform(-5, 5))
        v = rng.uniform(-11, 11)
        assert derivatives(s, v, 0.0, NOMINAL) == derivatives(s, v, 0.0, NO_STRUTS)


@pytest.mark.parametrize("side", [1.0, -1.0])
def test_full_pwm_stands_up_from_strut(side):
    """Como no firmware de fábrica: apoiado na haste, o PWM a pleno para o lado da inclinação leva o corpo à vertical."""
    vmax = NOMINAL.pwm_limit * NOMINAL.v_bat
    s = (0.0, 0.0, side * NOMINAL.theta_rest, 0.0)
    for _ in range(2000):
        s = rk4_step(s, side * vmax, 0.0, NOMINAL, 1e-3)
        if abs(s[2]) < math.radians(5):
            break
    assert abs(s[2]) < math.radians(5)


def test_reset_rests_on_strut_both_sides():
    env = make(init=InitRanges(p_strut=1.0))
    sides = set()
    for seed in range(20):
        env.reset(seed=seed)
        x, xd, th, thd = env.unwrapped.s
        assert abs(th) == env.unwrapped.p.theta_rest and xd == 0.0 and thd == 0.0
        sides.add(th > 0)
    assert sides == {True, False}


def test_lying_on_strut_terminates_after_standup_window():
    from balancer.env import STANDUP_STEPS
    env = make(disturbances=False, init=InitRanges(p_strut=1.0))
    env.reset(seed=0)
    for t in range(1, STANDUP_STEPS + 2):
        _, r, term, _, _ = env.step(np.array([0.0], np.float32))
        assert r < 0  # sem bônus de sobrevivência na haste
        if term:
            break
    assert term and t == STANDUP_STEPS + 1


def test_chatter_costs_more_than_constant_action():
    def total_reward(actions):
        env = make(randomize=False, disturbances=False)
        env.reset(seed=0, options={"state": (0.0, 0.0, 0.0, 0.0)})
        return sum(env.step(np.array([a], np.float32))[1] for a in actions)
    assert total_reward([0.3, -0.3] * 5) < total_reward([0.0] * 10) - 0.5


def test_reset_mixes_strut_and_upright_starts():
    env = make()
    on_strut = []
    for seed in range(40):
        env.reset(seed=seed)
        on_strut.append(abs(env.unwrapped.s[2]) == env.unwrapped.p.theta_rest)
    assert any(on_strut) and not all(on_strut)


def test_yahboom_stands_up_from_strut():
    """O firmware de fábrica levanta o robô a partir da base: é o que fixa θ_rest ≈ 30° no modelo."""
    from balancer.baselines import YahboomController
    env = make(randomize=False, disturbances=False, init=InitRanges(p_strut=1.0))
    ctrl = YahboomController()
    for seed in (0, 1):  # um de cada lado
        obs, _ = env.reset(seed=seed)
        ctrl.reset()
        for t in range(1000):
            obs, _, term, trunc, _ = env.step(ctrl(obs))
            if term or trunc:
                break
        assert not term and abs(env.unwrapped.s[2]) < math.radians(5)
