import math
import os
import sys
from dataclasses import replace

import numpy as np
import pytest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "balancer"))  # o modelo 2D, para o teste de equivalência

from balancer_s2 import NOMINAL, InitRanges, make  # noqa: E402
from balancer_s2.dynamics import derivatives, linearize, rk4_step  # noqa: E402
from balancer_s2.sensors import Encoder  # noqa: E402

FRICTIONLESS = replace(NOMINAL, coulomb_l=0.0, coulomb_r=0.0, viscous=0.0, theta_rest=math.inf)
NO_STRUTS = replace(NOMINAL, theta_rest=math.inf)
ASYMMETRIC = replace(NOMINAL, motor_gain_l=0.9, motor_gain_r=1.1)
Z = (0.0, 0.0)


def test_upright_is_equilibrium():
    assert np.allclose(derivatives((0.0,) * 6, Z, 0.0, NOMINAL), 0.0)


def test_falls_forward_when_leaning_forward():
    s = (0.0, 0.0, 0.02, 0.0, 0.0, 0.0)
    for _ in range(200):
        s = rk4_step(s, Z, 0.0, NOMINAL, 1e-3)
    assert s[2] > 0.02 and s[3] > 0


def test_one_unstable_pole():
    A, B = linearize(NOMINAL)
    assert A.shape == (6, 6) and B.shape == (6, 2)
    assert sum(e.real > 1e-6 for e in np.linalg.eigvals(A)) == 1


def test_matches_2d_model_with_equal_wheels():
    """a_L = a_R, motores iguais, ψ̇ = 0: (x, θ) é bit a bit o do sim/balancer e ψ fica em 0.
    Passa pelo contato com a haste (partida em θ_rest) e pela zona morta (tensões pequenas)."""
    from balancer.dynamics import rk4_step as rk4_2d
    from balancer.params import NOMINAL as P2D
    p2 = replace(P2D, coulomb=NOMINAL.coulomb_l)
    rng = np.random.default_rng(0)
    for s0 in [(0.0, 0.0, NOMINAL.theta_rest, 0.0), (0.1, 0.2, 0.05, -0.3)]:
        s2, s6 = s0, s0 + (0.0, 0.0)
        for _ in range(300):
            v = float(rng.uniform(-11, 11))
            s2 = rk4_2d(s2, v, 0.3, p2, 1e-3)
            s6 = rk4_step(s6, (v, v), 0.3, NOMINAL, 1e-3)
        assert s6[:4] == s2 and s6[4:] == (0.0, 0.0)


def test_energy_conserved_without_motor_and_friction():
    """Sem torque nos eixos e sem atrito, a energia mecânica se conserva, inclusive com guinada
    (confere os termos de acoplamento θ–ψ)."""
    p = replace(FRICTIONLESS, tau_stall=0.0)

    def energy(s):
        x, xd, th, thd, psi, psid = s
        M, l, r, Jm = p.M, p.l, p.r, p.J_m
        T = (0.5 * (p.m_wheels + p.I_w / r ** 2) * xd ** 2
             + 0.5 * M * ((xd + l * math.cos(th) * thd) ** 2 + (l * math.sin(th) * thd) ** 2)
             + 0.5 * p.I_b * thd ** 2 + 0.5 * Jm * (xd / r - thd) ** 2
             + 0.5 * (p.I_z + M * l ** 2 * math.sin(th) ** 2
                      + (p.m_wheels + (p.I_w + Jm) / r ** 2) * p.d ** 2 / 4) * psid ** 2)
        return T + M * 9.81 * l * math.cos(th)

    s = (0.0, 0.1, 0.3, -0.5, 0.0, 2.0)
    e0 = energy(s)
    for _ in range(1000):
        s = rk4_step(s, Z, 0.0, p, 1e-3)
    assert abs(energy(s) - e0) < 1e-6 * max(1.0, abs(e0))


def test_positive_voltage_drives_forward():
    _, xdd, _, thdd, _, psidd = derivatives((0.0,) * 6, (6.0, 6.0), 0.0, NOMINAL)
    assert xdd > 0 and thdd < 0 and psidd == 0.0  # roda acelera para a frente, corpo tomba para trás


def test_right_wheel_faster_turns_left():
    _, _, _, _, _, psidd = derivatives((0.0,) * 6, (-3.0, 3.0), 0.0, NOMINAL)
    assert psidd > 0  # ψ positivo = anti-horário visto de cima


def test_encoders_count_their_own_wheel():
    left, right = Encoder(NOMINAL, -1.0), Encoder(NOMINAL, 1.0)
    for enc in (left, right):
        enc.reset((0.0,) * 6)
    one_turn = 2 * math.pi * NOMINAL.r
    s = (0.0, 0.0, 0.0, 0.0, one_turn / (NOMINAL.d / 2), 0.0)  # gira no lugar: R anda +1 volta, L −1
    assert right.read(s)[0] == NOMINAL.enc_cpr and left.read(s)[0] == -NOMINAL.enc_cpr
    s = (one_turn, 0.0, 0.0, 0.0, 0.0, 0.0)
    assert right.read(s)[0] == left.read(s)[0] == NOMINAL.enc_cpr


def test_same_seed_same_trajectory():
    def rollout():
        env = make()
        obs, _ = env.reset(seed=123)
        out = [obs]
        for _ in range(100):
            obs, *_ = env.step(np.array([0.3, 0.2], np.float32))
            out.append(obs)
        return np.array(out)
    assert np.array_equal(rollout(), rollout())


def test_observation_contract():
    from balancer_s2 import interface
    env = make()
    obs, _ = env.reset(seed=0)
    assert obs.dtype == np.float32 and obs.shape == env.observation_space.shape == (14,)
    assert env.action_space.shape == (2,)
    assert env.spec.max_episode_steps == 1000
    obs, r, term, trunc, info = env.step(np.array([0.5, -0.25], np.float32))
    assert obs[interface.OBS_NAMES.index("aL_t-1")] == pytest.approx(0.5)
    assert obs[interface.OBS_NAMES.index("aR_t-1")] == pytest.approx(-0.25)


@pytest.mark.parametrize("side", [1.0, -1.0])
def test_rests_on_strut(side):
    """Apoiado na haste (frente ou trás) com o motor parado, o robô fica parado: θ ≈ θ_rest, x ≈ 0."""
    s = (0.0, 0.0, side * NOMINAL.theta_rest, 0.0, 0.0, 0.0)
    for _ in range(2000):
        s = rk4_step(s, Z, 0.0, NOMINAL, 1e-3)
    assert abs(s[2] - side * NOMINAL.theta_rest) < math.radians(0.3)
    assert abs(s[0]) < 1e-3 and abs(s[1]) < 1e-3 and abs(s[3]) < 1e-3


def test_struts_do_not_act_below_theta_rest():
    rng = np.random.default_rng(0)
    for _ in range(200):
        s = (rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(-0.99, 0.99) * NOMINAL.theta_rest,
             rng.uniform(-5, 5), 0.0, rng.uniform(-2, 2))
        v = (rng.uniform(-11, 11), rng.uniform(-11, 11))
        assert derivatives(s, v, 0.0, NOMINAL) == derivatives(s, v, 0.0, NO_STRUTS)


@pytest.mark.parametrize("side", [1.0, -1.0])
def test_full_pwm_stands_up_from_strut(side):
    """Como no firmware de fábrica: apoiado na haste, o PWM a pleno para o lado da inclinação leva o corpo à vertical."""
    vmax = side * NOMINAL.pwm_limit * NOMINAL.v_bat
    s = (0.0, 0.0, side * NOMINAL.theta_rest, 0.0, 0.0, 0.0)
    for _ in range(2000):
        s = rk4_step(s, (vmax, vmax), 0.0, NOMINAL, 1e-3)
        if abs(s[2]) < math.radians(5):
            break
    assert abs(s[2]) < math.radians(5)


def test_reset_rests_on_strut_both_sides():
    env = make(init=InitRanges(p_strut=1.0))
    sides = set()
    for seed in range(20):
        env.reset(seed=seed)
        x, xd, th, thd, psi, psid = env.unwrapped.s
        assert abs(th) == env.unwrapped.p.theta_rest and xd == thd == psi == psid == 0.0
        sides.add(th > 0)
    assert sides == {True, False}


def test_lying_on_strut_terminates_after_standup_window():
    from balancer_s2.env import STANDUP_STEPS
    env = make(disturbances=False, init=InitRanges(p_strut=1.0))
    env.reset(seed=0)
    for t in range(1, STANDUP_STEPS + 2):
        _, r, term, _, _ = env.step(np.zeros(2, np.float32))
        assert r < 0  # sem bônus de sobrevivência na haste
        if term:
            break
    assert term and t == STANDUP_STEPS + 1


def test_chatter_costs_more_than_constant_action():
    def total_reward(actions):
        env = make(randomize=False, disturbances=False)
        env.reset(seed=0, options={"state": (0.0,) * 6})
        return sum(env.step(np.array([a, a], np.float32))[1] for a in actions)
    assert total_reward([0.3, -0.3] * 5) < total_reward([0.0] * 10) - 0.5


def test_spinning_costs_more_than_holding_heading():
    def total_reward(psid):
        env = make(randomize=False, disturbances=False)
        env.reset(seed=0, options={"state": (0.0, 0.0, 0.0, 0.0, 0.0, psid)})
        return sum(env.step(np.zeros(2, np.float32))[1] for _ in range(10))
    assert total_reward(2.0) < total_reward(0.0) - 0.5


def test_reset_mixes_strut_and_upright_starts():
    env = make()
    on_strut = []
    for seed in range(40):
        env.reset(seed=seed)
        on_strut.append(abs(env.unwrapped.s[2]) == env.unwrapped.p.theta_rest)
    assert any(on_strut) and not all(on_strut)


def test_yahboom_stands_up_from_strut():
    """O firmware de fábrica levanta o robô a partir da base: é o que fixa θ_rest ≈ 30° no modelo."""
    from balancer_s2.baselines import YahboomController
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


def test_yahboom_turn_loop_damps_yaw_rate():
    """Turn_PD só tem o termo D (gyro_z): freia a guinada, mas não corrige o rumo. Sem ele, o
    motor com redução já amortece (back-EMF e atrito), e o robô para de girar em ~0,2 s."""
    from balancer_s2.baselines import YahboomController

    def turned(kd):
        env = make(randomize=False, disturbances=False)
        obs, _ = env.reset(seed=0, options={"state": (0.0, 0.0, 0.0, 0.0, 0.0, 2.0)})
        ctrl = YahboomController(turn_kd=kd)
        for _ in range(100):  # 0,5 s
            obs, _, term, _, info = env.step(ctrl(obs))
            assert not term
        return abs(info["psi"])  # quanto girou até parar
    assert turned(0.2) < 0.5 * turned(0.0)


def test_lqr_holds_heading_with_mismatched_motors():
    """Motores desiguais (0,9 × 1,1), partida inclinada: o robô anda e tende a girar; o LQR segura ψ."""
    from balancer_s2.baselines import LqrController
    env = make(randomize=False, disturbances=False, params=ASYMMETRIC)
    obs, _ = env.reset(seed=0, options={"state": (0.0, 0.0, 0.2, 0.0)})
    ctrl = LqrController()
    for _ in range(1000):
        obs, _, term, trunc, info = env.step(ctrl(obs))
        assert not term
        if trunc:
            break
    assert abs(info["psi"]) < math.radians(2.0)
