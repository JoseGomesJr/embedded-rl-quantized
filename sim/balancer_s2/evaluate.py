"""Avalia um controlador em N episódios do BalancerEnv (s2: guinada, um PWM por roda) e imprime as métricas.

  python evaluate.py --controller lqr
  python evaluate.py --controller yahboom --deadband 0
  python evaluate.py --controller td3 --checkpoint out/<run>/checkpoint.h --plot
  python evaluate.py --controller all --checkpoint out/<run>/checkpoint.h

Métricas por controlador (média sobre os episódios):
  sucesso    fração de episódios que chegam ao fim (1000 passos) sem cair nem sair de |x| < 1 m
  retorno    soma das recompensas
  rms θ      raiz da média de θ² (graus), sobre o estado verdadeiro
  |x| final  distância da origem no último passo (m)
  |a| médio  esforço médio (média das duas rodas)
  |Δa| médio tremor do PWM (média das duas rodas)
  |ψ| final  desvio do rumo no último passo (graus)
  rms ψ̇      raiz da média de ψ̇² (rad/s)
"""

import argparse
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from balancer_s2 import make  # noqa: E402
from balancer_s2.baselines import LqrController, YahboomController  # noqa: E402


HERE = os.path.dirname(os.path.abspath(__file__))
FORK_INCLUDE = os.environ.get(
    "RLTOOLS_INCLUDE", os.path.normpath(os.path.join(HERE, "..", "..", "rl-tools", "include")))


class CheckpointPolicy:
    """Política TD3 de um checkpoint.h, compilada contra o FORK do RLtools (o código do firmware).

    Não usa rltools.load_checkpoint: a inferência do pip 2.2.1 avalia a td3_sampling fora do
    Mode<Evaluation> e soma ruído N(0, 0,1²) à ação (ver tools/policy_lib.cpp).
    arm_opt=True usa o kernel denso do firmware (devices::arm::OPT) compilado para x86-64.
    define: o "define" do artefato.json (ex.: POLICY_W8A32), passado como -D (contrato §7).
    """

    def __init__(self, path, arm_opt=False, define=None):
        import ctypes
        import hashlib
        import subprocess
        run_dir = os.path.dirname(os.path.abspath(path))
        lib = os.path.join(HERE, "tools", "policy_lib.cpp")
        # O .so é reaproveitado pelo nome: o hash cobre o checkpoint e o código que o compila
        # (policy_lib.cpp e o kernel W8A32), senão um kernel editado reusaria um .so velho.
        h = hashlib.sha1()
        for src in (path, lib, os.path.join(FORK_INCLUDE, "rl_tools/nn/layers/dense/operations_w8a32.h")):
            if os.path.exists(src):
                with open(src, "rb") as f:
                    h.update(f.read())
        tag = ("_arm" if arm_opt else "") + (f"_{define}" if define else "")
        so = os.path.join(run_dir, f"policy_{h.hexdigest()[:12]}{tag}.so")
        if not os.path.exists(so):
            cmd = ["g++", "-std=c++17", "-O3", "-shared", "-fPIC", f"-I{FORK_INCLUDE}", f"-I{run_dir}",
                   lib, "-o", so]
            if arm_opt:
                cmd[3:3] = ["-ffast-math", "-DHOST_ARM_OPT"]
            if define:
                cmd[3:3] = [f"-D{define}"]
            subprocess.run(cmd, check=True)
        self.lib = ctypes.CDLL(so)
        self.lib.policy_evaluate.argtypes = [ctypes.POINTER(ctypes.c_float)] * 2
        self.out = np.zeros(self.lib.policy_output_dim(), np.float32)
        self._ptr = ctypes.POINTER(ctypes.c_float)

    def reset(self):
        pass

    def __call__(self, obs):
        obs = np.ascontiguousarray(obs, dtype=np.float32)
        self.lib.policy_evaluate(obs.ctypes.data_as(self._ptr), self.out.ctypes.data_as(self._ptr))
        return np.clip(self.out.copy(), -1.0, 1.0)


def build(name, args):
    if name == "lqr":
        return LqrController()
    if name == "yahboom":
        return YahboomController(deadband=args.deadband)
    if name == "td3":
        if not args.checkpoint:
            raise SystemExit("--checkpoint é obrigatório para td3")
        return CheckpointPolicy(args.checkpoint)
    if name == "zero":
        return lambda obs: np.zeros(2, np.float32)
    raise SystemExit(f"controlador desconhecido: {name}")


def run_episode(env, ctrl, seed):
    """Roda um episódio. traj traz séries para gráficos, `frames` (estado completo por passo, no
    formato da ExTrack UI) e `params` (parâmetros físicos sorteados para o episódio)."""
    from balancer_s2.extrack import episode_parameters
    obs, info = env.reset(seed=seed)
    if hasattr(ctrl, "reset"):
        ctrl.reset()
    traj = {k: [] for k in ("t", "x", "theta", "psi", "psi_dot", "a", "theta_hat")}
    traj["params"] = episode_parameters(env.unwrapped.p)
    traj["frames"] = [{"state": _state(info, obs), "action": [0.0, 0.0], "reward": 0.0, "terminated": False}]
    ret, done, steps = 0.0, False, 0
    terminated = False
    while not done:
        a = ctrl(obs)
        obs, r, terminated, truncated, info = env.step(a)
        ret += r
        steps += 1
        traj["t"].append(steps * 0.005)
        traj["x"].append(info["x"])
        traj["theta"].append(info["theta"])
        traj["psi"].append(info["psi"])
        traj["psi_dot"].append(info["psi_dot"])
        traj["a"].append([float(a[0]), float(a[1])])
        traj["theta_hat"].append(float(obs[0]) * 0.7)
        traj["frames"].append({"state": _state(info, obs), "action": [float(a[0]), float(a[1])],
                               "reward": float(r), "terminated": bool(terminated)})
        done = terminated or truncated
    th = np.array(traj["theta"])
    A = np.array(traj["a"])  # (passos, 2)
    return {
        "success": not terminated,
        "return": ret,
        "steps": steps,
        "rms_theta_deg": math.degrees(float(np.sqrt(np.mean(th ** 2)))),
        "final_abs_x": abs(traj["x"][-1]),
        "mean_abs_a": float(np.mean(np.abs(A))),
        "mean_abs_da": float(np.mean(np.abs(np.diff(A, axis=0, prepend=0.0)))),  # tremor do PWM
        "final_abs_psi_deg": math.degrees(abs(traj["psi"][-1])),
        "rms_psi_dot": float(np.sqrt(np.mean(np.square(traj["psi_dot"])))),
    }, traj


def _state(info, obs):
    from balancer_s2 import interface
    return {
        "t": round(info["t"] * 0.005, 3),
        "x": round(info["x"], 5), "x_dot": round(info["x_dot"], 5),
        "theta": round(info["theta"], 5), "theta_dot": round(info["theta_dot"], 5),
        "psi": round(info["psi"], 5), "psi_dot": round(info["psi_dot"], 5),
        "theta_hat": round(float(obs[0]) * interface.THETA_SCALE, 5),
        "force": round(info["force"], 4), "v_motor": [round(v, 4) for v in info["v_motor"]],
        "fallen": info["fallen"],
    }


def evaluate(ctrl, episodes, seed0, randomize=True, disturbances=True, env=None):
    env = env or make(randomize=randomize, disturbances=disturbances)
    results, trajs = [], []
    for i in range(episodes):
        res, traj = run_episode(env, ctrl, seed0 + i)
        results.append(res)
        trajs.append(traj)
    summary = {k: float(np.mean([r[k] for r in results])) for k in results[0]}
    return summary, results, trajs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--controller", default="lqr", help="lqr | yahboom | td3 | zero | all")
    ap.add_argument("--checkpoint")
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--seed", type=int, default=10_000, help="seeds de avaliação (distintas do treino)")
    ap.add_argument("--nominal", action="store_true", help="sem randomização de domínio")
    ap.add_argument("--no-disturbances", action="store_true")
    ap.add_argument("--deadband", type=float, default=1300.0, help="compensação de zona morta do Yahboom (PWM)")
    ap.add_argument("--plot", help="salva um PNG com as primeiras trajetórias neste caminho")
    ap.add_argument("--json", help="salva o resumo em JSON")
    ap.add_argument("--video", help="grava MP4 dos primeiros --video-episodes episódios neste diretório")
    ap.add_argument("--video-episodes", type=int, default=3)
    args = ap.parse_args()

    names = ["lqr", "yahboom", "td3"] if args.controller == "all" else [args.controller]
    if args.controller == "all" and not args.checkpoint:
        names.remove("td3")

    table, all_trajs = {}, {}
    for name in names:
        summary, _, trajs = evaluate(build(name, args), args.episodes, args.seed,
                                     randomize=not args.nominal,
                                     disturbances=not args.no_disturbances)
        table[name] = summary
        all_trajs[name] = trajs

    hdr = (f"{'controlador':<12}{'sucesso':>9}{'retorno':>10}{'rms θ (°)':>11}{'|x| final':>11}{'|a| médio':>11}"
           f"{'|Δa| médio':>12}{'|ψ| final (°)':>15}{'rms ψ̇':>8}")
    print(hdr)
    print("-" * len(hdr))
    for name, s in table.items():
        print(f"{name:<12}{s['success']:>9.2f}{s['return']:>10.1f}{s['rms_theta_deg']:>11.2f}"
              f"{s['final_abs_x']:>11.3f}{s['mean_abs_a']:>11.3f}{s['mean_abs_da']:>12.4f}"
              f"{s['final_abs_psi_deg']:>15.2f}{s['rms_psi_dot']:>8.3f}")

    if args.json:
        with open(args.json, "w") as f:
            json.dump(table, f, indent=2)
    if args.plot:
        plot(all_trajs, args.plot)
    if args.video:
        for name in names:
            record_video(build(name, args), os.path.join(args.video, name), args.video_episodes, args.seed,
                         randomize=not args.nominal, disturbances=not args.no_disturbances)


def record_video(ctrl, folder, episodes, seed0, randomize=True, disturbances=True):
    """MP4 por episódio via gymnasium.wrappers.RecordVideo (usa BalancerEnv.render("rgb_array"))."""
    import gymnasium as gym
    env = make(randomize=randomize, disturbances=disturbances, render_mode="rgb_array")
    env = gym.wrappers.RecordVideo(env, folder, episode_trigger=lambda i: True, name_prefix="ep",
                                   disable_logger=True)
    for i in range(episodes):
        run_episode(env, ctrl, seed0 + i)
    env.close()
    print(f"vídeos: {folder}")


def plot(all_trajs, path, n=5):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(4, len(all_trajs), figsize=(4.5 * len(all_trajs), 9), squeeze=False, sharex=True)
    for j, (name, trajs) in enumerate(all_trajs.items()):
        for traj in trajs[:n]:
            axes[0, j].plot(traj["t"], np.degrees(traj["theta"]), lw=1)
            axes[1, j].plot(traj["t"], traj["x"], lw=1)
            line, = axes[2, j].plot(traj["t"], [a[0] for a in traj["a"]], lw=0.8)
            axes[2, j].plot(traj["t"], [a[1] for a in traj["a"]], lw=0.8, ls="--", color=line.get_color())
            axes[3, j].plot(traj["t"], np.degrees(traj["psi"]), lw=1)
        axes[0, j].set_title(name)
        axes[0, j].set_ylabel("θ (°)")
        axes[1, j].set_ylabel("x (m)")
        axes[2, j].set_ylabel("a (L —, R --)")
        axes[3, j].set_ylabel("ψ (°)")
        axes[3, j].set_xlabel("t (s)")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    print(f"gráfico: {path}")


if __name__ == "__main__":
    main()
