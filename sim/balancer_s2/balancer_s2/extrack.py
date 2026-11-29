"""Grava uma run de treino no layout da ExTrack UI do RLtools.

A ExTrack UI (rl-tools/static/extrack_ui, servida por rl-tools/tools/serve.sh) lê um diretório de
experimentos e reconhece (ParseIndex.js, Index.js):

  <experimento>/<commit>_<nome>_<variáveis...>/<valores...>/<seed>/
      ui.esm.js                              função de render (init/render)
      return.json                            curva de aprendizado (Zoo.js)
      description.txt
      steps/<passo>/trajectories.json.gz     episódios para o player (TrajectoryPlayer.js)
      steps/<passo>/checkpoint.h

Os nomes de variáveis/valores viram as colunas "Algorithm"/"Environment" da tabela:
  <commit>_balancer_algorithm_environment/td3_balancer/0000

O formato das trajetórias é o do step C++ rl/loop/steps/save_trajectories/operations_cpu.h:
  [{"parameters": {...}, "trajectory": [{"state": {...}, "action": [a], "dt": 0.005,
                                         "reward": r, "terminated": false}, ...]}, ...]
"""

import datetime
import gzip
import json
import os
import shutil

HERE = os.path.dirname(os.path.abspath(__file__))
UI_ESM = os.path.join(HERE, "..", "web", "ui.esm.js")

# rl_tools embutido no pip rltools 2.2.1 (submódulo rltools/external/rl_tools)
RLTOOLS_PIP_COMMIT = "56fd71a"


def _atomic_write(path: str, data: bytes):
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, path)


def episode_parameters(p) -> dict:
    """Parâmetros do episódio usados pela render (e úteis para inspeção na UI)."""
    return {
        "r": p.r, "l": p.l, "body_height": 0.15, "M": p.M, "m_wheels": p.m_wheels,
        "I_b": p.I_b, "J_rotor": p.J_rotor, "tau_stall": p.tau_stall, "omega_nl": p.omega_nl,
        "coulomb_l": p.coulomb_l, "coulomb_r": p.coulomb_r, "motor_gain_l": p.motor_gain_l,
        "motor_gain_r": p.motor_gain_r, "d": p.d, "viscous": p.viscous, "v_bat": p.v_bat,
        "gyro_bias": p.gyro_bias, "action_delay": p.action_delay, "force_bias": p.force_bias,
        "dt": p.dt_ctrl,
    }


def to_extrack_episode(params: dict, frames: list) -> dict:
    """frames: lista de dicts com state, action, reward, terminated (ver evaluate.run_episode)."""
    return {
        "parameters": params,
        "trajectory": [
            {"state": f["state"], "action": [round(a, 5) for a in f["action"]], "dt": params.get("dt", 0.005),
             "reward": round(f["reward"], 5), "terminated": bool(f["terminated"])}
            for f in frames
        ],
    }


class ExtrackRun:
    def __init__(self, root: str, seed: int, config: dict, algorithm="td3", environment="balancer",
                 experiment: str = None, commit: str = RLTOOLS_PIP_COMMIT):
        experiment = experiment or datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        self.dir = os.path.join(root, experiment, f"{commit}_balancer_algorithm_environment",
                                f"{algorithm}_{environment}", f"{seed:04d}")
        os.makedirs(os.path.join(self.dir, "steps"), exist_ok=True)
        shutil.copyfile(UI_ESM, os.path.join(self.dir, "ui.esm.js"))
        desc = json.dumps(config, indent=2, default=list)
        _atomic_write(os.path.join(self.dir, "description.txt"), desc.encode())
        self.returns = []

    def _step_dir(self, step: int) -> str:
        d = os.path.join(self.dir, "steps", f"{step:012d}")
        os.makedirs(d, exist_ok=True)
        return d

    def write_trajectories(self, step: int, episodes: list):
        data = json.dumps(episodes, separators=(",", ":")).encode()
        _atomic_write(os.path.join(self._step_dir(step), "trajectories.json.gz"),
                      gzip.compress(data, compresslevel=5))

    def write_checkpoint(self, step: int, code: str):
        _atomic_write(os.path.join(self._step_dir(step), "checkpoint.h"), code.encode())

    def append_return(self, step: int, summary: dict, returns: list = None):
        import math
        entry = {"step": int(step), "returns_mean": summary["return"]}
        if returns:
            m = sum(returns) / len(returns)
            entry["returns_std"] = math.sqrt(sum((r - m) ** 2 for r in returns) / len(returns))
        entry.update({k: v for k, v in summary.items() if k != "return"})
        entry["episode_length_mean"] = summary.get("steps")
        self.returns.append(entry)
        _atomic_write(os.path.join(self.dir, "return.json"), json.dumps(self.returns, indent=1).encode())
