import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
BALANCER_DIR = os.path.join(ROOT, "sim", "balancer")
ARTIFACTS_DIR = os.path.join(ROOT, "quantizacao", "artefatos")
RESULTS_DIR = os.path.join(ROOT, "quantizacao", "resultados")

sys.path.insert(0, BALANCER_DIR)
sys.path.insert(0, HERE)

from evaluate import CheckpointPolicy, evaluate
from resultados import RESULTS_CREATOR

EVAL_SEED0 = 10000 # avaliação 10000+, referência 20000, calibração 30000+, seleção 40000+
EPISODES = 100
V4_KEYS = ("success", "return", "rms_theta_deg", "final_abs_x", "mean_abs_a")


def read_manifest(artifact_dir):
    """Lê o artefato.json."""
    with open(os.path.join(artifact_dir, "artefato.json")) as f:
        return json.load(f)


def load_policy(artifact_dir):
    """Compila o checkpoint.h em C++ e devolve a política."""
    manifest = read_manifest(artifact_dir)
    policy = CheckpointPolicy(os.path.join(artifact_dir, "checkpoint.h"), arm_opt=True, define=manifest["define"])
    return manifest, policy


class RECORDER:
    """Embrulha uma política e anota cada observação recebida e cada ação devolvida."""
    def __init__(self, policy):
        self.policy = policy
        self.obs = []
        self.actions = []

    def reset(self):
        self.policy.reset()

    def __call__(self, obs):
        action = self.policy(obs)
        self.obs.append(np.array(obs, np.float32))
        self.actions.append(np.array(action, np.float32).reshape(-1))
        return action


def run_v4(policy, episodes, seed0):
    """V4: roda os episódios no simulador e devolve as métricas médias (o robô se equilibra?)."""
    summary, _, _ = evaluate(policy, episodes, seed0, randomize=True, disturbances=True)
    result = {}
    for key in V4_KEYS:
        result[key] = summary[key]
    result["episodes"] = episodes
    result["seed0"] = seed0
    return result


def float_rollouts(float_dir, episodes, seed0):
    """Obs e ações da float nos mesmos episódios do V4 (a base do V3)."""
    _, policy = load_policy(float_dir)
    recorder = RECORDER(policy)
    evaluate(recorder, episodes, seed0, randomize=True, disturbances=True)
    return np.stack(recorder.obs), np.stack(recorder.actions)


def run_v3(policy, obs, float_actions):
    """V3: ação do artefato nas mesmas obs da float; devolve média, máximo e P99 de |Δa|."""
    actions = []
    for observation in obs:
        actions.append(np.array(policy(observation), np.float32).reshape(-1))
    diff = np.abs(np.stack(actions) - float_actions).reshape(-1)
    return {"mean": float(diff.mean()), "max": float(diff.max()), "p99": float(np.percentile(diff, 99))}


def assess(artifact_dir, float_dir, episodes=EPISODES, seed0=EVAL_SEED0):
    """Roda V4 duas vezes (confere que se repete) e V3 de um artefato."""
    manifest, policy = load_policy(artifact_dir)
    v4 = run_v4(policy, episodes, seed0)
    v4_again = run_v4(policy, episodes, seed0)
    if v4_again != v4:
        raise SystemExit(f"V4 não se repete:\n  1ª {v4}\n  2ª {v4_again}")
    print("V4 repetido: idêntico")
    obs, float_actions = float_rollouts(float_dir, episodes, seed0)
    return {"id": manifest["id"], "v4": v4, "v3": run_v3(policy, obs, float_actions)}


def result_path(artifact_id, episodes):
    """Caminho do JSON de resultado; com 300 episódios ganha o sufixo .n300."""
    name = artifact_id
    if episodes != EPISODES:
        name += f".n{episodes}"
    return os.path.join(RESULTS_DIR, f"{name}.host.json")


def main():
    """Lê os argumentos, avalia o artefato, grava o JSON e regenera o RESULTADOS.md."""
    ap = argparse.ArgumentParser(description="Avaliação de controle de um artefato de política (#6)")
    ap.add_argument("artifact", help="diretório quantizacao/artefatos/<id>")
    ap.add_argument("--episodes", type=int, default=EPISODES,
                    help="100 (padrão); 300 na zona cinzenta do S3 (contrato §8)")
    args = ap.parse_args()

    float_dir = os.path.join(ARTIFACTS_DIR, "float")
    result = assess(args.artifact, float_dir, args.episodes, EVAL_SEED0)

    out = result_path(result["id"], args.episodes)
    with open(out, "w") as f:
        json.dump(result, f, indent=2)
        f.write("\n")

    v4, v3 = result["v4"], result["v3"]
    print(f"{result['id']}: sucesso {v4['success']:.2f}  retorno {v4['return']:.1f}  "
          f"rms θ {v4['rms_theta_deg']:.2f}°  |x| {v4['final_abs_x']:.3f}  |a| {v4['mean_abs_a']:.3f}")
    print(f"  V3 |Δa|: média {v3['mean']:.3e}  máx {v3['max']:.3e}  P99 {v3['p99']:.3e}")
    print(f"  -> {os.path.relpath(out, ROOT)}")

    RESULTS_CREATOR().create()


if __name__ == "__main__":
    main()
