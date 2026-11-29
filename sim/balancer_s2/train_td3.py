"""Treina a política do robô de autoequilíbrio (s2: um PWM por roda) com o TD3 do RLtools (pacote pip `rltools`).

  python train_td3.py --seed 0 --steps 300000

O laço de treino (replay buffer, atores e críticos, Adam) roda em C++ compilado pelo rltools; a cada
passo ele chama BalancerEnv.step em Python. A primeira execução compila a interface (~1 min).

Saída em out/<run>/:
  checkpoint.h      política exportada pelo RLtools (state.export_policy)
  reference.h       par entrada/saída de referência para o self-test no host e no alvo
  config.json       hiperparâmetros, parâmetros da simulação, contrato da observação
  eval.json         métricas finais (mesmas do evaluate.py)
  progress.csv      retorno de avaliação ao longo do treino
"""

import argparse
import csv
import datetime
import json
import math
import random
import subprocess
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from balancer_s2 import NOMINAL, DEFAULT_RANDOMIZATION, RewardWeights, InitRanges, make  # noqa: E402
from balancer_s2 import interface  # noqa: E402
from balancer_s2.env import MAX_EPISODE_STEPS  # noqa: E402
import evaluate as ev  # noqa: E402

TD3_SAMPLING_BAD = "::rl_tools::nn::layers::td3_sampling::Configuration<float, "
TD3_SAMPLING_FIX = ("::rl_tools::nn::layers::td3_sampling::Configuration<"
                    "RL_TOOLS_NAMESPACE_WRAPPER ::rl_tools::numeric_types::Policy<float>, ")

from rltools import TD3
import rltools


def td3_hyperparameters(args):
    return dict(
        GAMMA=0.99,
        ACTOR_BATCH_SIZE=256,
        CRITIC_BATCH_SIZE=256,
        ACTOR_TRAINING_INTERVAL=2,
        CRITIC_TRAINING_INTERVAL=1,
        ACTOR_TARGET_UPDATE_INTERVAL=2,
        CRITIC_TARGET_UPDATE_INTERVAL=2,
        ACTOR_POLYAK=1.0 - 0.005,
        CRITIC_POLYAK=1.0 - 0.005,
        TARGET_NEXT_ACTION_NOISE_STD=0.2,
        TARGET_NEXT_ACTION_NOISE_CLIP=0.5,
        EXPLORATION_NOISE=args.exploration_noise,
        N_ENVIRONMENTS=1,
        N_WARMUP_STEPS=10_000,
        STEP_LIMIT=args.steps,
        REPLAY_BUFFER_CAP=args.steps,
        ACTOR_HIDDEN_DIM=args.hidden,
        ACTOR_NUM_LAYERS=3,
        ACTOR_ACTIVATION_FUNCTION=args.activation,
        CRITIC_HIDDEN_DIM=64,
        CRITIC_NUM_LAYERS=3,
        CRITIC_ACTIVATION_FUNCTION="RELU",
        OPTIMIZER_ALPHA=1e-3,
    )


def fix_checkpoint(code: str) -> str:
    """Contorna um bug do RLtools (pip 2.2.1 e fork b32d998).

    nn/layers/td3_sampling/persist_code.h:36 grava TYPE_POLICY::DEFAULT (float) como primeiro
    argumento de td3_sampling::Configuration, que espera o TYPE_POLICY (numeric_types::Policy<float>).
    Sem a correção, o checkpoint.h de um ator TD3 não compila.
    """
    assert code.count(TD3_SAMPLING_BAD) == 1, "formato inesperado do checkpoint exportado"
    return code.replace(TD3_SAMPLING_BAD, TD3_SAMPLING_FIX)


def write_reference(path, policy_fn, seed, run, rltools_version, n=32):
    """Grava observações reais de um episódio (controlado pela própria política) e as ações."""
    env = make()
    obs, _ = env.reset(seed=seed)
    xs, ys = [], []
    for _ in range(n):
        a = policy_fn(obs)
        xs.append(np.asarray(obs, np.float32))
        ys.append(np.asarray(a, np.float32).reshape(-1))
        obs, _, term, trunc, _ = env.step(a)
        if term or trunc:
            obs, _ = env.reset()
    X, Y = np.stack(xs), np.stack(ys)
    fmt = lambda arr: ",\n    ".join(", ".join(f"{v:.9e}f" for v in row) for row in arr)
    with open(path, "w") as f:
        f.write("// Par de referência gerado por sim/balancer_s2/train_td3.py.\n")
        f.write("// Entradas: observações do BalancerEnv; saídas: ação da política (rltools, host).\n")
        f.write("#pragma once\n\nnamespace balancer_reference {\n")
        f.write(f'inline constexpr char run[] = "{run}";\n')
        f.write(f'inline constexpr char rltools_version[] = "{rltools_version}";\n')
        f.write(f"constexpr unsigned N = {X.shape[0]};\n")
        f.write(f"constexpr unsigned OBS_DIM = {X.shape[1]};\n")
        f.write(f"constexpr unsigned ACTION_DIM = {Y.shape[1]};\n")
        f.write(f"alignas(16) constexpr float input[N * OBS_DIM] = {{\n    {fmt(X)}\n}};\n")
        f.write(f"alignas(16) constexpr float output[N * ACTION_DIM] = {{\n    {fmt(Y)}\n}};\n")
        f.write("}  // namespace balancer_reference\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=300_000)
    ap.add_argument("--hidden", type=int, default=32, help="neurônios por camada oculta do ator")
    ap.add_argument("--activation", default="FAST_TANH", help="RELU | FAST_TANH | TANH")
    ap.add_argument("--exploration-noise", type=float, default=0.1)
    ap.add_argument("--eval-every", type=int, default=20_000)
    ap.add_argument("--eval-episodes", type=int, default=20)
    ap.add_argument("--out", default=os.path.join(HERE, "out"))
    ap.add_argument("--name", default=None)
    ap.add_argument("--extrack", default=os.path.join(HERE, "experiments"),
                    help="diretório de experimentos da ExTrack UI do RLtools")
    ap.add_argument("--no-extrack", action="store_true")
    ap.add_argument("--extrack-episodes", type=int, default=5, help="episódios gravados por avaliação")
    ap.add_argument("--extrack-checkpoints", action="store_true", help="grava checkpoint.h a cada avaliação")
    ap.add_argument("--seeds", type=lambda s: [int(x) for x in s.split(",")],
                    help="ex.: 1,2,3 — um processo por seed, em paralelo (o rltools usa um núcleo por run)")
    ap.add_argument("--seeds-auto", type=int, metavar="N",
                    help="como --seeds, com N seeds sorteadas em 0–9999 (fora das faixas de avaliação, "
                         "referência, calibração e seleção, 10000+)")
    args = ap.parse_args()

    if args.seeds_auto:
        args.seeds = sorted(random.sample(range(10_000), args.seeds_auto))
    if args.seeds:
        # compila uma vez aqui, para os filhos acharem o cache em vez de compilarem ao mesmo tempo
        TD3(lambda **kw: make(**kw), interface_name="balancer_s2", enable_evaluation=False,
            **td3_hyperparameters(args))
        flag = "--seeds-auto" if args.seeds_auto else "--seeds"
        i = sys.argv.index(flag)
        rest = sys.argv[1:i] + sys.argv[i + 2:]
        procs = [subprocess.Popen([sys.executable, __file__, *rest, "--seed", str(s)]
                                  + (["--name", f"{args.name}_s{s}"] if args.name else []))
                 for s in args.seeds]
        codes = [p.wait() for p in procs]
        print("\nseeds:", ",".join(map(str, args.seeds)))
        for s, c in zip(args.seeds, codes):
            print(f"  s{s}: {'ok' if c == 0 else f'falhou ({c})'}")
        sys.exit(max(codes))

    run = args.name or datetime.datetime.now().strftime(f"%Y-%m-%d_%H-%M-%S_td3_s{args.seed}")
    out = os.path.join(args.out, run)
    os.makedirs(out, exist_ok=True)

    hp = td3_hyperparameters(args)

    def env_factory(**kwargs):
        env = make(**kwargs)
        env.reset(seed=args.seed)
        return env

    td3 = TD3(env_factory, interface_name="balancer_s2", enable_evaluation=False, **hp)
    state = td3.State(args.seed)

    policy_fn = lambda obs: np.clip(state.action(np.asarray(obs, np.float32)), -1.0, 1.0)

    xr = None
    if not args.no_extrack:
        from balancer_s2.extrack import ExtrackRun, to_extrack_episode
        xr = ExtrackRun(args.extrack, args.seed, {"run": run, "td3": hp, "args": vars(args)},
                        experiment=datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S"))
        print(f"ExTrack: {xr.dir}")

    progress = []
    t0 = time.time()

    def evaluation(step):
        summary, results, trajs = ev.evaluate(policy_fn, args.eval_episodes, seed0=10_000)
        elapsed = time.time() - t0
        progress.append({"step": step, "time_s": elapsed, **summary})
        if xr is not None:
            xr.write_trajectories(step, [to_extrack_episode(t["params"], t["frames"])
                                         for t in trajs[:args.extrack_episodes]])
            xr.append_return(step, summary, [r["return"] for r in results])
            if args.extrack_checkpoints and step > 0:
                xr.write_checkpoint(step, fix_checkpoint(state.export_policy()))
        print(f"s{args.seed} [{step:>7d}] {elapsed:6.0f}s  sucesso {summary['success']:.2f}  "
              f"retorno {summary['return']:7.1f}  rms θ {summary['rms_theta_deg']:5.2f}°  "
              f"|x| {summary['final_abs_x']:.3f}  |ψ| {summary['final_abs_psi_deg']:4.1f}°", flush=True)

    evaluation(0)   # política inicial (aleatória), como referência na UI
    step = 0
    finished = False
    while not finished:
        finished = state.step()
        step += 1
        if step % args.eval_every == 0:
            evaluation(step)
    if progress[-1]["step"] < step - 1:
        evaluation(step)
    train_time = time.time() - t0

    with open(os.path.join(out, "checkpoint.h"), "w") as f:
        f.write(fix_checkpoint(state.export_policy()))
    rltools_version = getattr(rltools, "__version__", None) or _pip_version("rltools")
    write_reference(os.path.join(out, "reference.h"), policy_fn, seed=20_000,
                    run=run, rltools_version=rltools_version)

    final, _, trajs = ev.evaluate(policy_fn, 100, seed0=10_000)
    with open(os.path.join(out, "eval.json"), "w") as f:
        json.dump(final, f, indent=2)
    with open(os.path.join(out, "progress.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(progress[0].keys()))
        w.writeheader()
        w.writerows(progress)
    ev.plot({"td3": trajs}, os.path.join(out, "trajectories.png"))

    import dataclasses
    config = {
        "run": run,
        "seed": args.seed,
        "train_time_s": train_time,
        "rltools_version": rltools_version,
        "td3": hp,
        "env": {
            "max_episode_steps": MAX_EPISODE_STEPS,
            "nominal_params": NOMINAL.to_dict(),
            "randomization": dataclasses.asdict(DEFAULT_RANDOMIZATION),
            "reward": dataclasses.asdict(RewardWeights()),
            "init": dataclasses.asdict(InitRanges()),
        },
        "interface": interface.describe(),
        "final_eval_100": final,
    }
    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump(config, f, indent=2, default=list)

    print(f"\ntreino: {train_time:.0f}s | avaliação final (100 episódios): "
          f"sucesso {final['success']:.2f}, rms θ {final['rms_theta_deg']:.2f}°")
    print(f"saída: {out}")


def _pip_version(pkg):
    try:
        from importlib.metadata import version
        return version(pkg)
    except Exception:
        return None


if __name__ == "__main__":
    main()
