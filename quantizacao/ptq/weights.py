"""Pesos da política do firmware em NumPy e o forward float de referência (A1 parcial).

Lê os pesos de app/src/checkpoint.h, o mesmo arquivo que o firmware compila, e
reproduz o forward do RLtools em float32:

  dense(8→32, FAST_TANH) → dense(32→32, FAST_TANH) → dense(32→1, TANH) → td3_sampling

Em Mode<Evaluation>, a td3_sampling só faz clamp(-1, 1). Este módulo é a base da coleta (B1) e
da PTQ W8A8 (B2).

  python weights.py              # compara com app/src/reference.h
  python weights.py --evaluate   # V4 float: este forward × o .so do fork, na malha fechada
"""

import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
APP_SRC = os.path.join(ROOT, "app", "src")
BALANCER = os.path.join(ROOT, "sim", "balancer")
RUN = "td3_s1_40k"  # política de origem (contrato §1): app/src/checkpoint.h = sim/balancer/out/<RUN>/

N_WEIGHTS, N_BIASES = 1312, 65


def load_checkpoint(path=os.path.join(APP_SRC, "checkpoint.h")):
    """Devolve [(W float32[OUT, IN], b float32[OUT], ativação)], uma tupla por camada densa."""
    text = open(path).read()
    # Cada memory[] vem seguido do SHAPE do tensor. Ordem do arquivo: W0, b0, W1, b1, W2, b2.
    arrays = []
    for m in re.finditer(r"memory\[\]\s*=\s*\{([^}]*)\};\s*using SHAPE = [^<]*Shape<unsigned long,\s*([\d,\s]+)>", text):
        values = [float.fromhex(v.strip().rstrip("fF")) for v in m.group(1).split(",") if v.strip()]
        shape = tuple(int(d) for d in m.group(2).split(","))
        arrays.append(np.array(values, dtype=np.float32).reshape(shape))  # RowMajor: [OUT, IN]
    acts = re.findall(r"dense::Configuration<[^>]*?ActivationFunction::(\w+)", text)
    assert len(arrays) == 6 and len(acts) == 3, (len(arrays), acts)
    layers = [(arrays[2 * i], arrays[2 * i + 1], acts[i]) for i in range(3)]
    assert sum(W.size for W, _, _ in layers) == N_WEIGHTS
    assert sum(b.size for _, b, _ in layers) == N_BIASES
    for W, b, _ in layers:
        assert W.shape[0] == b.shape[0]
    return layers


def load_reference(path=os.path.join(APP_SRC, "reference.h")):
    """Os pares (observação, ação) do self-test: float32[N, OBS_DIM] e float32[N, ACTION_DIM]."""
    text = open(path).read()
    dims = {k: int(re.search(rf"\b{k}\s*=\s*(\d+)", text).group(1)) for k in ("N", "OBS_DIM", "ACTION_DIM")}

    def array(name):
        body = re.search(rf"\b{name}\[[^\]]*\]\s*=\s*\{{([^}}]*)\}}", text).group(1)
        return np.array([float(v.strip().rstrip("fF")) for v in body.split(",") if v.strip()],
                        dtype=np.float32)

    x = array("input").reshape(dims["N"], dims["OBS_DIM"])
    y = array("output").reshape(dims["N"], dims["ACTION_DIM"])
    return x, y


def fast_tanh(x):
    """FAST_TANH do RLtools (math/operations_generic.h:246-251), em float32. Não é np.tanh."""
    x = np.clip(x, np.float32(-3), np.float32(3))
    x2 = x * x
    return x * (np.float32(27) + x2) / (np.float32(27) + np.float32(9) * x2)


ACTIVATIONS = {"FAST_TANH": fast_tanh, "TANH": np.tanh}


def forward(layers, obs):
    """Ação float32[N, ACTION_DIM] para obs [N, OBS_DIM] (ou [OBS_DIM])."""
    x = np.atleast_2d(np.asarray(obs, dtype=np.float32))
    for W, b, act in layers:
        x = ACTIVATIONS[act](x @ W.T + b).astype(np.float32)
    return np.clip(x, np.float32(-1), np.float32(1))


class NumpyPolicy:
    """Controlador para o evaluate.py: mesma interface do evaluate.CheckpointPolicy."""

    def __init__(self, layers=None):
        self.layers = layers if layers is not None else load_checkpoint()

    def reset(self):
        pass

    def __call__(self, obs):
        return forward(self.layers, obs)[0]


def _selftest():
    x, y = load_reference()
    d = np.abs(forward(load_checkpoint(), x) - y)
    i = int(np.argmax(d))
    print(f"reference      : {len(x)} pares, |y| médio = {np.mean(np.abs(y)):.6f}")
    print(f"abs_diff       : {d.mean():e}  (limiar 1e-6)")
    print(f"max |diff|     : {d.max():e}  no par {i // y.shape[1]}  (limiar 5e-6)")
    ok = d.mean() < 1e-6 and d.max() < 5e-6
    print(f"result         : {'PASS' if ok else 'FAIL'}")
    return ok


def _evaluate(episodes=100, seed0=10_000):
    sys.path.insert(0, BALANCER)
    import evaluate as ev
    rows = [("NumPy (este)", NumpyPolicy()),
            ("fork .so", ev.CheckpointPolicy(os.path.join(APP_SRC, "checkpoint.h")))]
    keys = ("success", "return", "rms_theta_deg", "final_abs_x", "mean_abs_a")
    print(f"{'':14}" + "".join(f"{k:>15}" for k in keys))
    for name, ctrl in rows:
        s, _, _ = ev.evaluate(ctrl, episodes, seed0)
        print(f"{name:14}" + "".join(f"{s[k]:15.4f}" for k in keys))


if __name__ == "__main__":
    ok = _selftest()
    if "--evaluate" in sys.argv:
        _evaluate()
    sys.exit(0 if ok else 1)
