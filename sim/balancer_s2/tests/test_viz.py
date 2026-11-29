import gzip
import json
import os
import re
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

from balancer_s2 import make  # noqa: E402
from balancer_s2.baselines import LqrController  # noqa: E402
from balancer_s2.extrack import ExtrackRun, to_extrack_episode  # noqa: E402
import evaluate as ev  # noqa: E402

INDEXER = os.path.normpath(os.path.join(HERE, "..", "..", "rl-tools", "tools", "index_experiments.sh"))

# as mesmas regex de rl-tools/static/extrack_ui/ParseIndex.js
R_EXP = r"^\./([^/]+)"
R_SEED = R_EXP + r"/([^_]+)" + r"_([^/]+)" + r"/([^/]+)" + r"/(\d+)"
R_UI = R_SEED + r"/ui\.esm\.js"
R_TRAJ = R_SEED + r"/steps/(\d+)" + r"/trajectories\.json.gz"


def test_extrack_layout_matches_parse_index(tmp_path):
    env = make()
    _, traj = ev.run_episode(env, LqrController(), seed=1)
    xr = ExtrackRun(str(tmp_path), seed=0, config={"t": 1}, experiment="2026-01-01_00-00-00")
    xr.write_trajectories(1000, [to_extrack_episode(traj["params"], traj["frames"])])
    xr.append_return(1000, {"return": 900.0, "success": 1.0, "steps": 1000}, [900.0])

    if os.path.exists(INDEXER):
        subprocess.run(["bash", INDEXER, str(tmp_path)], check=True, capture_output=True)
        lines = open(tmp_path / "index.txt").read().splitlines()
    else:  # sem o rl-tools ao lado: mesma listagem feita em Python
        lines = ["./" + os.path.relpath(os.path.join(d, f), tmp_path)
                 for d, _, fs in os.walk(tmp_path) for f in fs]

    ui = [m for l in lines if (m := re.match(R_UI, l))]
    tr = [m for l in lines if (m := re.match(R_TRAJ, l))]
    assert len(ui) == 1 and len(tr) == 1
    exp, commit, population, config, seed, step = tr[0].groups()
    assert (exp, population, config, seed, step) == (
        "2026-01-01_00-00-00", "balancer_algorithm_environment", "td3_balancer", "0000", "000000001000")

    # Index.js: nome = 2º campo, variáveis = resto; valores do diretório de config
    name, *variates = population.split("_")
    assert dict(zip(variates, config.split("_"))) == {"algorithm": "td3", "environment": "balancer"}

    data = json.loads(gzip.decompress((tmp_path / tr[0].group(0)[2:]).read_bytes()))
    ep = data[0]
    assert {"parameters", "trajectory"} <= ep.keys()
    step0 = ep["trajectory"][1]
    assert {"state", "action", "dt", "reward", "terminated"} <= step0.keys()
    assert {"x", "theta", "theta_hat", "psi"} <= step0["state"].keys() and len(step0["action"]) == 2
    assert json.loads((tmp_path / os.path.dirname(ui[0].group(0)[2:]) / "return.json").read_text())[0]["step"] == 1000


def test_render_rgb_array():
    env = make(render_mode="rgb_array")
    env.reset(seed=0)
    env.step(np.array([0.3, 0.2], np.float32))
    frame = env.render()
    assert frame.dtype == np.uint8 and frame.ndim == 3 and frame.shape[2] == 3
    assert frame.std() > 0  # desenhou alguma coisa
