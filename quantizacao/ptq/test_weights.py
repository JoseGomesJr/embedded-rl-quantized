import os
import shutil
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from weights import APP_SRC, BALANCER, forward, load_checkpoint, load_reference  # noqa: E402

LAYERS = load_checkpoint()


def test_shapes_and_activations():
    assert [W.shape for W, _, _ in LAYERS] == [(32, 8), (32, 32), (1, 32)]
    assert [act for _, _, act in LAYERS] == ["FAST_TANH", "FAST_TANH", "TANH"]


def test_matches_reference_h():
    x, y = load_reference()
    d = np.abs(forward(LAYERS, x) - y)
    assert d.mean() < 1e-6
    assert d.max() < 5e-6


@pytest.mark.skipif(shutil.which("g++") is None, reason="precisa de g++ para compilar o .so do fork")
def test_matches_fork():
    """Mesmo forward do firmware (fork do RLtools, DefaultCPU), não só da referência do pip."""
    sys.path.insert(0, BALANCER)
    from evaluate import CheckpointPolicy
    fork = CheckpointPolicy(os.path.join(APP_SRC, "checkpoint.h"))
    x_ref, _ = load_reference()
    lo, hi = x_ref.min(axis=0), x_ref.max(axis=0)
    span = np.maximum(hi - lo, 0.1)
    rng = np.random.default_rng(0)
    obs = (lo - span + 3 * span * rng.random((1000, x_ref.shape[1]))).astype(np.float32)
    expected = np.array([fork(o)[0] for o in obs])
    d = np.abs(forward(LAYERS, obs)[:, 0] - expected)
    assert d.max() < 1e-5
