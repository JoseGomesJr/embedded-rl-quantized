import os
import re
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from w8a32 import (SRC, VARIANTS, calibration_inputs, dequantize, emit_deq, emit_w8a32,  # noqa: E402
                   quantize, variant)
from weights import forward, load_checkpoint, load_reference  # noqa: E402

TEXT = open(SRC).read()
LAYERS = load_checkpoint(SRC)
XS = calibration_inputs(LAYERS)  # seeds 30000+, as mesmas dos artefatos
BIAS = re.compile(r"namespace biases \{.*?\n            \}", re.S)


def _reload(text, tmp_path):
    path = tmp_path / "checkpoint.h"
    path.write_text(text)
    return load_checkpoint(str(path))


def _out_err(qs, i):
    """‖X·Wᵀ + b − (X·Ŵᵀ + b')‖ da camada i nas entradas de calibração."""
    (W, b, _), (q, s, bq), X = LAYERS[i], qs[i], XS[i]
    bq = b if bq is None else bq
    return np.linalg.norm(X @ W.T.astype(np.float64) + b - (X @ dequantize(q, s).T.astype(np.float64) + bq))


@pytest.mark.parametrize("bits,gran,metodo", VARIANTS)
def test_faixa_inteira(bits, gran, metodo):
    Q = 2 ** (bits - 1) - 1
    for (W, _, _), (q, s, _) in zip(LAYERS, variant(LAYERS, bits, gran, metodo, XS)):
        assert q.dtype == np.int8 and np.abs(q.astype(int)).max() <= Q
        assert np.array_equal(s, quantize(W, bits, gran)[1])  # o GPTQ usa as escalas do max


@pytest.mark.parametrize("bits,gran", [(b, g) for b, g, m in VARIANTS if m == "max"])
def test_max_erro_meio_passo(bits, gran):
    """Arredondar para o mais próximo erra ≤ meio passo (Wu et al. 2020 §3.1.2; Bennett 1948)."""
    Q = 2 ** (bits - 1) - 1
    for (W, _, _), (q, s, b) in zip(LAYERS, variant(LAYERS, bits, gran, "max")):
        s64 = s.astype(np.float64)[:, None]
        assert np.all(np.abs(W - s64 * q) <= s64 / 2)  # sem folga: s é o valor gravado
        assert np.abs(q.astype(int)).max() == Q  # o maior |W| cai exatamente em ±Q
        assert b is None
        if gran == "tensor":
            assert np.all(s == s[0])


def test_linha_zero():
    q, s = quantize(np.array([[0.0, 0.0], [1.0, -0.5]]))
    assert s[0] == 1 and not q[0].any()
    assert list(q[1]) == [127, -64]  # -63,5 → -64 (meio para o par)


@pytest.mark.parametrize("bits", [8, 6, 4])
def test_gptq_reduz_erro_na_saida(bits):
    """O GPTQ + BC erra mais por peso, de propósito, mas menos na saída de cada camada.

    É o objetivo do GPTQ (Frantar et al., ICLR 2023): min ‖X·Wᵀ − X·Ŵᵀ‖², não min |W − Ŵ|.
    """
    qmax, qg = variant(LAYERS, bits, "row", "max"), variant(LAYERS, bits, "row", "gptq_bc", XS)
    for i in range(3):
        assert _out_err(qg, i) < _out_err(qmax, i)


def test_bias_correction_zera_erro_medio():
    """Bias correction empírica (Nagel et al., ICCV 2019; Banner et al., NeurIPS 2019)."""
    for i, (q, s, bq) in enumerate(variant(LAYERS, 8, "row", "gptq_bc", XS)):
        (W, b, _), X = LAYERS[i], XS[i]
        err = X @ W.T.astype(np.float64) + b - (X @ dequantize(q, s).T.astype(np.float64) + bq)
        assert np.abs(err.mean(axis=0)).max() < 1e-6  # só sobra o arredondamento de b' em float32


@pytest.mark.parametrize("bits,gran,metodo", VARIANTS)
def test_deq_relido(bits, gran, metodo, tmp_path):
    qs = variant(LAYERS, bits, gran, metodo, XS)
    deq = _reload(emit_deq(TEXT, qs), tmp_path)
    for (Wd, bd, ad), (_, b, a), (q, s, bq) in zip(deq, LAYERS, qs):
        assert np.array_equal(Wd, dequantize(q, s))
        assert np.array_equal(bd, b if bq is None else bq) and ad == a
    if metodo == "max":  # sem correção, os blocos de bias ficam byte a byte iguais à origem
        assert BIAS.findall(emit_deq(TEXT, qs)) == BIAS.findall(TEXT)


def test_deq_forward(tmp_path):
    """O forward do deq.h é o do modelo quantizado: igual ao s·q em memória, diferente do float."""
    qs = variant(LAYERS, 8, "row", "max")
    deq = _reload(emit_deq(TEXT, qs), tmp_path)
    mem = [(dequantize(q, s), b, a) for (q, s, _), (_, b, a) in zip(qs, LAYERS)]
    x, _ = load_reference()
    y_deq, y_float = forward(deq, x), forward(LAYERS, x)
    assert np.array_equal(y_deq, forward(mem, x))
    assert 0 < np.abs(y_deq - y_float).max() < 0.1


@pytest.mark.parametrize("metodo", ["max", "gptq_bc"])
def test_w8a32_relido(metodo, tmp_path):
    qs = variant(LAYERS, 8, "row", metodo, XS)
    text = emit_w8a32(TEXT, qs)
    ints = re.findall(r"int8_t memory\[\] = \{([^}]*)\}", text)
    scales = re.findall(r"namespace scales_memory \{\s*constexpr float memory\[\] = \{([^}]*)\}", text)
    assert len(ints) == len(scales) == 3
    for (q, s, _), qi, si in zip(qs, ints, scales):
        assert np.array_equal(np.array(qi.split(","), dtype=np.int8), q.ravel())
        assert np.array_equal(np.array([float.fromhex(v.strip().rstrip("f")) for v in si.split(",")], np.float32), s)
    # as 5 capabilities com o tipo novo; td3_sampling intacta
    assert text.count("Forward<true, true, RL_TOOLS_NAMESPACE_WRAPPER ::rl_tools::nn::parameters::QuantizedW8A32>") == 5
    assert text.count("Forward<true, false>") == 1
    # bias: idênticos à origem no max; os mesmos do deq do mesmo método no gptq_bc
    assert len(BIAS.findall(TEXT)) == 3
    assert BIAS.findall(text) == BIAS.findall(emit_deq(TEXT, qs))
