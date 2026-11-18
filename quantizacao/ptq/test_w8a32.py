import os
import re
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from w8a32 import (SRC, VARIANTS, Q, calibration_inputs, dequantize, emit_deq, emit_w8a32,  # noqa: E402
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


@pytest.mark.parametrize("gran,metodo", VARIANTS)
def test_faixa_inteira(gran, metodo):
    for (W, _, _), (q, s, _) in zip(LAYERS, variant(LAYERS, gran, metodo, XS)):
        assert q.dtype == np.int8 and np.abs(q.astype(int)).max() <= Q == 127
        assert np.array_equal(s, quantize(W, gran)[1])  # o GPTQ usa as escalas do max


@pytest.mark.parametrize("gran", [g for g, m in VARIANTS if m == "max"])
def test_max_erro_meio_passo(gran):
    """Arredondar para o mais próximo erra ≤ meio passo (Gray e Neuhoff 1998, §I)."""
    for (W, _, _), (q, s, b) in zip(LAYERS, variant(LAYERS, gran, "max")):
        s64 = s.astype(np.float64)[:, None]
        assert np.all(np.abs(W - s64 * q) <= s64 / 2)  # sem folga: s é o valor gravado
        assert np.abs(q.astype(int)).max() == Q  # o maior |W| cai exatamente em ±Q
        assert b is None
        if gran == "tensor":
            assert np.all(s == s[0])


@pytest.mark.parametrize("gran", ["row", "tensor"])
def test_max_igual_litert(gran):
    """O max dá os mesmos s e q que o PortableSymmetricQuantizeFloats do TFLite/LiteRT.

    A receita do TFLite, em float32: range = max|W|, s = range / 127, q = round(W · (127 / range))
    com std::round (empate para longe do zero), clip em ±127 (portable_tensor_utils.cc).
    """
    for W, _, _ in LAYERS:
        W32 = np.asarray(W, dtype=np.float32)
        rng = np.abs(W32).max(axis=1) if gran == "row" else np.full(len(W32), np.abs(W32).max())
        x = W32 * (np.float32(127) / rng)[:, None]
        q_tfl = np.clip(np.sign(x) * np.floor(np.abs(x) + np.float32(0.5)), -127, 127).astype(np.int8)
        q, s = quantize(W, gran)
        assert np.array_equal(s, rng / np.float32(127))
        assert np.array_equal(q, q_tfl)


def test_linha_zero():
    q, s = quantize(np.array([[0.0, 0.0], [1.0, -0.5]]))
    assert s[0] == 1 and not q[0].any()
    assert list(q[1]) == [127, -64]  # -63,5 → -64 (meio para o par)


def test_gptq_reduz_erro_na_saida():
    """O GPTQ + BC erra mais por peso, de propósito, mas menos na saída de cada camada.

    É o objetivo do GPTQ (Frantar et al., ICLR 2023): min ‖X·Wᵀ − X·Ŵᵀ‖², não min |W − Ŵ|.
    """
    qmax, qg = variant(LAYERS, "row", "max"), variant(LAYERS, "row", "gptq_bc", XS)
    for i in range(3):
        assert _out_err(qg, i) < _out_err(qmax, i)


def test_bias_correction_zera_erro_medio():
    """Bias correction empírica (Nagel et al., ICCV 2019, §4.2)."""
    for i, (q, s, bq) in enumerate(variant(LAYERS, "row", "gptq_bc", XS)):
        (W, b, _), X = LAYERS[i], XS[i]
        err = X @ W.T.astype(np.float64) + b - (X @ dequantize(q, s).T.astype(np.float64) + bq)
        assert np.abs(err.mean(axis=0)).max() < 1e-6  # só sobra o arredondamento de b' em float32


@pytest.mark.parametrize("gran,metodo", VARIANTS)
def test_deq_relido(gran, metodo, tmp_path):
    qs = variant(LAYERS, gran, metodo, XS)
    deq = _reload(emit_deq(TEXT, qs), tmp_path)
    for (Wd, bd, ad), (_, b, a), (q, s, bq) in zip(deq, LAYERS, qs):
        assert np.array_equal(Wd, dequantize(q, s))
        assert np.array_equal(bd, b if bq is None else bq) and ad == a
    if metodo == "max":  # sem correção, os blocos de bias ficam byte a byte iguais à origem
        assert BIAS.findall(emit_deq(TEXT, qs)) == BIAS.findall(TEXT)


def test_deq_forward(tmp_path):
    """O forward do deq.h é o do modelo quantizado: igual ao s·q em memória, diferente do float."""
    qs = variant(LAYERS, "row", "max")
    deq = _reload(emit_deq(TEXT, qs), tmp_path)
    mem = [(dequantize(q, s), b, a) for (q, s, _), (_, b, a) in zip(qs, LAYERS)]
    x, _ = load_reference()
    y_deq, y_float = forward(deq, x), forward(LAYERS, x)
    assert np.array_equal(y_deq, forward(mem, x))
    assert 0 < np.abs(y_deq - y_float).max() < 0.1


@pytest.mark.parametrize("metodo", ["max", "gptq_bc"])
def test_w8a32_relido(metodo, tmp_path):
    qs = variant(LAYERS, "row", metodo, XS)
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
