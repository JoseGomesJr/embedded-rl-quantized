"""Quantizador e emissor W8A32 (#2). Teoria e decisões: quantizacao/w8a32/IMPLEMENTACAO.md.

Lê o checkpoint.h float da política (o mesmo do firmware), quantiza os pesos das 3 densas e emite
artefatos de política (contrato §2-§5) em quantizacao/artefatos/<id>/:

  float                         cópia da origem
  deq_b{8,6,4}_{row,tensor}     método max: checkpoint float com W = s·q (o modelo quantizado no kernel float)
  deq_b{8,6,4}_row_gptq         método gptq_bc: GPTQ + bias correction, calibrado nas seeds 30000+
  w8a32_b8_row[_gptq]           pesos int8 + escala float por linha (compila com o tipo do #3)

  python w8a32.py                     # tabela de erro por variante
  python w8a32.py --emit-deq --emit   # gera os artefatos

Referências (lista completa em quantizacao/w8a32/IMPLEMENTACAO.md, seção "Referências"):
  [Wu20]   Wu et al., "Integer Quantization for Deep Learning Inference: Principles and Empirical
           Evaluation", arXiv:2004.09602, 2020.
  [Nag21]  Nagel et al., "A White Paper on Neural Network Quantization", arXiv:2106.08295, 2021.
  [Kri18]  Krishnamoorthi, "Quantizing deep convolutional networks for efficient inference: A
           whitepaper", arXiv:1806.08342, 2018.
  [Jac18]  Jacob et al., "Quantization and Training of Neural Networks for Efficient
           Integer-Arithmetic-Only Inference", CVPR 2018.
  [Nag19]  Nagel et al., "Data-Free Quantization Through Weight Equalization and Bias Correction",
           ICCV 2019, arXiv:1906.04721.
  [Ban19]  Banner et al., "Post-training 4-bit quantization of convolutional networks for
           rapid-deployment", NeurIPS 2019, arXiv:1810.05723.
  [Fra23]  Frantar et al., "GPTQ: Accurate Post-Training Quantization for Generative Pre-trained
           Transformers", ICLR 2023, arXiv:2210.17323.
  [Fer22]  Ferraro et al., "Computational Optimization of Image-Based Reinforcement Learning for
           Robotics", Sensors 22(19):7382, 2022.
"""

import hashlib
import json
import os
import re
import subprocess
import sys

import numpy as np

from weights import ACTIVATIONS, APP_SRC, BALANCER, ROOT, forward, load_checkpoint, load_reference

SRC = os.path.join(APP_SRC, "checkpoint.h")
ARTEFATOS = os.path.join(ROOT, "quantizacao", "artefatos")
CALIB_SEED0, CALIB_EPISODES = 30_000, 10  # seeds de calibração (CLAUDE.md: 30000+, nunca as de avaliação)
VARIANTS = [(bits, gran, "max") for bits in (8, 6, 4) for gran in ("row", "tensor")] + \
           [(bits, "row", "gptq_bc") for bits in (8, 6, 4)]

# Um bloco de parâmetros de densa, de "namespace weights|biases {" até a linha do Instance (contrato §4).
BLOCK = r"namespace {} \{{.*?parameters = \{{parameters_memory::container\}};"
MEMORY_NS = re.compile(r"namespace parameters_memory \{.*?\(float\*\)memory\}; *\n\s*\}", re.S)
FLOAT_MEMORY = re.compile(r"(constexpr float memory\[\] = \{)[^}]*(\};)")
CAPABILITY = "nn::capability::Forward<true, true>"
QTYPE = "RL_TOOLS_NAMESPACE_WRAPPER ::rl_tools::nn::parameters::QuantizedW8A32"


def quantize(W, bits=8, gran="row"):
    """Método max. Simétrica: s = max|W| / Q (por linha ou do tensor), q = clip(rint(W / s), -Q, Q).

    Técnica: "scale quantization" com "max calibration", faixa restrita [−Q, Q] e granularidade por
    canal de saída, a recomendação para pesos int8 de [Wu20] §6.
      - s = max|W| / Q: [Wu20] §3.1.2 Eq. 6 (lá s = Q/α, o inverso) e §3.4 "Max"; [Nag21] §3.1 "Min-max".
      - q = clip(round(W/s), −Q, Q), sem o −128: [Wu20] §3.1.2 Eq. 7; simétrica sem zero-point:
        [Nag21] §2.2.1 e §2.4.1; [Jac18] §3.1 também restringe os pesos a [−127, 127].
      - por linha (per-channel): [Wu20] §3.2 e §4.1; [Nag21] §2.4.2; [Kri18].
      - rint (empate para o par, IEEE 754): escolha deste projeto; os artigos só dizem "round to nearest".

    O q é calculado com o s já em float32 (o valor gravado), então |W − s·q| ≤ s/2 vale para ele
    (escolha deste projeto).
    """
    Q = 2 ** (bits - 1) - 1
    W = np.asarray(W, dtype=np.float64)
    m = np.abs(W).max(axis=1) if gran == "row" else np.full(len(W), np.abs(W).max())
    s = np.where(m > 0, m / Q, 1.0).astype(np.float32)  # linha toda zero: s = 1, q = 0
    q = np.clip(np.rint(W / s.astype(np.float64)[:, None]), -Q, Q).astype(np.int8)
    return q, s


def dequantize(q, s):
    """W_deq = float32(s) · float32(q), em float32 (contrato §4).

    Desquantização: [Wu20] §3.1.2 Eq. 8; [Nag21] §2.2.1. O artefato deq é a "quantization
    simulation" / fake quant de [Nag21] §2.3 e [Jac18] §3, aqui usada como oráculo do kernel.
    """
    return s[:, None] * q.astype(np.float32)


def calibration_inputs(layers, seed0=CALIB_SEED0, episodes=CALIB_EPISODES):
    """Entradas de cada camada (float64 [N, IN]) nos rollouts da política float.

    Conjunto de calibração da PTQ: [Wu20] §3.4 e [Nag21] §3; [Fer22] §2.8.1 calibra uma política de
    RL com amostras do treino. Aqui as amostras vêm de rollouts da própria política float, nas seeds
    de calibração (30000+), separadas das de avaliação (10000+).
    """
    sys.path.insert(0, BALANCER)
    import evaluate as ev

    obs = []

    def ctrl(o):
        obs.append(np.asarray(o, dtype=np.float32))
        return forward(layers, o)[0]

    ev.evaluate(ctrl, episodes, seed0)
    xs, x = [], np.array(obs)
    for W, b, act in layers:
        xs.append(x.astype(np.float64))
        x = ACTIVATIONS[act](x @ W.T + b).astype(np.float32)
    return xs


def gptq(W, bits, X, damp=0.01):
    """GPTQ: quantiza coluna a coluna e joga o erro de cada coluna nas seguintes, pesado por H⁻¹
    (H = XᵀX), para minimizar ‖X·Wᵀ − X·Ŵᵀ‖². Escalas do método max.

    Técnica: [Fra23] Algoritmo 1 (ordem fixa das colunas, fator de Cholesky de H⁻¹, amortecimento
    de 1 % da média da diagonal de H). A atualização ótima dos pesos restantes,
    w ← w − δ_c·[H⁻¹]_{c,:} / [H⁻¹]_{c,c}, vem do Optimal Brain Surgeon [Has92], adaptado à
    quantização no OBQ [Fra22]. Sem os blocos "lazy batch" do artigo: com IN ≤ 32, o laço simples basta.
    """
    _, s = quantize(W, bits, "row")
    Q, s64 = 2 ** (bits - 1) - 1, s.astype(np.float64)[:, None]
    H = X.T @ X
    H += damp * np.mean(np.diag(H)) * np.eye(len(H))  # amortecimento: H inversível e bem condicionada
    U = np.linalg.cholesky(np.linalg.inv(H)).T  # fator superior de H⁻¹, como no artigo
    W = np.asarray(W, dtype=np.float64).copy()
    q = np.zeros(W.shape, dtype=np.int8)
    for c in range(W.shape[1]):
        q[:, c] = np.clip(np.rint(W[:, c] / s64[:, 0]), -Q, Q)
        e = (W[:, c] - s64[:, 0] * q[:, c]) / U[c, c]
        W[:, c + 1:] -= np.outer(e, U[c, c + 1:])
    return q, s


def bias_correction(W, q, s, b, X):
    """b' = b + (W − s·q)·E[x]: zera o erro médio da saída da camada nas entradas de calibração.

    Técnica: bias correction, na versão empírica (E[x] medido nos dados), de [Nag19] e [Ban19].
    Motivação: [Jac18] §2.4, erro com média não nula "acts as an overall bias [...] which must be
    avoided"; na td3_s0 é o offset da camada de saída (IMPLEMENTACAO.md, seção #2b).
    """
    return (b + (W.astype(np.float64) - dequantize(q, s)) @ X.mean(axis=0)).astype(np.float32)


def variant(layers, bits, gran, metodo, xs=None):
    """[(q, s, b)] por camada; b = None quando o bias da origem fica intacto (método max).

    gptq_bc = GPTQ [Fra23] seguido de bias correction [Nag19] sobre o Ŵ do GPTQ.
    """
    if metodo == "max":
        return [(*quantize(W, bits, gran), None) for W, _, _ in layers]
    out = []
    for (W, b, _), X in zip(layers, xs):
        q, s = gptq(W, bits, X)
        out.append((q, s, bias_correction(W, q, s, b, X)))
    return out


def _hex(a):
    """Hexfloat exato no formato do RLtools: 0X1.858E4CP-3f."""
    out = []
    for v in np.asarray(a, dtype=np.float32).ravel():
        mant, exp = float(v).hex().split("p")
        out.append((mant.rstrip("0").rstrip(".") + "p" + exp).upper() + "f")
    return ", ".join(out)


def _sub_blocks(text, name, fn):
    """Aplica fn(bloco, i) aos 3 blocos `namespace <name>` das densas, em ordem (camadas 0, 1, 2)."""
    i = iter(range(3))
    out, n = re.subn(BLOCK.format(name), lambda m: fn(m.group(0), next(i)), text, flags=re.S)
    assert n == 3, n
    return out


def _set_memory(blk, values):
    return FLOAT_MEMORY.sub(lambda m: m.group(1) + _hex(values) + m.group(2), blk, count=1)


def _emit_biases(text, qs):
    """Troca o memory[] dos biases pelos corrigidos; sem correção (b = None) o texto não muda."""
    if all(b is None for _, _, b in qs):
        return text
    return _sub_blocks(text, "biases", lambda blk, i: _set_memory(blk, qs[i][2]))


def emit_deq(text, qs):
    """Checkpoint float com os pesos trocados por s·q (e os bias corrigidos, se houver)."""
    text = _sub_blocks(text, "weights", lambda blk, i: _set_memory(blk, dequantize(*qs[i][:2])))
    return _emit_biases(text, qs)


def emit_w8a32(text, qs):
    """Transformação de texto do contrato §4: include, capability e blocos de pesos int8 + escala.

    Por texto porque o persist do RLtools não grava int8 (get_type_string não aceita int8_t e
    `ss << int8` imprime caractere). O kernel do #4 faz y = s·Σ q·x + b, com a escala fora da soma,
    como em [Nag21] §2.1 e §2.4.2 (per-channel "without requiring rescaling").
    """

    def block(blk, i):
        q, s, _ = qs[i]
        ns = MEMORY_NS.search(blk).group(0)
        values = (FLOAT_MEMORY.sub(lambda m: "constexpr int8_t memory[] = {" + ", ".join(map(str, q.ravel())) + "};", ns)
                  .replace("namespace parameters_memory", "namespace values_memory")
                  .replace("Specification<float,", "Specification<int8_t,")
                  .replace("(float*)memory", "(int8_t*)memory"))
        scales = (_set_memory(ns, s)
                  .replace("namespace parameters_memory", "namespace scales_memory")
                  .replace(f"Shape<unsigned long, {q.shape[0]}, {q.shape[1]}>", f"Shape<unsigned long, {q.shape[0]}>"))
        indent = re.search(r"\n([ \t]*)namespace parameters_memory", blk).group(1)
        blk = blk.replace(ns, values + "\n" + indent + scales)
        return (blk.replace("parameters_memory::", "values_memory::")
                .replace("Plain::Instance<PARAMETER_SPEC>", "QuantizedW8A32::Instance<PARAMETER_SPEC>")
                .replace("{values_memory::container}", "{values_memory::container, scales_memory::container}"))

    assert text.count(CAPABILITY) == 5, text.count(CAPABILITY)  # 3 densas, MLP, modelo
    text = _emit_biases(text, qs).replace(CAPABILITY, f"nn::capability::Forward<true, true, {QTYPE}>")
    return "#include <rl_tools/nn/parameters/quantized_w8a32.h>\n" + _sub_blocks(text, "weights", block)


def weight_error(layers, qs):
    """max |W − s·q| e max |W − s·q| / s, em float64, com o s gravado."""
    e = [np.abs(W.astype(np.float64) - s.astype(np.float64)[:, None] * q) for (W, _, _), (q, s, _) in zip(layers, qs)]
    rel = [ei / s.astype(np.float64)[:, None] for ei, (_, s, _) in zip(e, qs)]
    return {"max_abs": max(float(x.max()) for x in e), "max_rel_escala": max(float(x.max()) for x in rel)}


def manifest(id, tipo, layers, qs=None, bits=None, gran=None, metodo=None):
    n_w = sum(W.size for W, _, _ in layers)
    n_b = sum(b.size for _, b, _ in layers)
    fork = None
    if tipo == "w8a32":
        fork = subprocess.run(["git", "-C", os.path.join(ROOT, "rl-tools"), "rev-parse", "HEAD"],
                              capture_output=True, text=True, check=True).stdout.strip()
    return {
        "id": id,
        "tipo": tipo,
        "define": "POLICY_W8A32" if tipo == "w8a32" else None,
        "origem": {"run": "td3_s0", "sha1": hashlib.sha1(open(SRC, "rb").read()).hexdigest()[:12]},
        "quantizacao": {"bits": bits, "granularidade": gran, "metodo": metodo} if qs else None,
        "calibracao": {"seed0": CALIB_SEED0, "episodios": CALIB_EPISODES} if metodo == "gptq_bc" else None,
        "bytes_parametros": n_w + 8 * n_b if tipo == "w8a32" else 4 * (n_w + n_b),  # int8 + escalas + bias
        "erro_pesos": weight_error(layers, qs) if qs else {"max_abs": 0.0, "max_rel_escala": 0.0},
        "gerado_por": "quantizacao/ptq/w8a32.py",
        "rltools_fork": fork,
    }


def write_artifact(id, text, man, root=ARTEFATOS):
    d = os.path.join(root, id)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "checkpoint.h"), "w") as f:
        f.write(text)
    with open(os.path.join(d, "artefato.json"), "w") as f:
        json.dump(man, f, indent=2, ensure_ascii=False)
        f.write("\n")
    print(f"{id:20} {man['bytes_parametros']:5} B  {d}")


def _id(tipo, bits, gran, metodo):
    return f"{tipo}_b{bits}_{gran}" + ("_gptq" if metodo == "gptq_bc" else "")


def _table(layers, xs):
    x, _ = load_reference()
    y = forward(layers, x)
    print(f"{'variante':18}{'max|W−sq|/s':>13}{'max|W−sq|':>12}{'max|Δa| ref':>13}")
    for bits, gran, metodo in VARIANTS:
        qs = variant(layers, bits, gran, metodo, xs)
        err = weight_error(layers, qs)
        deq = [(dequantize(q, s), b if bq is None else bq, a) for (q, s, bq), (_, b, a) in zip(qs, layers)]
        da = np.abs(forward(deq, x) - y).max()
        print(f"{_id('deq', bits, gran, metodo)[4:]:18}{err['max_rel_escala']:13.4f}{err['max_abs']:12.2e}{da:13.2e}")


if __name__ == "__main__":
    args = sys.argv[1:]
    text, layers = open(SRC).read(), load_checkpoint(SRC)
    xs = calibration_inputs(layers)
    if not args:
        _table(layers, xs)
    if "--emit-deq" in args:
        write_artifact("float", text, manifest("float", "float", layers))
        for bits, gran, metodo in VARIANTS:
            qs = variant(layers, bits, gran, metodo, xs)
            id = _id("deq", bits, gran, metodo)
            write_artifact(id, emit_deq(text, qs), manifest(id, "deq", layers, qs, bits, gran, metodo))
    if "--emit" in args:
        for metodo in ("max", "gptq_bc"):
            qs = variant(layers, 8, "row", metodo, xs)
            id = _id("w8a32", 8, "row", metodo)
            write_artifact(id, emit_w8a32(text, qs), manifest(id, "w8a32", layers, qs, 8, "row", metodo))
