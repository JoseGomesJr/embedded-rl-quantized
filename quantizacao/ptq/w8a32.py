"""Quantizador e emissor W8A32 (#2). Teoria e decisões: quantizacao/w8a32/IMPLEMENTACAO.md.

Lê o checkpoint.h float da política (o mesmo do firmware), quantiza os pesos das 3 densas e emite
artefatos de política (contrato §2-§5) em quantizacao/artefatos/<id>/:

  float                         cópia da origem
  deq_b8_{row,tensor}           método max: checkpoint float com W = s·q (o modelo quantizado no kernel float)
  deq_b8_row_gptq               método gptq_bc: GPTQ + bias correction, calibrado nas seeds 30000+
  w8a32_b8_row[_gptq]           pesos int8 + escala float por linha (compila com o tipo do #3)

  python w8a32.py                     # tabela de erro por variante
  python w8a32.py --emit-deq --emit   # gera os artefatos

Referências (lista completa em quantizacao/w8a32/IMPLEMENTACAO.md, seção "Referências").
O método max É o esquema de pesos int8 dos frameworks; por isso ele cita os frameworks, e os
artigos ficam para o que é próprio desta metodologia (gptq_bc e a calibração).
Frameworks (documentação e código, acesso em 18/11/2026):
  [LiteRT]  Google, "LiteRT 8-bit quantization specification" e "Post-training quantization",
            ai.google.dev/edge/litert/models/{quantization_spec,post_training_quantization}.
  [TFLsrc]  TensorFlow, tensorflow/lite/kernels/internal/reference/portable_tensor_utils.cc
            (PortableSymmetricQuantizeFloats) e cppmath.h (TfLiteRound = std::round).
  [PyT]     PyTorch, torch/ao/quantization/{observer,qconfig}.py e
            aten/src/ATen/native/quantized/AffineQuantizerBase.cpp (quantize_val, std::nearbyint).
  [TAO]     PyTorch torchao, torchao/quantization/quant_api.py (Int8WeightOnlyConfig).
Base, com revisão por pares:
  [Has25]  Hasanpour, Fafoutis e Roveri, "A Survey of Quantization Techniques in Embedded AI
           Toolchains", IEEE AIoT 2025, DOI 10.1109/AIoT66900.2025.00079.
  [Li24]   Li et al., "Contemporary Advances in Neural Network Quantization: A Survey", IJCNN 2024,
           DOI 10.1109/IJCNN60899.2024.10650109.
  [Jac18]  Jacob et al., "Quantization and Training of Neural Networks for Efficient
           Integer-Arithmetic-Only Inference", CVPR 2018, arXiv:1712.05877 (a origem do esquema,
           citada pela própria [LiteRT]).
  [GN98]   Gray e Neuhoff, "Quantization", IEEE Trans. Information Theory 44(6), 1998.
Metodologia própria (gptq_bc e calibração):
  [Fra23]  Frantar et al., "GPTQ: Accurate Post-Training Quantization for Generative Pre-trained
           Transformers", ICLR 2023, arXiv:2210.17323.
  [Fra22]  Frantar, Singh e Alistarh, "Optimal Brain Compression: A Framework for Accurate Post-Training
           Quantization and Pruning" (OBQ), NeurIPS 2022, arXiv:2208.11580.
  [Nag19]  Nagel et al., "Data-Free Quantization Through Weight Equalization and Bias Correction",
           ICCV 2019, arXiv:1906.04721.
  [Nag20]  Nagel et al., "Up or Down? Adaptive Rounding for Post-Training Quantization"
           (AdaRound), ICML 2020, arXiv:2004.10568.
PTQ em políticas de RL:
  [Kri22]  Krishnan et al., "QuaRL: Quantization for Fast and Environmentally Sustainable
           Reinforcement Learning", TMLR, 2022, arXiv:1910.01055.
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
BITS, Q = 8, 127  # só int8, o que vai para a placa: q em [−127, 127], como no [LiteRT]
VARIANTS = [("row", "max"), ("tensor", "max"), ("row", "gptq_bc")]  # (granularidade, método)

# Um bloco de parâmetros de densa, de "namespace weights|biases {" até a linha do Instance (contrato §4).
BLOCK = r"namespace {} \{{.*?parameters = \{{parameters_memory::container\}};"
MEMORY_NS = re.compile(r"namespace parameters_memory \{.*?\(float\*\)memory\}; *\n\s*\}", re.S)
FLOAT_MEMORY = re.compile(r"(constexpr float memory\[\] = \{)[^}]*(\};)")
CAPABILITY = "nn::capability::Forward<true, true>"
QTYPE = "RL_TOOLS_NAMESPACE_WRAPPER ::rl_tools::nn::parameters::QuantizedW8A32"


def quantize(W, gran="row"):
    """Método max. Simétrica: s = max|W| / 127 (por linha ou do tensor), q = clip(rint(W / s), −127, 127).

    É o esquema de pesos int8 do LiteRT e do PyTorch, aplicado pós-treino (PTQ), peça a peça:
      - quantizador uniforme, Ŵ = s·q: [Li24] §II-A Eq. 1 e [Has25] §III Eq. 1–2, com Z = 0.
      - simétrico, zero-point 0: [LiteRT] "Weights are symmetric: forced to have zero-point equal
        to 0"; [PyT] per_channel_symmetric; [Has25] §VI ("quantize weights symmetrically").
      - faixa [−127, 127], sem o −128, e s = max|W| / 127: [LiteRT] ("[-127, 127]") e [TFLsrc]
        (kScale = 127, scaling_factor = range / kScale); [PyT] ..._range_neg_127_to_127.
      - uma escala por linha (neurônio de saída): [LiteRT] FULLY_CONNECTED, pesos "per-axis
        (dim = 0)"; [PyT] x86/fbgemm; [TAO] PerRow(); [Has25] §III.
      - tensor/linha toda zero → escala 1, q = 0: igual a [TFLsrc] e [PyT].
      - rint (empate para o par): igual a [PyT] (std::nearbyint); [TFLsrc] usa std::round (empate
        para longe do zero). Nos pesos da td3_s0 os dois dão o mesmo q (test_max_igual_litert).

    O q é calculado com o s já em float32 (o valor gravado), então |W − s·q| ≤ s/2 vale para ele.
    """
    W = np.asarray(W, dtype=np.float64)
    m = np.abs(W).max(axis=1) if gran == "row" else np.full(len(W), np.abs(W).max())
    s = np.where(m > 0, m / Q, 1.0).astype(np.float32)  # linha toda zero: s = 1, q = 0
    q = np.clip(np.rint(W / s.astype(np.float64)[:, None]), -Q, Q).astype(np.int8)
    return q, s


def dequantize(q, s):
    """W_deq = float32(s) · float32(q), em float32 (contrato §4).

    Desquantização: [Has25] §III Eq. 2 com z = 0. O artefato deq é a quantização simulada (fake
    quant, [Has25] §III); [Kri22] §3.2 mede o efeito da PTQ em políticas de RL do mesmo jeito
    (quantiza e desquantiza). Usá-lo também como oráculo do kernel é escolha deste projeto.
    """
    return s[:, None] * q.astype(np.float32)


def calibration_inputs(layers, seed0=CALIB_SEED0, episodes=CALIB_EPISODES):
    """Entradas de cada camada (float64 [N, IN]) nos rollouts da política float.

    Conjunto de calibração da PTQ: [Fer22] §2.8.1 calibra uma política de
    RL com amostras aleatórias do treino (1000 imagens, §3.3). Aqui as amostras vêm de rollouts da
    própria política float, nas seeds de calibração (30000+), separadas das de avaliação (10000+).
    São ≈ 10000 obs; o [Fra23] §5 calibra com 128 amostras, o [Fra22] §6 com 1024 e o [LiteRT]
    recomenda ~100–500 para a PTQ full integer.

    As entradas de TODAS as camadas vêm do modelo float, e não do modelo já parcialmente
    quantizado. É a compressão independente por camada do [Fra22] §2 ("independent compression of
    each layer", com o problema ‖W X − Ŵ X‖² do §3) e o mesmo princípio da bias correction do
    [Nag19] §4.2.1, que tira o E[x] do modelo FP32. O [Fra23] §5 e o AdaRound [Nag20] §3.3 fazem o
    contrário (entradas quantizadas), porque a versão independente "does not account for the
    quantization error introduced due to the previous layers" (no AdaRound, Tab. 4: ResNet18 sobe de
    66,56 % para 68,37 %). O [Fra22] responde que, corrigidas as estatísticas básicas, a versão
    independente "performs on par to sequential ones for uniform quantization" (§2; §6 em 4 e 3
    bits), e que a sequencial obriga a refazer tudo "whenever we wish to change compression
    parameters of one layer" (§2). Mantemos a independente porque:
    o critério de qualidade é a fidelidade ao float (IMPLEMENTACAO.md, #2b); todas as variantes
    usam o mesmo X, então a comparação fica limpa e determinística; e é o mesmo princípio da
    bias correction. A versão sequencial fica como refinamento possível.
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


def gptq(W, X, damp=0.01):
    """GPTQ: quantiza coluna a coluna e joga o erro de cada coluna nas seguintes, pesado por H⁻¹
    (H = XᵀX), para minimizar ‖X·Wᵀ − X·Ŵᵀ‖². Escalas do método max.

    Técnica: [Fra23] §4 e Algoritmo 1: ordem fixa das colunas (Step 1: a ordem gulosa ganha pouco
    sobre uma ordem arbitrária), fator superior de Cholesky de H⁻¹ (Step 3), amortecimento de 1 % da
    média da diagonal de H (Step 3). O artigo usa H = 2XXᵀ; o fator 2 não muda o resultado. A
    atualização ótima dos pesos restantes, w ← w − δ_c·[H⁻¹]_{c,:} / [H⁻¹]_{c,c}, vem do OBQ [Fra22]
    (que a deriva do Optimal Brain Surgeon). Sem os blocos "lazy batch" do
    artigo: com IN ≤ 32, o laço simples basta.

    Grade: o [Fra23] §5 usa a grade assimétrica min-max por linha; aqui é a grade simétrica do
    método max. O §3 do artigo assume a grade "fixed before the process", então o algoritmo vale
    para qualquer grade fixa. O X vem do modelo float (ver calibration_inputs).
    """
    _, s = quantize(W, "row")
    s64 = s.astype(np.float64)[:, None]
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

    Técnica: bias correction de [Nag19] §4.2, Eq. 16–17: com ε = Ŵ − W, E[ỹ] = E[y] + ε·E[x], e o
    ε·E[x] é subtraído do bias. Versão empírica, com E[x] medido nos dados: [Nag19] §3.2 Eq. 1 e
    §4.2.1 ("in case data is available"). Nenhum framework faz isso no fluxo padrão.
    Motivação: [Nag19] §4.2 (o erro de quantização tem média não nula e desloca a saída); na td3_s0
    é o offset da camada de saída (IMPLEMENTACAO.md, seção #2b).
    """
    return (b + (W.astype(np.float64) - dequantize(q, s)) @ X.mean(axis=0)).astype(np.float32)


def variant(layers, gran, metodo, xs=None):
    """[(q, s, b)] por camada; b = None quando o bias da origem fica intacto (método max).

    gptq_bc = GPTQ [Fra23] seguido de bias correction [Nag19] sobre o Ŵ do GPTQ. Nenhum dos artigos
    nem dos frameworks combina os dois; a combinação é deste projeto, justificada pelos resultados
    do #2b. O método max é a linha de base "como os frameworks fazem".
    """
    if metodo == "max":
        return [(*quantize(W, gran), None) for W, _, _ in layers]
    out = []
    for (W, b, _), X in zip(layers, xs):
        q, s = gptq(W, X)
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
    como em [Jac18] §2.2 Eq. 3–5 (o multiplicador M = S1·S2/S3 sai da soma inteira), o mesmo que o
    [LiteRT] assume ao dar ao bias a escala s_in·s_w. Como no [TAO] Int8WeightOnlyConfig, só os
    pesos são int8; ativações e bias ficam em float ([Has25] §VI: bias "int32 or float32").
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


def manifest(id, tipo, layers, qs=None, gran=None, metodo=None):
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
        "quantizacao": {"bits": BITS, "granularidade": gran, "metodo": metodo} if qs else None,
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


def _id(tipo, gran, metodo):
    return f"{tipo}_b{BITS}_{gran}" + ("_gptq" if metodo == "gptq_bc" else "")


def _table(layers, xs):
    x, _ = load_reference()
    y = forward(layers, x)
    print(f"{'variante':18}{'max|W−sq|/s':>13}{'max|W−sq|':>12}{'max|Δa| ref':>13}")
    for gran, metodo in VARIANTS:
        qs = variant(layers, gran, metodo, xs)
        err = weight_error(layers, qs)
        deq = [(dequantize(q, s), b if bq is None else bq, a) for (q, s, bq), (_, b, a) in zip(qs, layers)]
        da = np.abs(forward(deq, x) - y).max()
        print(f"{_id('deq', gran, metodo)[4:]:18}{err['max_rel_escala']:13.4f}{err['max_abs']:12.2e}{da:13.2e}")


if __name__ == "__main__":
    args = sys.argv[1:]
    text, layers = open(SRC).read(), load_checkpoint(SRC)
    xs = calibration_inputs(layers)
    if not args:
        _table(layers, xs)
    if "--emit-deq" in args:
        write_artifact("float", text, manifest("float", "float", layers))
        for gran, metodo in VARIANTS:
            qs = variant(layers, gran, metodo, xs)
            id = _id("deq", gran, metodo)
            write_artifact(id, emit_deq(text, qs), manifest(id, "deq", layers, qs, gran, metodo))
    if "--emit" in args:
        for metodo in ("max", "gptq_bc"):
            qs = variant(layers, "row", metodo, xs)
            id = _id("w8a32", "row", metodo)
            write_artifact(id, emit_w8a32(text, qs), manifest(id, "w8a32", layers, qs, "row", metodo))
