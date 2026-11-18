"""Compara, em malha fechada e de forma pareada, os artefatos deq_b8_row, deq_b8_row_gptq e float.

  python quantizacao/resultados/deq_row_x_gptq/comparar.py [--episodios 300] [--seed 10000]

Cada artefato roda com o kernel do firmware (CheckpointPolicy com arm_opt=True) nos MESMOS
episódios. O .so é compilado numa pasta temporária, para não sujar quantizacao/artefatos/.
"""

import argparse
import math
import os
import shutil
import sys
import tempfile

import numpy as np
from scipy.stats import binomtest, wilcoxon

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "sim", "balancer"))
import evaluate as ev  # noqa: E402

IDS = ["float", "deq_b8_row", "deq_b8_row_gptq"]
METRICAS = ["return", "rms_theta_deg", "final_abs_x", "mean_abs_a"]


def rodar(id, episodios, seed, tmp):
    d = os.path.join(tmp, id)
    os.makedirs(d)
    shutil.copy(os.path.join(ROOT, "quantizacao", "artefatos", id, "checkpoint.h"), d)
    _, eps, _ = ev.evaluate(ev.CheckpointPolicy(os.path.join(d, "checkpoint.h"), arm_opt=True), episodios, seed)
    return {k: np.array([e[k] for e in eps], dtype=float) for k in ["success"] + METRICAS}


def comparar(a, b, na, nb):
    sa, sb = a["success"].astype(bool), b["success"].astype(bool)
    n10, n01 = int((sa & ~sb).sum()), int((~sa & sb).sum())
    p = binomtest(n10, n10 + n01, 0.5).pvalue if n10 + n01 else 1.0
    print(f"\n{na} × {nb}")
    print(f"  sucesso        {sa.mean():.3f} × {sb.mean():.3f}  Δ {100 * (sa.mean() - sb.mean()):+.1f} p.p.  "
          f"(só {na}: {n10}, só {nb}: {n01}, ambos: {int((sa & sb).sum())}, nenhum: {int((~sa & ~sb).sum())}; "
          f"McNemar exato p = {p:.4f})")
    for k in METRICAS:
        d = a[k] - b[k]
        ic = 1.96 * d.std(ddof=1) / math.sqrt(len(d))
        pw = wilcoxon(a[k], b[k]).pvalue if np.any(d != 0) else 1.0
        print(f"  {k:14} {a[k].mean():8.3f} × {b[k].mean():8.3f}  Δ {d.mean():+8.3f} ± {ic:.3f} (IC 95 %)  Wilcoxon p = {pw:.4f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodios", type=int, default=300)
    ap.add_argument("--seed", type=int, default=10_000)
    args = ap.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        r = {id: rodar(id, args.episodios, args.seed, tmp) for id in IDS}
    comparar(r["deq_b8_row"], r["deq_b8_row_gptq"], "row", "gptq")
    comparar(r["deq_b8_row"], r["float"], "row", "float")
    comparar(r["deq_b8_row_gptq"], r["float"], "gptq", "float")
