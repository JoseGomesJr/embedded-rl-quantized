import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from controle import ARTIFACTS_DIR, load_policy
from train_td3 import write_reference

REFERENCE_SEED = 20000
REFERENCE_SIZE = 32
RLTOOLS_VERSION = "2.2.1"
THRESHOLD = 1e-5

class REFERENCE_CREATOR:
    def __init__(self, artifact_dir):
        self.artifact_dir = artifact_dir
        self.output = os.path.join(artifact_dir, "reference.h")

    def create(self):
        # The float policy drives the episode, the artifact answers the same observations.
        manifest, policy = load_policy(self.artifact_dir)
        float_manifest, float_policy = load_policy(os.path.join(ARTIFACTS_DIR, "float"))
        write_reference(self.output, float_policy, seed=REFERENCE_SEED, run=manifest["origem"]["run"],
                        rltools_version=RLTOOLS_VERSION, n=REFERENCE_SIZE, action_fn=policy, artifact=manifest["id"])
        print(f"-> {self.output}")

    def read_array(self, path, name):
        # Values between "name[...] = {" and "};".
        with open(path) as file:
            text = file.read()
        start = text.index("{", text.index(f" {name}["))
        end = text.index("}", start)
        values = []
        for value in text[start + 1:end].split(","):
            value = value.strip()
            if value != "":
                values.append(float(value.rstrip("f")))
        return np.array(values, np.float32)

    def check(self, path):
        # Compares the generated reference.h with another one.
        is_ok = True
        for name in ["input", "output"]:
            generated = self.read_array(self.output, name)
            expected = self.read_array(path, name)
            diff = np.abs(generated - expected)
            print(f"{name}: idênticos={np.array_equal(generated, expected)}, média |Δ| = {diff.mean():.3e}, "
                  f"máx |Δ| = {diff.max():.3e}")
            if diff.max() >= THRESHOLD:
                is_ok = False
        return is_ok


def main():
    ap = argparse.ArgumentParser(description="Gera o reference.h de um artefato de política (#7)")
    ap.add_argument("artifact", help="diretório quantizacao/artefatos/<id>")
    ap.add_argument("--conferir", metavar="REFERENCE_H", help="compara o gerado com outro reference.h")
    args = ap.parse_args()

    reference = REFERENCE_CREATOR(args.artifact)
    reference.create()
    if args.conferir != None and not reference.check(args.conferir):
        raise SystemExit("reference.h gerado NÃO bate com o de referência")


if __name__ == "__main__":
    main()
