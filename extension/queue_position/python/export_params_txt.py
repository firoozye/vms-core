"""Export fitted model parameters (params.json from estimators.py) as plain text.

The OCaml benchmark reads this format so it needs no JSON library and can be
compiled on the cluster with a bare OCaml toolchain. One line per array:

    <model> <key> <rows> <cols> v1 v2 ...    (vectors: rows = 1; scalars: 1 1)

Usage: python export_params_txt.py params.json params.txt
"""

import json
import sys

import numpy as np

KEYS = {
    "table": ["x_bins", "dq_bins", "dist_bins", "table"],
    "logistic": ["mu", "sd", "w", "c"],
    "rff64": ["mu", "sd", "W", "b", "w", "c"],
    "mlp16": ["mu", "sd", "W1", "b1", "W2", "b2"],
    "print_logistic": ["mu", "sd", "w", "c"],
    "print_mlp16": ["mu", "sd", "W1", "b1", "W2", "b2"],
}


def main(src, dst):
    data = json.load(open(src))
    models = data["models"]
    if "prints" in data:
        for k, v in data["prints"].items():
            models[f"print_{k}"] = v
    with open(dst, "w") as f:
        for name, keys in KEYS.items():
            if name not in models:
                continue
            for k in keys:
                a = np.atleast_2d(np.asarray(models[name][k], dtype=float))
                vals = " ".join(repr(float(x)) for x in a.ravel())
                f.write(f"{name} {k} {a.shape[0]} {a.shape[1]} {vals}\n")
    print(f"wrote {dst}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
