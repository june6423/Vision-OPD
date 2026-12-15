"""Add to SETUP.json: the sha256 of the base-run files that S5 reads (--base-out), or the optimizer
parameter lists of the training (--optim-params)."""

import argparse
import glob
import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor

BASE_PATTERNS = [
    "CONFIG.yaml", "train_metrics.jsonl", "UPDATE_NORMS.tsv", "prompts/P.json",
    "evals/B/judge/*/*.jsonl", "evals/P/judge/*/*.jsonl", "evals/O/judge/*/*.jsonl",
    "evalsteps/*/judge/*/*.jsonl", "rollouts/*.jsonl", "O/*",
    "evals/O_M/judge/*/*.jsonl", "O_M/*",  # layout of a muon1 run
]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--setup", required=True)
    p.add_argument("--base-out")
    p.add_argument("--base-key", default="base_run", help="key of the base-run files in SETUP.json")
    p.add_argument("--optim-params")
    a = p.parse_args()
    with open(a.setup) as f:
        setup = json.load(f)
    if a.base_out:
        paths = sorted(q for pat in BASE_PATTERNS for q in glob.glob(os.path.join(a.base_out, pat)) if os.path.isfile(q))
        with ProcessPoolExecutor(max_workers=8) as pool:
            digests = list(pool.map(sha256, paths, chunksize=8))
        setup[a.base_key] = {
            "dir": a.base_out,
            "files": [{"path": os.path.relpath(q, a.base_out), "bytes": os.path.getsize(q), "sha256": d}
                      for q, d in zip(paths, digests)],
        }
        print(f"base run: {len(paths)} files")
    if a.optim_params:
        with open(a.optim_params) as f:
            lists = json.load(f)
        setup["optimizer_params"] = {"muon_count": len(lists["muon"]), "adamw_count": len(lists["adamw"]), **lists}
        print(f"optimizer: Muon {len(lists['muon'])}, AdamW {len(lists['adamw'])}")
    with open(a.setup, "w") as f:
        json.dump(setup, f, indent=1)


if __name__ == "__main__":
    main()
