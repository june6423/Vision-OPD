"""Split the Table W norm of a pair into two parts: the keys that are F32 in the directory --f32-keys-from, and the other keys.

For each pair X-Y (Y is the first directory): norm_all on the matched keys (the key set of tables.model_norms),
norm_ex_f32 on the matched keys outside the F32 key set, and norm_f32 on the matched keys in the F32 key set.
Each tensor is cast to F32 before the subtraction. The script checks norm_all^2 = norm_ex_f32^2 + norm_f32^2.

Usage: python scripts/muon1/w_split.py --f32-keys-from <B dir> --pair O_M-B <B dir> <O_M dir> [--pair ...] --out <json>
"""

import argparse
import glob
import json
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "repro2"))
import tables as T  # noqa: E402


def index(d):
    """canonical key -> (key, file, dtype); the dtype comes from the safetensors header."""
    from safetensors import safe_open

    idx = {}
    for f in sorted(glob.glob(os.path.join(d, "*.safetensors"))):
        with safe_open(f, "pt") as h:
            for k in h.keys():
                idx[T.canonical_key(k)] = (k, f, str(h.get_slice(k).get_dtype()))
    return idx


def split(first, second, f32_keys):
    import torch
    from safetensors import safe_open

    common = sorted(set(first) & set(second))
    sq = {"ex": 0.0, "f32": 0.0}
    n = {"ex": 0, "f32": 0}
    for c in common:
        (k1, f1, _), (k2, f2, _) = first[c], second[c]
        with safe_open(f1, "pt") as h1, safe_open(f2, "pt") as h2:
            t1, t2 = h1.get_tensor(k1).float(), h2.get_tensor(k2).float()
        if t1.shape != t2.shape:
            raise SystemExit(f"w_split: shape differs for {k1} {tuple(t1.shape)} and {k2} {tuple(t2.shape)}")
        part = "f32" if c in f32_keys else "ex"
        sq[part] += float(torch.sum((t2 - t1).double() ** 2))
        n[part] += 1
    all_sq = sq["ex"] + sq["f32"]
    return {"matched": len(common), "keys_ex_f32": n["ex"], "keys_f32": n["f32"],
            "norm_all": math.sqrt(all_sq), "norm_ex_f32": math.sqrt(sq["ex"]), "norm_f32": math.sqrt(sq["f32"])}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pair", nargs=3, action="append", required=True, metavar=("NAME", "FIRST_DIR", "SECOND_DIR"))
    p.add_argument("--f32-keys-from", required=True, help="directory whose F32 keys define the key set of every pair")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    f32_keys = {c for c, v in index(a.f32_keys_from).items() if v[2] == "F32"}
    res = {}
    for name, d1, d2 in a.pair:
        first, second = index(d1), index(d2)
        r = split(first, second, f32_keys)
        r["f32_key_names"] = sorted(first[c][0] for c in f32_keys if c in first and c in second)
        sq_sum = r["norm_ex_f32"] ** 2 + r["norm_f32"] ** 2
        r["sum_of_squares_rel_diff"] = abs(r["norm_all"] ** 2 - sq_sum) / max(r["norm_all"] ** 2, 1e-300)
        r["sum_of_squares_pass"] = r["sum_of_squares_rel_diff"] <= 1e-6
        res[name] = r
        print(name, {k: v for k, v in r.items() if k != "f32_key_names"})
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)
    if not all(r["sum_of_squares_pass"] for r in res.values()):
        raise SystemExit("w_split: norm_all^2 differs from the sum of the two parts")


if __name__ == "__main__":
    main()
