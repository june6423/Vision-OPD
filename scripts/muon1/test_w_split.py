"""Check scripts/muon1/w_split.py on small safetensors directories.

Run: python scripts/muon1/test_w_split.py
"""

import json
import math
import os
import subprocess
import sys
import tempfile

import torch
from safetensors.torch import save_file

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "repro2"))
import tables as T  # noqa: E402


def main():
    g = torch.Generator().manual_seed(0)
    w = torch.randn(8, 6, generator=g)
    a_log = torch.randn(4, generator=g) * 2  # F32 in B
    b = {"model.language_model.layers.0.mlp.up_proj.weight": w.to(torch.bfloat16),
         "model.language_model.layers.0.linear_attn.A_log": a_log}
    x = {"model.language_model.layers.0.mlp.up_proj.weight": (w + 0.01).to(torch.bfloat16),
         "model.language_model.layers.0.linear_attn.A_log": a_log.to(torch.bfloat16)}
    y = {"model.language_model.layers.0.mlp.up_proj.weight": (w + 0.02).to(torch.bfloat16),
         "model.language_model.layers.0.linear_attn.A_log": (a_log + 0.5).to(torch.bfloat16)}
    with tempfile.TemporaryDirectory() as d:
        dirs = {}
        for name, sd in (("B", b), ("X", x), ("Y", y)):
            dirs[name] = os.path.join(d, name)
            os.makedirs(dirs[name])
            save_file(sd, os.path.join(dirs[name], "model.safetensors"))
        out = os.path.join(d, "split.json")
        subprocess.run([sys.executable, os.path.join(HERE, "w_split.py"), "--f32-keys-from", dirs["B"],
                        "--pair", "X-B", dirs["B"], dirs["X"], "--pair", "Y-X", dirs["X"], dirs["Y"],
                        "--out", out], check=True)
        res = json.load(open(out))
        _, tot = T.model_norms(dirs["B"], {"X": dirs["X"]})
    k = "model.language_model.layers.0.linear_attn.A_log"
    u = "model.language_model.layers.0.mlp.up_proj.weight"
    exp_f32_xb = float(torch.norm((x[k].float() - b[k]).double()))
    exp_ex_xb = float(torch.norm((x[u].float() - b[u].float()).double()))
    exp_f32_yx = float(torch.norm((y[k].float() - x[k].float()).double()))
    checks = {
        "keys_f32_xb": res["X-B"]["keys_f32"] == 1 and res["X-B"]["keys_ex_f32"] == 1,
        "f32_key_names": res["X-B"]["f32_key_names"] == [k],
        "norm_f32_xb": math.isclose(res["X-B"]["norm_f32"], exp_f32_xb, rel_tol=1e-9),
        "norm_ex_f32_xb": math.isclose(res["X-B"]["norm_ex_f32"], exp_ex_xb, rel_tol=1e-9),
        "norm_all_equals_model_norms": math.isclose(res["X-B"]["norm_all"], tot["X-B"]["norm_all"], rel_tol=1e-12),
        "sum_of_squares": res["X-B"]["sum_of_squares_pass"] and res["Y-X"]["sum_of_squares_pass"],
        "norm_f32_yx_uses_b_keys": res["Y-X"]["keys_f32"] == 1 and math.isclose(res["Y-X"]["norm_f32"], exp_f32_yx, rel_tol=1e-9),
    }
    print(json.dumps(checks))
    sys.exit(0 if all(checks.values()) else 1)


if __name__ == "__main__":
    main()
