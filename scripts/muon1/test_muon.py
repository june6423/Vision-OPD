"""Unit test of verl/workers/actor/muon.py against a reference written from the formulas of the step.

Run: python3 scripts/muon1/test_muon.py [--out MUON_TEST.json] [--device cuda]
It exits with code 1 when a check fails. The JSON file has the relative difference of each check.
"""

import argparse
import copy
import importlib.util
import json
import math
import os
import sys

import torch

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
spec = importlib.util.spec_from_file_location("muon", os.path.join(REPO, "verl", "workers", "actor", "muon.py"))
muon = importlib.util.module_from_spec(spec)
spec.loader.exec_module(muon)

TOL_MUON = 1e-5
TOL_ADAMW = 1e-6
LR, WD = 2e-3, 0.01


# ---------- reference: the formulas of the step, one matrix at a time ----------

def ref_ns5(n):
    a, b, c = 3.4445, -4.7750, 2.0315
    x = n.to(torch.float32) / (torch.linalg.matrix_norm(n.to(torch.float32), ord="fro") + 1e-7)
    t = x.shape[0] > x.shape[1]
    if t:
        x = x.transpose(0, 1)
    for _ in range(5):
        xxt = torch.matmul(x, x.transpose(0, 1))
        x = a * x + b * torch.matmul(xxt, x) + c * torch.matmul(torch.matmul(xxt, xxt), x)
    return x.transpose(0, 1) if t else x


def ref_muon(w, grads, lr, wd):
    """W after len(grads) steps; also the momentum."""
    w = w.clone()
    buf = torch.zeros_like(w)
    for g in grads:
        buf = 0.95 * buf + g
        n = g + 0.95 * buf
        o = ref_ns5(n)
        m, k = w.shape
        w = w * (1 - lr * wd) - lr * 0.2 * math.sqrt(max(m, k)) * o
    return w, buf


def rel(a, b):
    return float((a.double() - b.double()).norm() / b.double().norm().clamp_min(1e-30))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    dev = torch.device(a.device)
    gen = torch.Generator().manual_seed(0)
    results = {"device": str(dev), "torch": torch.__version__, "checks": {}}
    ok = True

    def check(name, value, tol):
        nonlocal ok
        passed = value <= tol
        ok = ok and passed
        results["checks"][name] = {"value": value, "limit": tol, "pass": passed}
        print(f"{'PASS' if passed else 'FAIL'} {name}: {value:.3e} (limit {tol:.0e})")

    # 1. the rule that selects Muon
    cases = {
        ("model.language_model.layers.3.self_attn.q_proj.weight", (4096, 2560)): True,
        ("model.language_model.layers.0.linear_attn.in_proj_qkv.weight", (8192, 2560)): True,
        ("model.language_model.layers.0.linear_attn.in_proj_a.weight", (32, 2560)): True,
        ("model.language_model.layers.0.linear_attn.out_proj.weight", (2560, 4096)): True,
        ("model.language_model.layers.7.mlp.down_proj.weight", (2560, 9216)): True,
        ("model.language_model.layers.0.linear_attn.conv1d.weight", (8192, 1, 4)): False,
        ("model.language_model.layers.0.input_layernorm.weight", (2560,)): False,
        ("model.language_model.layers.3.self_attn.q_norm.weight", (256,)): False,
        ("model.language_model.layers.0.linear_attn.A_log", (32,)): False,
        ("model.language_model.embed_tokens.weight", (248320, 2560)): False,
        ("lm_head.weight", (248320, 2560)): False,
        ("model.visual.blocks.0.attn.qkv.weight", (3456, 1152)): False,
        ("model.visual.merger.linear_fc1.weight", (4608, 4608)): False,
    }
    wrong = [n for (n, s), want in cases.items() if muon.uses_muon(n, s) != want]
    results["checks"]["selection_rule"] = {"wrong": wrong, "pass": not wrong}
    ok = ok and not wrong
    print(f"{'PASS' if not wrong else 'FAIL'} selection rule: {len(cases) - len(wrong)} of {len(cases)} cases")

    # 2. one flat tensor with Muon and AdamW segments, as FSDP1 holds them
    layout = [
        ("model.language_model.layers.0.self_attn.q_proj.weight", (96, 40)),   # m > n: transposed
        ("model.language_model.layers.0.input_layernorm.weight", (40,)),
        ("model.language_model.layers.0.mlp.up_proj.weight", (40, 72)),        # m < n
        ("model.language_model.layers.0.mlp.down_proj.weight", (56, 56)),      # square
        ("model.visual.blocks.0.attn.qkv.weight", (24, 8)),                    # 2-D, AdamW
    ]
    segs, off = [], 0
    for name, shape in layout:
        n = math.prod(shape)
        segs.append(muon.Segment(name, shape, off, n, muon.uses_muon(name, shape)))
        off += n
    pad = 3  # FSDP can pad the end of a flat tensor
    w0 = torch.randn(off + pad, generator=gen) * 0.02
    steps = 3
    grads = [torch.randn(off + pad, generator=gen) * 0.01 for _ in range(steps)]

    flat = torch.nn.Parameter(w0.clone().to(dev))
    opt = muon.FlatMuonAdamW([(flat, segs)], lr=LR, weight_decay=WD, betas=(0.9, 0.999))
    for t in range(steps):
        flat.grad = grads[t].clone().to(dev)
        opt.step()
        if t == 0:
            saved = copy.deepcopy(opt.state_dict())  # state_dict() holds the live tensors
            w_after_1 = flat.detach().clone()

    # Muon segments against the reference
    for i, s in enumerate(segs):
        sl = slice(s.offset, s.offset + s.numel)
        if s.muon:
            w_ref, buf_ref = ref_muon(w0[sl].view(s.shape), [g[sl].view(s.shape) for g in grads], LR, WD)
            w_start = w0[sl].view(s.shape)
            check(f"muon_weight_change_{s.name}_{s.shape}",
                  rel(flat.detach()[sl].cpu().view(s.shape) - w_start, w_ref - w_start), TOL_MUON)
            w1_ref, _ = ref_muon(w_start, [grads[0][sl].view(s.shape)], LR, WD)
            check(f"muon_one_step_change_{s.name}", rel(w_after_1[sl].cpu().view(s.shape) - w_start, w1_ref - w_start),
                  TOL_MUON)
            check(f"muon_momentum_{s.name}", rel(opt.state[flat][f"muon_momentum_{i}"].cpu(), buf_ref), TOL_MUON)
            assert tuple(opt.state[flat][f"muon_momentum_{i}"].shape) == s.shape

    # AdamW segments against torch.optim.AdamW
    for s in segs:
        if s.muon:
            continue
        sl = slice(s.offset, s.offset + s.numel)
        q = torch.nn.Parameter(w0[sl].clone().view(s.shape))
        ref_opt = torch.optim.AdamW([q], lr=LR, weight_decay=WD, betas=(0.9, 0.999), foreach=False)
        for g in grads:
            q.grad = g[sl].clone().view(s.shape)
            ref_opt.step()
        w_start = w0[sl].view(s.shape)
        check(f"adamw_weight_change_{s.name}", rel(flat.detach()[sl].cpu().view(s.shape) - w_start, q.detach() - w_start),
              TOL_ADAMW)

    # padding is not changed
    check("padding_unchanged", float((flat.detach()[off:].cpu() - w0[off:]).abs().max()), 0.0)

    # 3. a saved and loaded state continues equal (checkpoint and resume)
    flat2 = torch.nn.Parameter(w_after_1.clone())
    opt2 = muon.FlatMuonAdamW([(flat2, segs)], lr=LR, weight_decay=WD, betas=(0.9, 0.999))
    opt2.load_state_dict(saved)
    for t in range(1, steps):
        flat2.grad = grads[t].clone().to(dev)
        opt2.step()
    check("resume_weight_equal", float((flat2.detach() - flat.detach()).abs().max()), 0.0)
    check("resume_digest_equal", float(muon.optimizer_digests(opt2) != muon.optimizer_digests(opt)), 0.0)

    results["pass"] = ok
    if a.out:
        with open(a.out, "w") as f:
            json.dump(results, f, indent=1)
    print("ALL PASS" if ok else "FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
