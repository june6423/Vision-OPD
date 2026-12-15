"""Muon for the 2-D weight matrices of the language model layers, AdamW for each other parameter.

The optimizer works on the FlatParameters of an FSDP1 module (use_orig_params=False). It finds the
segment of each original parameter in its FlatParameter and gives Muon a view with the original
2-D shape. Each rank must hold whole parameters (one rank, or no sharding).

Muon step for a matrix W (m by n) with gradient G:
  B = momentum * B + G;  N = G + momentum * B  (Nesterov)
  O = Newton-Schulz (5 iterations, float32, coefficients 3.4445, -4.7750, 2.0315) of N / (|N|_F + 1e-7),
      on the transpose when m > n
  W = W * (1 - lr * weight_decay) - lr * size_factor * sqrt(max(m, n)) * O
AdamW step for each other parameter: the update of torch.optim.AdamW (amsgrad off).
"""

import hashlib
import json
import math
import os
import re
from dataclasses import dataclass

import torch

NS_COEFFICIENTS = (3.4445, -4.7750, 2.0315)
MUON_NAME = re.compile(r"^model\.language_model\.layers\.\d+\..*\.weight$")
FSDP_PREFIXES = ("_fsdp_wrapped_module.", "_checkpoint_wrapped_module.")


@dataclass(frozen=True)
class Segment:
    name: str
    shape: tuple
    offset: int
    numel: int
    muon: bool


def uses_muon(name, shape):
    return len(shape) == 2 and MUON_NAME.match(name) is not None


def clean_name(name):
    for p in FSDP_PREFIXES:
        name = name.replace(p, "")
    return name


def flat_segments(module):
    """[(FlatParameter, [Segment])] for each FSDP1 unit of module."""
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

    units = []
    for prefix, sub in module.named_modules():
        if not (isinstance(sub, FSDP) and sub._handle is not None):
            continue
        fp = sub._handle.flat_param
        segs = []
        for fqn, shape, info in zip(fp._fqns, fp._shapes, fp._shard_param_infos, strict=True):
            name = clean_name(f"{prefix}.{fqn}" if prefix else fqn)
            shape = tuple(int(x) for x in shape)
            numel = math.prod(shape)
            if not info.in_shard or info.numel_in_shard != numel:
                raise RuntimeError(
                    f"{name}: this rank holds {info.numel_in_shard} of {numel} elements; "
                    "the optimizer needs each parameter whole on each rank"
                )
            segs.append(Segment(name, shape, int(info.offset_in_shard), numel, uses_muon(name, shape)))
        units.append((fp, segs))
    covered = {id(fp) for fp, _ in units}
    missing = [n for n, p in module.named_parameters() if id(p) not in covered]
    if missing:
        raise RuntimeError(f"parameters outside the FSDP flat parameters: {missing[:5]}")
    return units


def newton_schulz5(n, steps):
    a, b, c = NS_COEFFICIENTS
    tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        x = n.to(torch.float32)
        x = x / (x.norm() + 1e-7)
        transposed = x.size(0) > x.size(1)
        if transposed:
            x = x.T
        for _ in range(steps):
            s = x @ x.T
            x = a * x + (b * s + c * (s @ s)) @ x
        if transposed:
            x = x.T
    finally:
        torch.backends.cuda.matmul.allow_tf32 = tf32
    return x


def muon_update(w, g, buf, lr, weight_decay, momentum, ns_steps, size_factor):
    g = g.to(torch.float32)
    buf.mul_(momentum).add_(g)
    n = g.add(buf, alpha=momentum)
    o = newton_schulz5(n, ns_steps)
    assert o.shape == w.shape
    w.mul_(1 - lr * weight_decay)
    w.add_(o.to(w.dtype), alpha=-lr * size_factor * math.sqrt(max(w.shape)))


def adamw_update(w, g, exp_avg, exp_avg_sq, step, lr, weight_decay, beta1, beta2, eps):
    g = g.to(torch.float32)
    w.mul_(1 - lr * weight_decay)
    exp_avg.lerp_(g, 1 - beta1)
    exp_avg_sq.mul_(beta2).addcmul_(g, g, value=1 - beta2)
    bias1 = 1 - beta1**step
    bias2 = 1 - beta2**step
    denom = (exp_avg_sq.sqrt() / math.sqrt(bias2)).add_(eps)
    w.addcdiv_(exp_avg, denom, value=-lr / bias1)


class FlatMuonAdamW(torch.optim.Optimizer):
    def __init__(self, units, lr, weight_decay, betas=(0.9, 0.999), eps=1e-8, momentum=0.95, ns_steps=5,
                 size_factor=0.2):
        """units: [(flat tensor, [Segment])], as flat_segments gives."""
        defaults = dict(lr=lr, weight_decay=weight_decay, betas=tuple(betas), eps=eps, momentum=momentum,
                        ns_steps=ns_steps, size_factor=size_factor)
        super().__init__([fp for fp, _ in units], defaults)
        self.segments = {id(fp): segs for fp, segs in units}
        self.logged_first_step = False

    def param_lists(self):
        muon, adamw = [], []
        for segs in self.segments.values():
            for s in segs:
                (muon if s.muon else adamw).append({"name": s.name, "shape": list(s.shape)})
        return muon, adamw

    @torch.no_grad()
    def step(self, closure=None):
        assert closure is None
        n_muon = 0
        for group in self.param_groups:
            lr, wd, eps = group["lr"], group["weight_decay"], group["eps"]
            beta1, beta2 = group["betas"]
            for fp in group["params"]:
                if fp.grad is None:
                    continue
                segs = self.segments[id(fp)]
                state = self.state[fp]
                if not state:
                    state["step"] = torch.tensor(0.0)
                    for i, s in enumerate(segs):
                        if s.muon:
                            state[f"muon_momentum_{i}"] = torch.zeros(s.shape, dtype=torch.float32, device=fp.device)
                        else:
                            state[f"exp_avg_{i}"] = torch.zeros(s.numel, dtype=torch.float32, device=fp.device)
                            state[f"exp_avg_sq_{i}"] = torch.zeros(s.numel, dtype=torch.float32, device=fp.device)
                state["step"] += 1
                step = int(state["step"].item())
                for i, s in enumerate(segs):
                    w = fp.data[s.offset : s.offset + s.numel]
                    g = fp.grad[s.offset : s.offset + s.numel]
                    if s.muon:
                        muon_update(w.view(s.shape), g.view(s.shape), state[f"muon_momentum_{i}"], lr, wd,
                                    group["momentum"], group["ns_steps"], group["size_factor"])
                        n_muon += 1
                    else:
                        adamw_update(w, g, state[f"exp_avg_{i}"], state[f"exp_avg_sq_{i}"], step, lr, wd,
                                     beta1, beta2, eps)
        if not self.logged_first_step and torch.distributed.is_initialized() and torch.distributed.get_rank() == 0:
            print(f"MUON_STEP: {n_muon} Muon matrices updated on views with the original 2-D shapes, lr {lr:.6g}")
            self.logged_first_step = True


def build_flat_muon_adamw(module, optim_config):
    units = flat_segments(module)
    opt = FlatMuonAdamW(units, lr=optim_config.lr, weight_decay=optim_config.weight_decay,
                        betas=tuple(optim_config.betas))
    if not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0:
        muon, adamw = opt.param_lists()
        for p in muon:
            print(f"OPTIMIZER Muon {p['name']} {tuple(p['shape'])}")
        for p in adamw:
            print(f"OPTIMIZER AdamW {p['name']} {tuple(p['shape'])}")
        print(f"OPTIMIZER counts: Muon {len(muon)} matrices, AdamW {len(adamw)} parameters")
        path = os.environ.get("OPTIM_PARAMS_PATH")
        if path:
            with open(path, "w") as f:
                json.dump({"muon": muon, "adamw": adamw}, f, indent=1)
    return opt


def _hash(h, t):
    h.update(t.detach().to("cpu").contiguous().view(torch.uint8).numpy())


def optimizer_digests(opt):
    """sha256 of the Muon momentum and of the AdamW moments, in parameter and segment order."""
    hm, ha = hashlib.sha256(), hashlib.sha256()
    steps = []
    for group in opt.param_groups:
        for fp in group["params"]:
            state = opt.state.get(fp, {})
            if not state:
                continue
            steps.append(int(state["step"].item()))
            for i, s in enumerate(opt.segments[id(fp)]):
                if s.muon:
                    _hash(hm, state[f"muon_momentum_{i}"])
                else:
                    _hash(ha, state[f"exp_avg_{i}"])
                    _hash(ha, state[f"exp_avg_sq_{i}"])
    return {"optimizer_steps": sorted(set(steps)), "muon_momentum_sha256": hm.hexdigest(),
            "adamw_moments_sha256": ha.hexdigest()}


def adamw_digests(opt):
    """sha256 of the moments (exp_avg, exp_avg_sq) of a torch.optim.AdamW, in parameter order."""
    ha = hashlib.sha256()
    steps = []
    for group in opt.param_groups:
        for p in group["params"]:
            state = opt.state.get(p, {})
            if not state:
                continue
            steps.append(int(state["step"].item()) if torch.is_tensor(state["step"]) else int(state["step"]))
            _hash(ha, state["exp_avg"])
            _hash(ha, state["exp_avg_sq"])
    return {"optimizer_steps": sorted(set(steps)), "adamw_moments_sha256": ha.hexdigest()}


def module_digest(module):
    h = hashlib.sha256()
    for p in module.parameters():
        _hash(h, p)
    return h.hexdigest()
