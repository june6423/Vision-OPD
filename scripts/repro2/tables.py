"""Tables A, C, R, S, W, RATE.tsv and TABLES.json from the files of one run directory."""

import argparse
import csv
import glob
import json
import math
import os
import sys
from collections import defaultdict

import numpy as np
from transformers import AutoTokenizer

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "eval"))
from cal_acc import is_correct  # noqa: E402

FULL = ["vstar", "zoombench", "hrbench-4k", "hrbench-8k", "mme-realworld", "mme-realworld-cn"]
FAST = FULL[:4]
N_BOOT = 10000
TRAIN_LIMIT = 1024
STANDALONE_LIMIT = 8192


# ---------- response measures (Definitions 9 and 10) ----------

def max_repeat(ids, w):
    if len(ids) < w:
        return 0
    win = np.lib.stride_tricks.sliding_window_view(ids, w)
    _, counts = np.unique(win, axis=0, return_counts=True)
    return int(counts.max())


def repeat_share(ids):
    if len(ids) < 8:
        return 0.0
    win = np.lib.stride_tricks.sliding_window_view(ids, 8)
    return 1.0 - len(np.unique(win, axis=0)) / len(win)


class Measure:
    def __init__(self, tokenizer_dir):
        self.tok = AutoTokenizer.from_pretrained(tokenizer_dir, trust_remote_code=True)

    def rows(self, texts, finish_reasons, n_ids, limit):
        """Per response: stop, loop, repeat share, count of new ids."""
        enc = self.tok(list(texts), add_special_tokens=False)["input_ids"]
        out = []
        for ids, fr, n in zip(enc, finish_reasons, n_ids, strict=True):
            arr = np.asarray(ids, dtype=np.int64)
            stop = (fr == "length") if fr is not None else (n is not None and int(n) == limit)
            out.append(
                {
                    "stop": float(stop),
                    "loop": float(max_repeat(arr, 32) >= 3),
                    "repeat": repeat_share(arr),
                    "new_ids": float(n) if n is not None else float("nan"),
                }
            )
        return out


# ---------- helpers ----------

def ci(values):
    lo, hi = np.percentile(values, [2.5, 97.5])
    return float(lo), float(hi)


def write_tsv(path, rows):
    if not rows:
        open(path, "w").close()
        return
    keys = list(rows[0].keys())
    for r in rows[1:]:
        keys += [k for k in r if k not in keys]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, keys, delimiter="\t", extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})


def load_judge(path):
    with open(path) as f:
        return {r["sample_uid"]: r for r in json.load(f)}


def standalone_file(out, tag, bench):
    return os.path.join(out, "evals", tag, "judge", bench, f"{tag}_seed42_answer.jsonl")


def evalstep_file(out, step, bench):
    return os.path.join(out, "evalsteps", str(step), "judge", bench, f"step{step}_answer.jsonl")


def read_metrics(out):
    m = {}
    path = os.path.join(out, "train_metrics.jsonl")
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                row = json.loads(line)
                m.setdefault(int(row["step"]), {}).update(row["data"])
    return m


# ---------- Table A ----------

def table_a(out, tags):
    data = {}  # bench -> tag -> correct vector aligned on common uids
    for bench in FULL:
        judged = {t: load_judge(standalone_file(out, t, bench)) for t in tags}
        uids = sorted(set.intersection(*(set(j) for j in judged.values())))
        data[bench] = {t: np.array([float(is_correct(judged[t][u])) for u in uids]) for t in tags}
        data[bench]["_n"] = len(uids)
        data[bench]["_n_each"] = {t: len(judged[t]) for t in tags}
    pairs = [(a, b) for a, b in [("O", "B"), ("P", "B"), ("O", "P")] if a in tags and b in tags]
    rng = np.random.default_rng(0)
    boot = {(a, b): {bench: np.empty(N_BOOT) for bench in FULL} for a, b in pairs}
    chunk = 500
    for start in range(0, N_BOOT, chunk):
        for bench in FULL:
            n = data[bench]["_n"]
            idx = rng.integers(0, n, size=(chunk, n))
            for a, b in pairs:
                d = data[bench][a] - data[bench][b]
                boot[(a, b)][bench][start : start + chunk] = d[idx].mean(axis=1)
    rows = []
    for bench in FULL + ["Avg6"]:
        row = {"benchmark": bench}
        if bench == "Avg6":
            row["n"] = sum(data[b]["_n"] for b in FULL)
            for t in tags:
                row[t] = 100 * float(np.mean([data[b][t].mean() for b in FULL]))
            for a, b in pairs:
                row[f"{a}-{b}"] = row[a] - row[b]
                lo, hi = ci(100 * np.mean([boot[(a, b)][x] for x in FULL], axis=0))
                row[f"{a}-{b}_lo"], row[f"{a}-{b}_hi"] = lo, hi
        else:
            row["n"] = data[bench]["_n"]
            for t in tags:
                row[t] = 100 * float(data[bench][t].mean())
            for a, b in pairs:
                row[f"{a}-{b}"] = row[a] - row[b]
                lo, hi = ci(100 * boot[(a, b)][bench])
                row[f"{a}-{b}_lo"], row[f"{a}-{b}_hi"] = lo, hi
        rows.append(row)
    return rows, {b: data[b]["_n_each"] for b in FULL}


# ---------- Table S ----------

def table_s(out, tags, meas):
    rows = []
    for t in tags:
        allm = []
        for bench in FULL:
            recs = list(load_judge(standalone_file(out, t, bench)).values())
            m = meas.rows([r["model_answer"] for r in recs], [r.get("finish_reason") for r in recs],
                          [r.get("completion_tokens") for r in recs], STANDALONE_LIMIT)
            allm += m
            rows.append({"model": t, "benchmark": bench, **summary(m)})
        rows.append({"model": t, "benchmark": "ALL", **summary(allm)})
    return rows


def summary(m):
    return {
        "n": len(m),
        "stop_share": float(np.mean([x["stop"] for x in m])),
        "loop_share": float(np.mean([x["loop"] for x in m])),
        "repeat_share_mean": float(np.mean([x["repeat"] for x in m])),
        "new_ids_mean": float(np.nanmean([x["new_ids"] for x in m])),
    }


# ---------- Table C ----------

def table_c(out, meas):
    steps = sorted(int(os.path.basename(d)) for d in glob.glob(os.path.join(out, "evalsteps", "*")) if os.path.isdir(d))
    per_step = {}
    rows = []
    for s in steps:
        row = {"step": s}
        allm, uids = [], []
        accs = []
        for bench in FAST:
            recs = load_judge(evalstep_file(out, s, bench))
            keys = sorted(recs)
            r = [recs[k] for k in keys]
            acc = 100 * float(np.mean([is_correct(x) for x in r]))
            row[f"acc_{bench}"] = acc
            accs.append(acc)
            allm += meas.rows([x["model_answer"] for x in r], [x.get("finish_reason") for x in r],
                              [x.get("completion_tokens") for x in r], TRAIN_LIMIT)
            uids += [(bench, k) for k in keys]
        row["acc_mean"] = float(np.mean(accs))
        row.update(summary(allm))
        rows.append(row)
        per_step[s] = (uids, allm)
    diff = {}
    if len(steps) >= 2:
        first, last = steps[0], steps[-1]
        u0, m0 = per_step[first]
        u1, m1 = per_step[last]
        assert u0 == u1, "in-training evaluations have different items"
        rng = np.random.default_rng(0)
        n = len(u0)
        idx = rng.integers(0, n, size=(N_BOOT, n))
        for key in ["stop", "loop", "repeat"]:
            d = np.array([b[key] for b in m1]) - np.array([a[key] for a in m0])
            lo, hi = ci(d[idx].mean(axis=1))
            diff[key] = {"steps": [last, first], "value": float(d.mean()), "lo": lo, "hi": hi}
    return rows, diff


# ---------- Table R ----------

def blocks_of(steps, size=10):
    out = []
    for s in steps:
        b = (s - 1) // size
        if out and out[-1][0] == b:
            out[-1][1].append(s)
        else:
            out.append((b, [s]))
    return [ss for _, ss in out]


def table_r(out, meas, metrics, block_size=10):
    files = glob.glob(os.path.join(out, "rollouts", "*.jsonl"))
    steps = sorted(int(os.path.basename(f).split(".")[0]) for f in files)
    per_step = {}
    rows = []
    for s in steps:
        with open(os.path.join(out, "rollouts", f"{s}.jsonl")) as f:
            recs = [json.loads(line) for line in f]
        m = meas.rows([r["output"] for r in recs], [r.get("finish_reason") for r in recs],
                      [r.get("num_generated_ids") for r in recs], TRAIN_LIMIT)
        prompts = [r.get("row_index") for r in recs]
        per_step[s] = (prompts, m)
        ids = np.array([x["new_ids"] for x in m])
        mt = metrics.get(s, {})
        rows.append({"step": s, "count": len(m), "new_ids_mean": float(np.nanmean(ids)),
                     "new_ids_median": float(np.nanmedian(ids)), "new_ids_max": float(np.nanmax(ids)),
                     **{k: v for k, v in summary(m).items() if k != "n" and k != "new_ids_mean"},
                     "entropy": mt.get("actor/entropy", float("nan")),
                     "clip_ratio": mt.get("response_length/clip_ratio", float("nan"))})
    block_rows = []
    block_units = []
    for ss in blocks_of(steps, block_size):
        units = defaultdict(list)  # (step, prompt row) -> responses
        for s in ss:
            prompts, m = per_step[s]
            for p, x in zip(prompts, m, strict=True):
                units[(s, p)].append(x)
        block_units.append(list(units.values()))
        allm = [x for s in ss for x in per_step[s][1]]
        ids = np.array([x["new_ids"] for x in allm])
        block_rows.append({"block": f"{ss[0]}-{ss[-1]}", "count": len(allm), "new_ids_mean": float(np.nanmean(ids)),
                           "new_ids_median": float(np.nanmedian(ids)), "new_ids_max": float(np.nanmax(ids)),
                           **{k: v for k, v in summary(allm).items() if k != "n" and k != "new_ids_mean"},
                           "entropy": float(np.nanmean([metrics.get(s, {}).get("actor/entropy", float("nan")) for s in ss])),
                           "clip_ratio": float(np.nanmean([metrics.get(s, {}).get("response_length/clip_ratio", float("nan")) for s in ss]))})
    diff = {}
    if block_units:
        rng = np.random.default_rng(0)
        first, last = block_units[0], block_units[-1]
        idx_f = rng.integers(0, len(first), size=(N_BOOT, len(first)))
        idx_l = rng.integers(0, len(last), size=(N_BOOT, len(last)))
        for key in ["stop", "loop", "repeat"]:
            sf = np.array([sum(x[key] for x in u) for u in first])
            nf = np.array([len(u) for u in first])
            sl = np.array([sum(x[key] for x in u) for u in last])
            nl = np.array([len(u) for u in last])
            boot = sl[idx_l].sum(1) / nl[idx_l].sum(1) - sf[idx_f].sum(1) / nf[idx_f].sum(1)
            lo, hi = ci(boot)
            diff[key] = {"blocks": [block_rows[-1]["block"], block_rows[0]["block"]],
                         "value": float(sl.sum() / nl.sum() - sf.sum() / nf.sum()), "lo": lo, "hi": hi}
    return rows, block_rows, diff


# ---------- Table W ----------

def table_w(out, metrics):
    norms = {}
    path = os.path.join(out, "UPDATE_NORMS.tsv")
    if os.path.exists(path):
        with open(path) as f:
            for r in csv.DictReader(f, delimiter="\t"):
                if r["matrix"] == "ALL":
                    norms[int(r["step"])] = float(r["norm"])
    steps = sorted(set(metrics) | set(norms))
    return [{"step": s, "grad_norm": metrics.get(s, {}).get("actor/grad_norm", float("nan")),
             "update_norm_all": norms.get(s, float("nan")),
             "step_seconds": metrics.get(s, {}).get("timing_s/step", float("nan"))} for s in steps if s > 0]


def canonical_key(k):
    """One name form for the saved directories: B and O use model.language_model.* and model.visual.*,
    P uses language_model.model.* and visual.*. Dropping the component "model" gives one form for both."""
    return ".".join(p for p in k.split(".") if p != "model")


def model_norms(base_dir, other_dirs):
    """Frobenius norm of (other - base) for all parameters together and for each 2-D matrix.
    The keys are paired by canonical_key. All pairs use the keys that every directory has.
    A key outside this set must be lm_head.weight or mtp.*, and paired keys must have equal shapes."""
    import torch
    from safetensors import safe_open

    def index(d):
        idx = {}
        for f in sorted(glob.glob(os.path.join(d, "*.safetensors"))):
            with safe_open(f, "pt") as h:
                for k in h.keys():
                    c = canonical_key(k)
                    if c in idx:
                        raise SystemExit(f"model_norms: keys {idx[c][0]} and {k} of {d} have one canonical name {c}")
                    idx[c] = (k, f)
        return idx

    base = index(base_dir)
    others = {name: index(d) for name, d in other_dirs.items()}
    common = set(base).intersection(*others.values())
    rows, totals = [], {}
    for name, other in others.items():
        unmatched = sorted(m[c][0] for m in (base, other) for c in set(m) - common)
        bad = [k for k in unmatched if k != "lm_head.weight" and not k.startswith("mtp.")]
        if bad:
            raise SystemExit(f"model_norms: {name}-B has unmatched keys other than lm_head.weight and mtp.*: {bad}")
        sq_total = 0.0
        for c in sorted(common):
            (kb, fb), (ko, fo) = base[c], other[c]
            with safe_open(fb, "pt") as hb, safe_open(fo, "pt") as ho:
                tb, to = hb.get_tensor(kb).float(), ho.get_tensor(ko).float()
            if tb.shape != to.shape:
                raise SystemExit(f"model_norms: {name}-B shape differs for {kb} {tuple(tb.shape)} and {ko} {tuple(to.shape)}")
            sq = float(torch.sum((to - tb).double() ** 2))
            sq_total += sq
            if tb.dim() == 2:
                rows.append({"pair": f"{name}-B", "matrix": kb, "norm": math.sqrt(sq)})
        totals[f"{name}-B"] = {"norm_all": math.sqrt(sq_total), "matched": len(common),
                               "unmatched_count": len(unmatched), "unmatched": unmatched}
    return rows, totals


# ---------- RATE ----------

def rate(out, metrics):
    rows = []
    for s, m in sorted(metrics.items()):
        if "timing_s/step" in m:
            rows.append({"kind": "update", "name": str(s), "seconds": m["timing_s/step"]})
    vpath = os.path.join(out, "evalsteps_raw", "val_seconds.tsv")
    if os.path.exists(vpath):
        with open(vpath) as f:
            for r in csv.DictReader(f, delimiter="\t"):
                rows.append({"kind": "in_training_eval", "name": r["step"], "seconds": float(r["seconds"])})
    spath = os.path.join(out, "STAGE_TIMES.tsv")
    if os.path.exists(spath):
        with open(spath) as f:
            for r in csv.DictReader(f, delimiter="\t"):
                rows.append({"kind": r["kind"], "name": r["name"], "seconds": float(r["seconds"])})
    return rows


def peak_gpu(out):
    """Peak memory (MiB) of each GPU over the run and inside each in-training evaluation (gpu_mem.csv: epoch, index, MiB)."""
    windows = []
    vpath = os.path.join(out, "evalsteps_raw", "val_seconds.tsv")
    if os.path.exists(vpath):
        with open(vpath) as f:
            windows = [(r["step"], float(r["start"]), float(r["end"])) for r in csv.DictReader(f, delimiter="\t")]
    peak = defaultdict(int)
    in_eval = defaultdict(lambda: defaultdict(int))
    path = os.path.join(out, "logs", "gpu_mem.csv")
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                parts = [p.strip() for p in line.split(",")]
                if len(parts) < 3 or not parts[1].isdigit():
                    continue
                t, gpu, mib = float(parts[0]), parts[1], int(parts[2].split()[0])
                peak[gpu] = max(peak[gpu], mib)
                for step, start, end in windows:
                    if start <= t <= end:
                        in_eval[step][gpu] = max(in_eval[step][gpu], mib)
    return {"run": dict(peak), "in_training_eval": {s: dict(v) for s, v in in_eval.items()}}


def judge_errors(out):
    counts = {}
    for path in glob.glob(os.path.join(out, "evals", "*", "judge", "*", "*.jsonl")) + glob.glob(
        os.path.join(out, "evalsteps", "*", "judge", "*", "*.jsonl")
    ):
        with open(path) as f:
            recs = json.load(f)
        counts[os.path.relpath(path, out)] = sum(r.get("judge_source") == "llm_error_default" for r in recs)
    return counts


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--base-dir", required=True)
    p.add_argument("--p-dir", required=True)
    p.add_argument("--o-dir", required=True)
    a = p.parse_args()
    tdir = os.path.join(a.out, "tables")
    os.makedirs(tdir, exist_ok=True)
    meas = Measure(a.base_dir)
    metrics = read_metrics(a.out)
    tags = ["B", "P", "O"]

    a_rows, n_each = table_a(a.out, tags)
    c_rows, c_diff = table_c(a.out, meas)
    r_rows, r_blocks, r_diff = table_r(a.out, meas, metrics)
    s_rows = table_s(a.out, tags, meas)
    w_rows = table_w(a.out, metrics)
    wm_rows, wm_totals = model_norms(a.base_dir, {"O": a.o_dir, "P": a.p_dir})
    rate_rows = rate(a.out, metrics)

    write_tsv(os.path.join(tdir, "TABLE_A.tsv"), a_rows)
    write_tsv(os.path.join(tdir, "TABLE_C.tsv"), c_rows)
    write_tsv(os.path.join(tdir, "TABLE_R.tsv"), r_rows)
    write_tsv(os.path.join(tdir, "TABLE_R_BLOCKS.tsv"), r_blocks)
    write_tsv(os.path.join(tdir, "TABLE_S.tsv"), s_rows)
    write_tsv(os.path.join(tdir, "TABLE_W.tsv"), w_rows)
    write_tsv(os.path.join(tdir, "TABLE_W_MODELS.tsv"), wm_rows)
    write_tsv(os.path.join(tdir, "RATE.tsv"), rate_rows)
    tables = {
        "A": a_rows, "A_items_each_model": n_each, "C": c_rows, "C_last_minus_first": c_diff,
        "R": r_rows, "R_blocks": r_blocks, "R_last_minus_first_block": r_diff, "S": s_rows,
        "W": w_rows, "W_models_total": wm_totals, "RATE": rate_rows,
        "peak_gpu_memory_mib": peak_gpu(a.out), "judge_errors": judge_errors(a.out),
        "bootstrap": {"samples": N_BOOT, "seed": 0, "generator": "numpy.random.default_rng"},
    }
    with open(os.path.join(tdir, "TABLES.json"), "w") as f:
        json.dump(tables, f, indent=1, default=float)
    print(json.dumps({k: tables[k] for k in ["A", "C_last_minus_first", "R_last_minus_first_block", "W_models_total"]}, indent=1, default=float))


if __name__ == "__main__":
    main()
