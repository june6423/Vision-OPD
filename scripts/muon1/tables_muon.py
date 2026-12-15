"""Tables A, C, D, K, R, S, W, RATE.tsv and TABLES.json of a run (M) and a base run (A, read only).

Standalone evaluations: B, P and O_A from the base run directory, O_M from the run directory.
The functions of scripts/repro2/tables.py give the measures, the bootstrap rule and Tables C, R, S.
"""

import argparse
import csv
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "repro2"))
import tables as T  # noqa: E402

PAIRS_A = [("O_M", "O_A"), ("O_M", "B"), ("O_M", "P")]


def standalone_paths(out, base_out):
    """tag -> function(bench) -> judge file."""
    return {
        "B": lambda b: T.standalone_file(base_out, "B", b),
        "P": lambda b: T.standalone_file(base_out, "P", b),
        "O_A": lambda b: T.standalone_file(base_out, "O", b),
        "O_M": lambda b: T.standalone_file(out, "O_M", b),
    }


# ---------- Table A: paired bootstrap over items, items sampled inside each benchmark ----------

def table_a(paths, pairs):
    tags = list(paths)
    data = {}
    for bench in T.FULL:
        judged = {t: T.load_judge(paths[t](bench)) for t in tags}
        uids = sorted(set.intersection(*(set(j) for j in judged.values())))
        data[bench] = {t: np.array([float(T.is_correct(judged[t][u])) for u in uids]) for t in tags}
        data[bench]["_n"] = len(uids)
        data[bench]["_n_each"] = {t: len(judged[t]) for t in tags}
    rng = np.random.default_rng(0)
    boot = {p: {bench: np.empty(T.N_BOOT) for bench in T.FULL} for p in pairs}
    chunk = 500
    for start in range(0, T.N_BOOT, chunk):
        for bench in T.FULL:
            n = data[bench]["_n"]
            idx = rng.integers(0, n, size=(chunk, n))
            for a, b in pairs:
                d = data[bench][a] - data[bench][b]
                boot[(a, b)][bench][start : start + chunk] = d[idx].mean(axis=1)
    rows = []
    for bench in T.FULL + ["Avg6"]:
        row = {"benchmark": bench}
        if bench == "Avg6":
            row["n"] = sum(data[b]["_n"] for b in T.FULL)
            for t in tags:
                row[t] = 100 * float(np.mean([data[b][t].mean() for b in T.FULL]))
            for a, b in pairs:
                row[f"{a}-{b}"] = row[a] - row[b]
                lo, hi = T.ci(100 * np.mean([boot[(a, b)][x] for x in T.FULL], axis=0))
                row[f"{a}-{b}_lo"], row[f"{a}-{b}_hi"] = lo, hi
        else:
            row["n"] = data[bench]["_n"]
            for t in tags:
                row[t] = 100 * float(data[bench][t].mean())
            for a, b in pairs:
                row[f"{a}-{b}"] = row[a] - row[b]
                lo, hi = T.ci(100 * boot[(a, b)][bench])
                row[f"{a}-{b}_lo"], row[f"{a}-{b}_hi"] = lo, hi
        rows.append(row)
    return rows, {b: data[b]["_n_each"] for b in T.FULL}


# ---------- Table D: in-training evaluations of the two runs at equal steps ----------

def eval_steps(out):
    d = os.path.join(out, "evalsteps")
    return {int(n) for n in os.listdir(d) if n.isdigit() and os.path.isdir(os.path.join(d, n))} if os.path.isdir(d) else set()


def table_d(out, base_out, meas, step_pairs=None, names=("M", "A")):
    """M - A at each step that both runs evaluated. Accuracy: bootstrap of items inside each fast benchmark
    (the mean over benchmarks uses the same draws). Stop, loop and repeat share: bootstrap over the pooled items.
    step_pairs: (step of out, step of base_out) pairs in place of equal steps; a pair that a run did not evaluate
    is left out. names: the labels of the two runs in the column names."""
    rng = np.random.default_rng(0)
    rows = []
    if step_pairs is None:
        pairs = [(s, s) for s in sorted(eval_steps(out) & eval_steps(base_out))]
    else:
        pairs = [(s, sb) for s, sb in step_pairs if s in eval_steps(out) and sb in eval_steps(base_out)]
    M, A = names
    for s, sb in pairs:
        row = {"step": s} if step_pairs is None else {"step": s, "base_step": sb}
        acc_boot = []
        pooled = {"M": [], "A": []}
        n_correct_differs = n_text_differs = 0
        for bench in T.FAST:
            rm = T.load_judge(T.evalstep_file(out, s, bench))
            ra = T.load_judge(T.evalstep_file(base_out, sb, bench))
            uids = sorted(set(rm) & set(ra))
            cm = np.array([float(T.is_correct(rm[u])) for u in uids])
            ca = np.array([float(T.is_correct(ra[u])) for u in uids])
            for run, recs in (("M", rm), ("A", ra)):
                r = [recs[u] for u in uids]
                pooled[run] += meas.rows([x["model_answer"] for x in r], [x.get("finish_reason") for x in r],
                                         [x.get("completion_tokens") for x in r], T.TRAIN_LIMIT)
            d = cm - ca
            idx = rng.integers(0, len(uids), size=(T.N_BOOT, len(uids)))
            b = 100 * d[idx].mean(axis=1)
            acc_boot.append(b)
            row[f"n_{bench}"] = len(uids)
            row[f"acc_{bench}_{M}"], row[f"acc_{bench}_{A}"] = 100 * float(cm.mean()), 100 * float(ca.mean())
            row[f"acc_{bench}_{M}-{A}"] = 100 * float(d.mean())
            row[f"acc_{bench}_{M}-{A}_lo"], row[f"acc_{bench}_{M}-{A}_hi"] = T.ci(b)
            n_correct_differs += int((cm != ca).sum())
            n_text_differs += sum(rm[u]["model_answer"] != ra[u]["model_answer"] for u in uids)
        row[f"acc_mean_{M}"] = float(np.mean([row[f"acc_{b}_{M}"] for b in T.FAST]))
        row[f"acc_mean_{A}"] = float(np.mean([row[f"acc_{b}_{A}"] for b in T.FAST]))
        row[f"acc_mean_{M}-{A}"] = row[f"acc_mean_{M}"] - row[f"acc_mean_{A}"]
        row[f"acc_mean_{M}-{A}_lo"], row[f"acc_mean_{M}-{A}_hi"] = T.ci(np.mean(acc_boot, axis=0))
        n = len(pooled["M"])
        row["n"] = n
        idx = rng.integers(0, n, size=(T.N_BOOT, n))
        for key, name in (("stop", "stop_share"), ("loop", "loop_share"), ("repeat", "repeat_share_mean")):
            vm = np.array([x[key] for x in pooled["M"]])
            va = np.array([x[key] for x in pooled["A"]])
            d = vm - va
            row[f"{name}_{M}"], row[f"{name}_{A}"] = float(vm.mean()), float(va.mean())
            row[f"{name}_{M}-{A}"] = float(d.mean())
            row[f"{name}_{M}-{A}_lo"], row[f"{name}_{M}-{A}_hi"] = T.ci(d[idx].mean(axis=1))
        if s == 0:
            row["step0_items_other_correctness"] = n_correct_differs
            row["step0_items_other_response_text"] = n_text_differs
        rows.append(row)
    return rows


# ---------- Table K: training values of the two runs at each step ----------

def update_norms_all(out):
    norms = {}
    path = os.path.join(out, "UPDATE_NORMS.tsv")
    if os.path.exists(path):
        with open(path) as f:
            for r in csv.DictReader(f, delimiter="\t"):
                if r["matrix"] == "ALL":
                    norms[int(r["step"])] = float(r["norm"])  # the last row of a step (a step repeated after a resume)
    return norms


def new_ids_means(out):
    res = {}
    d = os.path.join(out, "rollouts")
    for n in os.listdir(d) if os.path.isdir(d) else []:
        if n.endswith(".jsonl") and n[:-6].isdigit():
            with open(os.path.join(d, n)) as f:
                vals = [json.loads(line).get("num_generated_ids") for line in f]
            vals = [float(v) for v in vals if v is not None]
            res[int(n[:-6])] = float(np.mean(vals)) if vals else float("nan")
    return res


def table_k(out, base_out, names=("M", "A")):
    keys = {"kd_loss": "actor/vopd_loss", "grad_norm": "actor/grad_norm", "entropy": "actor/entropy"}
    M, A = names
    runs = {}
    for run, d in ((M, out), (A, base_out)):
        m = T.read_metrics(d)
        runs[run] = {"metrics": m, "norm": update_norms_all(d), "new_ids": new_ids_means(d)}
    steps = sorted(s for s in set(runs[M]["norm"]) | set(runs[A]["norm"]) | set(runs[M]["new_ids"]) if s > 0)
    rows = []
    nan = float("nan")
    for s in steps:
        row = {"step": s}
        for name in ["kd_loss", "grad_norm", "update_norm_all", "entropy", "new_ids_mean"]:
            for run in (M, A):
                r = runs[run]
                if name in keys:
                    v = r["metrics"].get(s, {}).get(keys[name], nan)
                elif name == "update_norm_all":
                    v = r["norm"].get(s, nan)
                else:
                    v = r["new_ids"].get(s, nan)
                row[f"{name}_{run}"] = float(v)
            row[f"{name}_{M}-{A}"] = row[f"{name}_{M}"] - row[f"{name}_{A}"]
        rows.append(row)
    return rows


# ---------- RATE ----------

def rate(out, metrics):
    rows = T.rate(out, metrics)
    for s, m in sorted(metrics.items()):
        if "timing_s/save_checkpoint" in m:
            rows.append({"kind": "checkpoint_save", "name": str(s), "seconds": m["timing_s/save_checkpoint"]})
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--base-out", required=True)
    p.add_argument("--base-dir", required=True, help="model B (tokenizer of the measures, Table W)")
    p.add_argument("--oa-dir", required=True)
    p.add_argument("--om-dir", required=True)
    a = p.parse_args()
    tdir = os.path.join(a.out, "tables")
    os.makedirs(tdir, exist_ok=True)
    meas = T.Measure(a.base_dir)
    metrics = T.read_metrics(a.out)

    a_rows, n_each = table_a(standalone_paths(a.out, a.base_out), PAIRS_A)
    c_rows, c_diff = T.table_c(a.out, meas)
    d_rows = table_d(a.out, a.base_out, meas)
    k_rows = table_k(a.out, a.base_out)
    r_rows, r_blocks, r_diff = T.table_r(a.out, meas, metrics)
    s_rows = T.table_s(a.out, ["O_M"], meas)
    w_b, tot_b = T.model_norms(a.base_dir, {"O_M": a.om_dir})
    w_oa, tot_oa = T.model_norms(a.oa_dir, {"O_M": a.om_dir})
    for r in w_oa:
        r["pair"] = "O_M-O_A"
    w_rows = w_b + w_oa
    w_totals = {"O_M-B": tot_b["O_M-B"], "O_M-O_A": tot_oa["O_M-B"]}
    rate_rows = rate(a.out, metrics)

    for name, rows in [("TABLE_A", a_rows), ("TABLE_C", c_rows), ("TABLE_D", d_rows), ("TABLE_K", k_rows),
                       ("TABLE_R", r_rows), ("TABLE_R_BLOCKS", r_blocks), ("TABLE_S", s_rows), ("TABLE_W", w_rows),
                       ("RATE", rate_rows)]:
        T.write_tsv(os.path.join(tdir, f"{name}.tsv"), rows)
    tables = {
        "A": a_rows, "A_items_each_model": n_each, "C": c_rows, "C_last_minus_first": c_diff, "D": d_rows,
        "K": k_rows, "R": r_rows, "R_blocks": r_blocks, "R_last_minus_first_block": r_diff, "S": s_rows,
        "W_total": w_totals, "RATE": rate_rows,
        "peak_gpu_memory_mib": T.peak_gpu(a.out), "judge_errors": T.judge_errors(a.out),
        "bootstrap": {"samples": T.N_BOOT, "seed": 0, "generator": "numpy.random.default_rng"},
        "inputs": {"base_out": a.base_out, "base_dir": a.base_dir, "oa_dir": a.oa_dir, "om_dir": a.om_dir},
    }
    with open(os.path.join(tdir, "TABLES.json"), "w") as f:
        json.dump(tables, f, indent=1, default=float)
    print(json.dumps({"A": a_rows, "D": d_rows, "W_total": w_totals}, indent=1, default=float))


if __name__ == "__main__":
    main()
