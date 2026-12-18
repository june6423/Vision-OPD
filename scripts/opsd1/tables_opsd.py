"""Tables A, C, D, E, K, R, S, W, RATE.tsv and TABLES.json of the two runs S_A (AdamW) and S_M (Muon).

Standalone evaluations: B, P and O_A from the AdamW base run directory, O_M from the Muon base run directory,
S_A and S_M from the run directories. The functions of scripts/repro2/tables.py, scripts/muon1/tables_muon.py and
scripts/muon1/w_split.py give the measures, the bootstrap rule and the norms.
"""

import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "repro2"))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "muon1"))
import tables as T  # noqa: E402
import tables_muon as TM  # noqa: E402
import w_split as WS  # noqa: E402

PAIRS_A = [("S_A", "B"), ("S_M", "B"), ("S_A", "P"), ("S_M", "P"), ("S_M", "S_A"), ("S_A", "O_A"), ("S_M", "O_M")]
# OPSD minus Vanilla of the paper (Table 2, 4B), percent points
PAPER_OPSD_MINUS_VANILLA = {"vstar": 1.05, "zoombench": 6.16, "hrbench-4k": -2.13, "hrbench-8k": -0.75}
BLOCK_SIZE = 30  # Table R blocks of 30 steps


def is_correct_yes_or_yes_dot(item):
    """Correct when the judge text, stripped and in lower case, is "yes" or "yes."."""
    return str(item.get("judge", "")).strip().lower() in ("yes", "yes.")


# judge rule -> correctness of one judged item; "repository" is eval/cal_acc.py:is_correct
JUDGE_RULES = {"repository": T.is_correct, "yes_or_yes_dot": is_correct_yes_or_yes_dot}


def matched_step_pairs(last_step, base_last_step):
    """(step of this run, step of the base run): 3k and k for k = 0, 10, ..., 60, and the two last steps."""
    return [(3 * k, k) for k in range(0, 61, 10)] + [(last_step, base_last_step)]


def last_eval_step(out):
    steps = TM.eval_steps(out)
    return max(steps) if steps else -1


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sa-out", required=True, help="run directory of S_A")
    p.add_argument("--sm-out", required=True, help="run directory of S_M")
    p.add_argument("--base-a-out", required=True, help="AdamW base run directory (B, P, O_A)")
    p.add_argument("--base-m-out", required=True, help="Muon base run directory (O_M)")
    p.add_argument("--base-dir", required=True, help="model B (tokenizer of the measures, Table W, F32 keys)")
    p.add_argument("--tables-dir", required=True)
    p.add_argument("--judge-rule", choices=sorted(JUDGE_RULES), default="repository",
                   help="correctness rule of a judged item in Tables A, C, D and E")
    p.add_argument("--acc-tables-only", action="store_true",
                   help="write only Tables A, C, D, E and TABLES.json (no model weights, metrics or logs needed)")
    a = p.parse_args()
    T.is_correct = JUDGE_RULES[a.judge_rule]
    os.makedirs(a.tables_dir, exist_ok=True)
    meas = T.Measure(a.base_dir)
    runs = {"S_A": a.sa_out, "S_M": a.sm_out}

    paths = {
        "B": lambda b: T.standalone_file(a.base_a_out, "B", b),
        "P": lambda b: T.standalone_file(a.base_a_out, "P", b),
        "O_A": lambda b: T.standalone_file(a.base_a_out, "O", b),
        "O_M": lambda b: T.standalone_file(a.base_m_out, "O_M", b),
        "S_A": lambda b: T.standalone_file(a.sa_out, "S_A", b),
        "S_M": lambda b: T.standalone_file(a.sm_out, "S_M", b),
    }
    a_rows, n_each = TM.table_a(paths, PAIRS_A)
    for row in a_rows:
        row["paper_OPSD-Vanilla"] = PAPER_OPSD_MINUS_VANILLA.get(row["benchmark"], "")

    c_rows, c_diff = [], {}
    for run, d in runs.items():
        rows, diff = T.table_c(d, meas)
        c_rows += [{"run": run, **r} for r in rows]
        c_diff[run] = diff

    d_rows = TM.table_d(a.sm_out, a.sa_out, meas, names=("S_M", "S_A"))
    e_rows = []
    for run, d, base in (("S_A", a.sa_out, a.base_a_out), ("S_M", a.sm_out, a.base_m_out)):
        pairs = matched_step_pairs(last_eval_step(d), last_eval_step(base))
        e_rows += [{"setting": run, **r} for r in TM.table_d(d, base, meas, step_pairs=pairs, names=("OPSD", "VOPD"))]
    inputs = {"sa_out": a.sa_out, "sm_out": a.sm_out, "base_a_out": a.base_a_out, "base_m_out": a.base_m_out,
              "base_dir": a.base_dir}

    if a.acc_tables_only:
        for name, rows in [("TABLE_A", a_rows), ("TABLE_C", c_rows), ("TABLE_D", d_rows), ("TABLE_E", e_rows)]:
            T.write_tsv(os.path.join(a.tables_dir, f"{name}.tsv"), rows)
        tables = {
            "judge_rule": a.judge_rule, "A": a_rows, "A_items_each_model": n_each, "C": c_rows,
            "C_last_minus_first": c_diff, "D": d_rows, "E": e_rows,
            "bootstrap": {"samples": T.N_BOOT, "seed": 0, "generator": "numpy.random.default_rng"},
            "inputs": inputs,
        }
        with open(os.path.join(a.tables_dir, "TABLES.json"), "w") as f:
            json.dump(tables, f, indent=1, default=float)
        print(json.dumps({"judge_rule": a.judge_rule, "A": a_rows, "D": d_rows}, indent=1, default=float))
        return

    metrics = {r: T.read_metrics(d) for r, d in runs.items()}
    r_rows, r_blocks, r_diff = [], [], {}
    s_rows, rate_rows = [], []
    for run, d in runs.items():
        rows, blocks, diff = T.table_r(d, meas, metrics[run], BLOCK_SIZE)
        r_rows += [{"run": run, **r} for r in rows]
        r_blocks += [{"run": run, **r} for r in blocks]
        r_diff[run] = diff
        s_rows += T.table_s(d, [run], meas)
        rate_rows += [{"run": run, **r} for r in TM.rate(d, metrics[run])]

    k_rows = TM.table_k(a.sm_out, a.sa_out, names=("S_M", "S_A"))

    model_dirs = {"B": a.base_dir, "S_A": os.path.join(a.sa_out, "S_A"), "S_M": os.path.join(a.sm_out, "S_M")}
    f32_keys = {c for c, v in WS.index(a.base_dir).items() if v[2] == "F32"}
    w_rows = []
    for name, first, second in (("S_A-B", "B", "S_A"), ("S_M-B", "B", "S_M"), ("S_M-S_A", "S_A", "S_M")):
        r = WS.split(WS.index(model_dirs[first]), WS.index(model_dirs[second]), f32_keys)
        sq_sum = r["norm_ex_f32"] ** 2 + r["norm_f32"] ** 2
        r["sum_of_squares_rel_diff"] = abs(r["norm_all"] ** 2 - sq_sum) / max(r["norm_all"] ** 2, 1e-300)
        w_rows.append({"pair": name, **r})

    for name, rows in [("TABLE_A", a_rows), ("TABLE_C", c_rows), ("TABLE_D", d_rows), ("TABLE_E", e_rows),
                       ("TABLE_K", k_rows), ("TABLE_R", r_rows), ("TABLE_R_BLOCKS", r_blocks), ("TABLE_S", s_rows),
                       ("TABLE_W", w_rows), ("RATE", rate_rows)]:
        T.write_tsv(os.path.join(a.tables_dir, f"{name}.tsv"), rows)
    tables = {
        "A": a_rows, "A_items_each_model": n_each, "C": c_rows, "C_last_minus_first": c_diff, "D": d_rows,
        "E": e_rows, "K": k_rows, "R": r_rows, "R_blocks": r_blocks, "R_last_minus_first_block": r_diff,
        "S": s_rows, "W": w_rows, "W_f32_key_count": len(f32_keys), "RATE": rate_rows,
        "peak_gpu_memory_mib": {r: T.peak_gpu(d) for r, d in runs.items()},
        "judge_errors": {r: T.judge_errors(d) for r, d in runs.items()},
        "bootstrap": {"samples": T.N_BOOT, "seed": 0, "generator": "numpy.random.default_rng"},
        "table_r_block_size": BLOCK_SIZE,
        "inputs": {**inputs, "model_dirs": model_dirs},
    }
    with open(os.path.join(a.tables_dir, "TABLES.json"), "w") as f:
        json.dump(tables, f, indent=1, default=float)
    print(json.dumps({"A": a_rows, "D": d_rows, "W": w_rows}, indent=1, default=float))
    bad = [r["pair"] for r in w_rows if r["sum_of_squares_rel_diff"] > 1e-6]
    if bad:
        raise SystemExit(f"tables_opsd: norm_all^2 differs from the sum of the two parts for {bad}")


if __name__ == "__main__":
    main()
