"""Score the in-training evaluation responses with the scoring code and the judge of the standalone evaluation.

For each evalsteps_raw/<step>.jsonl: write model_answer/<bench>/step<step>_answer.jsonl in evalsteps/<step>/,
run eval/judge_qwenlm.py and eval/cal_acc.py there, and check that the items equal the fast set.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
from collections import defaultdict

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "eval"))
from infer import make_sample_uid  # noqa: E402

FAST_JSON = {"vstar": "vstar.json", "zoombench": "zoombench.json", "hrbench-4k": "hr_bench_4k.json", "hrbench-8k": "hr_bench_8k.json"}


def step_files(raw_dir):
    """(step, file name) of each <step>.jsonl in raw_dir, ascending by step; other files (val_seconds.tsv) are not steps."""
    names = [n for n in os.listdir(raw_dir) if n.endswith(".jsonl") and n[: -len(".jsonl")].isdigit()]
    return sorted((int(n[: -len(".jsonl")]), n) for n in names)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--judge-api-base", required=True)
    p.add_argument("--judge-model", required=True)
    a = p.parse_args()

    eval_json_dir = os.path.join(a.out, "inputs", "eval_json")
    items = {}
    for bench, fname in FAST_JSON.items():
        with open(os.path.join(eval_json_dir, fname)) as f:
            for it in json.load(f):
                items[(bench, make_sample_uid(it, bench))] = it

    raw_dir = os.path.join(a.out, "evalsteps_raw")
    for step, name in step_files(raw_dir):
        wd = os.path.join(a.out, "evalsteps", str(step))
        if os.path.exists(os.path.join(wd, "DONE")):
            print(f"skip scored step {step}")
            continue
        os.makedirs(wd, exist_ok=True)
        for script in ["judge_qwenlm.py", "cal_acc.py"]:
            shutil.copy(os.path.join(REPO, "eval", script), wd)
        per_bench = defaultdict(list)
        with open(os.path.join(raw_dir, name)) as f:
            for line in f:
                row = json.loads(line)
                bench, uid = row["item"].split("|", 1)
                rec = dict(items[(bench, uid)])
                rec.update(
                    {
                        "sample_uid": uid,
                        "model_answer": (row["output"] or "").strip(),
                        "finish_reason": row.get("finish_reason"),
                        "completion_tokens": row.get("num_generated_ids"),
                    }
                )
                per_bench[bench].append(rec)
        check = {}
        for bench in FAST_JSON:
            got = sorted(r["sample_uid"] for r in per_bench[bench])
            want = sorted(uid for (b, uid) in items if b == bench)
            check[bench] = {"n": len(got), "expected": len(want), "equal": got == want}
        with open(os.path.join(wd, "ITEMS_CHECK.json"), "w") as f:
            json.dump(check, f, indent=1)
        tag = f"step{step}"
        os.makedirs(os.path.join(wd, "scores"), exist_ok=True)
        for bench, recs in per_bench.items():
            ans_dir = os.path.join(wd, "model_answer", bench)
            os.makedirs(ans_dir, exist_ok=True)
            with open(os.path.join(ans_dir, f"{tag}_answer.jsonl"), "w") as f:
                for r in recs:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
            with open(os.path.join(wd, "scores", f"{bench}.judge.log"), "w") as log:
                subprocess.run(
                    [sys.executable, "judge_qwenlm.py", "--benchmark", bench, "--model", tag,
                     "--api_base", a.judge_api_base, "--judge_model", a.judge_model, "--judge_max_tokens", "2048"],
                    cwd=wd, stdout=log, stderr=subprocess.STDOUT, check=True,
                )
            with open(os.path.join(wd, "scores", f"{bench}.txt"), "w") as out:
                subprocess.run(
                    [sys.executable, "cal_acc.py", "--benchmark", bench, "--judge_json",
                     f"judge/{bench}/{tag}_answer.jsonl", "--benchmark_json", os.path.join(eval_json_dir, FAST_JSON[bench])],
                    cwd=wd, stdout=out, stderr=subprocess.STDOUT, check=True,
                )
        open(os.path.join(wd, "DONE"), "w").close()
        print(f"scored step {step}: {json.dumps(check)}")


if __name__ == "__main__":
    main()
