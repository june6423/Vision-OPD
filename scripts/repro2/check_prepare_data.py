"""Run scripts/prepare_data.py into a temporary data directory and compare its train.parquet with the run train.parquet.

Row form: each row as JSON (sorted keys). In the new file the temporary data directory prefix of images[].path and
bbox_images[].path is replaced by the data directory of the run file, because build_record writes absolute paths.
The comparison is the row count and the sha256 of each row in the same order. A difference stops with exit code 1.
"""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys

import pyarrow.parquet as pq

PATH_FIELDS = ("images", "bbox_images")


def row_digests(rows, from_prefix=None, to_prefix=None):
    out = []
    for row in rows:
        if from_prefix is not None:
            for field in PATH_FIELDS:
                for entry in row[field]:
                    if entry["path"].startswith(from_prefix):
                        entry["path"] = to_prefix + entry["path"][len(from_prefix):]
        text = json.dumps(row, sort_keys=True, ensure_ascii=False, default=str)
        out.append(hashlib.sha256(text.encode()).hexdigest())
    return out


def compare(run_digests, new_digests):
    first = next((i for i, (a, b) in enumerate(zip(run_digests, new_digests)) if a != b), None)
    if first is None and len(run_digests) != len(new_digests):
        first = min(len(run_digests), len(new_digests))
    return {
        "run_rows": len(run_digests),
        "new_rows": len(new_digests),
        "rows_differing": sum(a != b for a, b in zip(run_digests, new_digests)),
        "first_difference": first,
        "equal": first is None,
        "run_digest_list_sha256": hashlib.sha256("\n".join(run_digests).encode()).hexdigest(),
        "new_digest_list_sha256": hashlib.sha256("\n".join(new_digests).encode()).hexdigest(),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repo", required=True)
    p.add_argument("--run-parquet", required=True)
    p.add_argument("--run-data-dir", required=True, help="the --data-dir that produced the run train.parquet")
    p.add_argument("--jsonl", required=True, help="train.jsonl")
    p.add_argument("--tmp-dir", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()

    tmp = os.path.abspath(a.tmp_dir)
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    os.symlink(a.jsonl, os.path.join(tmp, "train.jsonl"))
    subprocess.run([sys.executable, os.path.join(a.repo, "scripts", "prepare_data.py"), "--data-dir", tmp,
                    "--skip-download"], check=True)
    new_rows = pq.read_table(os.path.join(tmp, "train.parquet")).to_pylist()
    run_rows = pq.read_table(a.run_parquet).to_pylist()
    result = compare(row_digests(run_rows), row_digests(new_rows, tmp + "/", os.path.abspath(a.run_data_dir) + "/"))
    result.update({
        "run_parquet": a.run_parquet,
        "run_data_dir": os.path.abspath(a.run_data_dir),
        "jsonl": a.jsonl,
        "row_form": "JSON of each row with sorted keys; in the new file the prefix of the temporary data directory "
                    "in images[].path and bbox_images[].path is replaced by run_data_dir",
    })
    shutil.rmtree(tmp)
    with open(a.out, "w") as f:
        json.dump(result, f, indent=1)
    print(json.dumps({k: result[k] for k in ("run_rows", "new_rows", "rows_differing", "equal")}))
    if not result["equal"]:
        sys.exit(f"STOP: train.parquet differs from the output of scripts/prepare_data.py "
                 f"(first differing row {result['first_difference']}). See {a.out}.")


if __name__ == "__main__":
    main()
