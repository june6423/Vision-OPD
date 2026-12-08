"""Print the count of records in an infer.py answer file that infer.py would retry (API error or empty answer)."""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "eval"))
from infer import compact_existing_output, should_retry_existing_record  # noqa: E402

from pathlib import Path  # noqa: E402


def count_errors(path):
    path = Path(path)  # infer.py layout: <out_dir>/<benchmark>/<model_tag>_answer.jsonl
    _, records, _ = compact_existing_output(path, benchmark=path.parent.name)
    return sum(should_retry_existing_record(r) for r in records.values())


if __name__ == "__main__":
    if not os.path.isfile(sys.argv[1]):
        sys.exit(f"no answer file: {sys.argv[1]}")
    print(count_errors(sys.argv[1]))
