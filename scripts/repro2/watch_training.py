"""Stop the training process group when a loss is NaN or a finished step has fewer responses than expected.

It writes <out>/WATCH_STOP.txt with the reason before it sends SIGTERM to the process group.
"""

import argparse
import json
import math
import os
import signal
import time


def bad_loss(metrics_path):
    if not os.path.exists(metrics_path):
        return None
    with open(metrics_path) as f:
        for line in f:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            for k, v in row.get("data", {}).items():
                if "loss" in k and isinstance(v, (int, float)) and not math.isfinite(v):
                    return f"step {row.get('step')}: {k}={v}"
    return None


def short_step(rollout_dir, expected):
    if not os.path.isdir(rollout_dir):
        return None
    steps = sorted(int(n.split(".")[0]) for n in os.listdir(rollout_dir) if n.endswith(".jsonl"))
    for s in steps[:-1]:  # the newest file may still be written
        with open(os.path.join(rollout_dir, f"{s}.jsonl")) as f:
            n = sum(1 for _ in f)
        if n < expected:
            return f"step {s}: {n} responses, expected {expected}"
    return None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pgid", type=int, required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--expected", type=int, default=768)
    p.add_argument("--interval", type=int, default=30)
    a = p.parse_args()
    metrics = os.path.join(a.out, "train_metrics.jsonl")
    rollouts = os.path.join(a.out, "rollouts")
    while True:
        try:
            os.killpg(a.pgid, 0)
        except ProcessLookupError:
            return
        reason = bad_loss(metrics) or short_step(rollouts, a.expected)
        if reason:
            with open(os.path.join(a.out, "WATCH_STOP.txt"), "w") as f:
                f.write(reason + "\n")
            os.killpg(a.pgid, signal.SIGTERM)
            return
        time.sleep(a.interval)


if __name__ == "__main__":
    main()
