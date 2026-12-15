"""RESUME_CHECK.json from logs/resume_check.jsonl of a run with one stop and one resume.

Events: init (each start), save (each checkpoint), stop (next batch before the stop),
load (the resume), resume (next batch after the resume).
"""

import argparse
import json

KEYS = ["global_step", "next_global_step", "next_batch_row_index", "lr_next_update", "optimizer_steps",
        "muon_momentum_sha256", "adamw_moments_sha256", "teacher_sha256", "actor_sha256"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--events", required=True)
    p.add_argument("--checkpoints-at-stop", required=True, help="file with one checkpoint folder name per line")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    with open(a.events) as f:
        ev = [json.loads(line) for line in f if line.strip()]
    stop_i = next(i for i, e in enumerate(ev) if e["event"] == "stop")
    save_before = [e for e in ev[:stop_i] if e["event"] == "save"][-1]
    init_first = next(e for e in ev if e["event"] == "init")
    load = next(e for e in ev[stop_i:] if e["event"] == "load")
    resume = next(e for e in ev[stop_i:] if e["event"] == "resume")
    saves_after = [e for e in ev[stop_i:] if e["event"] == "save"]
    before = {**save_before, "next_global_step": ev[stop_i]["next_global_step"],
              "next_batch_row_index": ev[stop_i]["next_batch_row_index"]}
    after = {**load, "next_global_step": resume["next_global_step"], "next_batch_row_index": resume["next_batch_row_index"]}
    before = {k: before.get(k) for k in KEYS}
    after = {k: after.get(k) for k in KEYS}
    with open(a.checkpoints_at_stop) as f:
        ckpts = [line.strip() for line in f if line.strip()]
    equal = {k: before[k] == after[k] for k in KEYS}
    checks = {
        "equal_before_stop_and_after_resume": equal,
        "only_checkpoint_of_stop_step_at_stop": ckpts == [f"global_step_{before['global_step']}"],
        # the saved teacher is the teacher after the EMA update of the saved step
        "teacher_at_save_differs_from_teacher_at_first_start": save_before["teacher_sha256"] != init_first["teacher_sha256"],
        # the update after the resume moves the teacher again
        "teacher_after_next_update_differs_from_loaded": bool(saves_after)
        and saves_after[0]["teacher_sha256"] != load["teacher_sha256"],
        "load_before_first_update_after_resume": ev.index(load) < ev.index(resume),
        # the records hold a digest of the optimizer moments (AdamW, or the AdamW part of FlatMuonAdamW)
        "optimizer_moments_digest_present": before["adamw_moments_sha256"] is not None,
    }
    ok = all(equal.values()) and all(v for k, v in checks.items() if k != "equal_before_stop_and_after_resume")
    res = {"pass": ok, "before_stop": before, "after_resume": after, "checkpoints_at_stop": ckpts, "checks": checks,
           "events": [{k: e.get(k) for k in ("event", "global_step", "next_global_step", "time")} for e in ev]}
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps({"pass": ok, "checks": checks}, indent=1))


if __name__ == "__main__":
    main()
