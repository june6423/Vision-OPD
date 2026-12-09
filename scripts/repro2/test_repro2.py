"""Unit tests of the run helpers. Run: python -m pytest scripts/repro2/test_repro2.py"""

import ast
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from types import SimpleNamespace

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
FAST = {"vstar": "vstar.json", "zoombench": "zoombench.json", "hrbench-4k": "hr_bench_4k.json", "hrbench-8k": "hr_bench_8k.json"}


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def score_module():
    return load("score_evalsteps", os.environ.get("SCORE_EVALSTEPS_PATH", os.path.join(HERE, "score_evalsteps.py")))


def test_score_evalsteps_ignores_val_seconds(tmp_path, monkeypatch):
    """The trainer writes val_seconds.tsv beside the <step>.jsonl files; scoring must not read it as a step."""
    out = tmp_path / "out"
    (out / "inputs" / "eval_json").mkdir(parents=True)
    for fname in FAST.values():
        (out / "inputs" / "eval_json" / fname).write_text("[]")
    raw = out / "evalsteps_raw"
    raw.mkdir()
    (raw / "val_seconds.tsv").write_text("step\tstart\tend\tseconds\n0\t1\t2\t1\n")
    for step in (0, 10):  # already scored steps: main() skips them without a judge call
        (out / "evalsteps" / str(step)).mkdir(parents=True)
        (out / "evalsteps" / str(step) / "DONE").write_text("")
        (raw / f"{step}.jsonl").write_text("")
    mod = score_module()
    monkeypatch.setattr(sys, "argv", ["score_evalsteps.py", "--out", str(out), "--judge-api-base", "x", "--judge-model", "y"])
    mod.main()


def test_step_files_order(tmp_path):
    for n in ["10.jsonl", "2.jsonl", "0.jsonl", "val_seconds.tsv", "65.jsonl"]:
        (tmp_path / n).write_text("")
    assert score_module().step_files(str(tmp_path)) == [(0, "0.jsonl"), (2, "2.jsonl"), (10, "10.jsonl"), (65, "65.jsonl")]


def validation_condition():
    """The test expression of the `if` that calls self._validate() inside the training loop of ray_trainer.py."""
    path = os.path.join(REPO, "verl", "trainer", "ppo", "ray_trainer.py")
    tree = ast.parse(open(path).read())
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.If) and "test_freq" in ast.unparse(node.test):
            body = ast.unparse(ast.Module(body=node.body, type_ignores=[]))
            if "self._validate()" in body:
                found.append(node)
    assert len(found) == 1, f"expected one validation if, found {len(found)}"
    node = found[0]
    return compile(ast.Expression(node.test), path, "eval"), node.lineno


@pytest.mark.parametrize("total,test_freq,expected", [(65, 10, [10, 20, 30, 40, 50, 60, 65]), (2, 1, [1, 2])])
def test_validation_steps(total, test_freq, expected):
    """FULL: test_freq 10, 65 updates -> after updates 10..60 and 65 (is_last_step). Pilot: test_freq 1, 2 updates."""
    code, _ = validation_condition()
    got = []
    for step in range(1, total + 1):
        trainer = SimpleNamespace(val_reward_fn=object(), global_steps=step,
                                  config=SimpleNamespace(trainer=SimpleNamespace(test_freq=test_freq)))
        is_last_step = step >= total  # ray_trainer.py: is_last_step = self.global_steps >= self.total_training_steps
        if eval(code, {}, {"self": trainer, "is_last_step": is_last_step}):
            got.append(step)
    assert got == expected


def test_is_last_step_definition():
    src = open(os.path.join(REPO, "verl", "trainer", "ppo", "ray_trainer.py")).read()
    assert src.count("is_last_step = self.global_steps >= self.total_training_steps") == 1


@pytest.mark.parametrize("phases,expected", [
    ("all", ["prepare_data.py", "infer.py", "judge_qwenlm.py", "cal_acc.py"]),
    ("infer", ["prepare_data.py", "infer.py"]),
    ("judge", ["judge_qwenlm.py", "cal_acc.py"]),
])
def test_run_eval_phases(tmp_path, phases, expected):
    shutil.copy(os.path.join(REPO, "eval", "run_eval.sh"), tmp_path)
    log = tmp_path / "calls.txt"
    for name in ["prepare_data.py", "infer.py", "judge_qwenlm.py", "cal_acc.py"]:
        (tmp_path / name).write_text(f"import sys\nopen({str(log)!r}, 'a').write({name!r} + ' ' + ' '.join(sys.argv[1:]) + '\\n')\n")
    env = dict(os.environ, RUN_PHASES=phases, BENCHMARK="vstar", API_BASE="http://127.0.0.1:1/v1/", OPENAI_MODEL_ID="B",
               MODEL_NAME="B", ENABLE_THINKING="False", MAX_TOKENS="8192", JUDGE_API_BASE="http://127.0.0.1:2/v1",
               JUDGE_MODEL="judge")
    shim = tmp_path / "bin"
    shim.mkdir()
    (shim / "python3").symlink_to(sys.executable)
    env["PATH"] = f"{shim}:{env['PATH']}"
    subprocess.run(["bash", str(tmp_path / "run_eval.sh")], env=env, check=True, capture_output=True)
    calls = log.read_text().splitlines()
    assert [c.split()[0] for c in calls] == expected
    # the arguments of each script are the same in every phase setting
    if phases != "all":
        for c in calls:
            assert "--benchmark vstar" in c


def test_answer_errors(tmp_path):
    mod = load("answer_errors", os.path.join(HERE, "answer_errors.py"))
    d = tmp_path / "model_answer" / "vstar"
    d.mkdir(parents=True)
    f = d / "B_seed42_answer.jsonl"
    rows = [{"sample_uid": "a", "model_answer": "A"}, {"sample_uid": "b", "model_answer": "[API_ERROR] x"},
            {"sample_uid": "c", "model_answer": ""}]
    f.write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert mod.count_errors(str(f)) == 2


def test_proc_mem_sample(tmp_path):
    """proc_mem.sample writes one row for each process at or above the RSS limit, with its command."""
    mod = load("proc_mem", os.path.join(HERE, "proc_mem.py"))
    procs = {"101": (900000, b"ray::WorkerDict.actor_rollout_update_actor\0"), "102": (1000, b"sleep\x0010\0")}
    for pid, (rss, cmd) in procs.items():
        (tmp_path / pid).mkdir()
        (tmp_path / pid / "status").write_text(
            f"Name:\tx\nPPid:\t7\nVmRSS:\t{rss} kB\nRssAnon:\t{rss - 300} kB\nRssFile:\t100 kB\nRssShmem:\t200 kB\n")
        (tmp_path / pid / "cmdline").write_bytes(cmd)
    (tmp_path / "self").mkdir()
    rows = mod.sample(str(tmp_path), 512 * 1024, 5)
    assert rows == ["5, 101, 7, 899700, 100, 200, ray::WorkerDict.actor_rollout_update_actor\n"]


def test_check_prepare_data_row_form():
    """The temporary data dir prefix is replaced before hashing; a changed row or a missing row is a difference."""
    mod = load("check_prepare_data", os.path.join(HERE, "check_prepare_data.py"))

    def rows(prefix, answer="A"):
        return [{"images": [{"path": prefix + "images/1.jpg"}], "bbox_images": [{"path": prefix + "teacher_images/1.jpg"}],
                 "extra_info": {"answer": answer}}]

    run = mod.row_digests(rows("/run/data/"))
    assert mod.compare(run, mod.row_digests(rows("/tmp/x/"), "/tmp/x/", "/run/data/"))["equal"]
    r = mod.compare(run, mod.row_digests(rows("/tmp/x/", "B"), "/tmp/x/", "/run/data/"))
    assert not r["equal"] and r["first_difference"] == 0
    r = mod.compare(run + run, run)
    assert not r["equal"] and r["first_difference"] == 1


def test_model_norms_maps_key_names(tmp_path):
    """model_norms pairs language_model.model.* / visual.* keys with model.language_model.* / model.visual.* keys."""
    import torch
    from safetensors.torch import save_file

    mod = load("tables", os.path.join(HERE, "tables.py"))
    base, other = tmp_path / "B", tmp_path / "P"
    base.mkdir()
    other.mkdir()
    save_file({"model.language_model.layers.0.w": torch.zeros(2, 2), "model.visual.blocks.0.w": torch.zeros(3),
               "mtp.fc.weight": torch.zeros(2, 2)}, str(base / "model.safetensors"))
    save_file({"language_model.model.layers.0.w": torch.full((2, 2), 1.0), "visual.blocks.0.w": torch.full((3,), 2.0),
               "lm_head.weight": torch.zeros(2, 2)}, str(other / "model.safetensors"))
    rows, totals = mod.model_norms(str(base), {"P": str(other)})
    assert totals["P-B"]["norm_all"] == pytest.approx((4 * 1.0 + 3 * 4.0) ** 0.5)
    assert totals["P-B"]["unmatched"] == ["lm_head.weight", "mtp.fc.weight"]
    assert totals["P-B"]["matched"] == 2
    assert rows == [{"pair": "P-B", "matrix": "model.language_model.layers.0.w", "norm": pytest.approx(2.0)}]
    # an unmatched key that is not lm_head.weight or mtp.* stops the table
    save_file({"language_model.model.layers.0.w": torch.zeros(2, 2), "visual.blocks.0.w": torch.zeros(3),
               "visual.extra.w": torch.zeros(1)}, str(other / "model.safetensors"))
    with pytest.raises(SystemExit, match="visual.extra.w"):
        mod.model_norms(str(base), {"P": str(other)})
    # a shape difference stops the table
    save_file({"language_model.model.layers.0.w": torch.zeros(2, 3), "visual.blocks.0.w": torch.zeros(3)},
              str(other / "model.safetensors"))
    with pytest.raises(SystemExit, match="shape differs"):
        mod.model_norms(str(base), {"P": str(other)})
