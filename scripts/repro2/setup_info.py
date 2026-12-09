"""Write SETUP.json: code, package versions, model and data revisions with sha256, GPU memory at the start."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def hf_revision(local_dir):
    """Commit hash from the metadata that huggingface_hub writes for a local_dir download."""
    meta_dir = os.path.join(local_dir, ".cache", "huggingface", "download")
    revs = set()
    if os.path.isdir(meta_dir):
        for root, _, files in os.walk(meta_dir):
            for name in files:
                if name.endswith(".metadata"):
                    with open(os.path.join(root, name)) as f:
                        revs.add(f.readline().strip())
    return sorted(revs)


def files_of(directory):
    out = []
    for name in sorted(os.listdir(directory)):
        p = os.path.join(directory, name)
        if os.path.isfile(p):
            out.append(p)
    return out


def cmd(args):
    return subprocess.run(args, capture_output=True, text=True).stdout.strip()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--repo", required=True)
    p.add_argument("--model", action="append", default=[], help="name=dir")
    p.add_argument("--data-file", action="append", default=[], help="name=file")
    p.add_argument("--data-dir", action="append", default=[], help="name=dir with HF download metadata")
    p.add_argument("--model-server-args", default="", help="options of each standalone model server (B, P, O)")
    p.add_argument("--cgroup-dir", required=True, help="cgroup directory of the container")
    a = p.parse_args()

    import importlib.metadata as md

    import torch
    import transformers
    import verl
    import vllm

    # Setup item 2: each installed version that differs from requirements.txt
    req_diff = {}
    with open(os.path.join(a.repo, "requirements.txt")) as f:
        for line in f:
            line = line.split("#")[0].strip()
            if "==" not in line:
                continue
            name, want = (s.strip() for s in line.split("==", 1))
            try:
                have = md.version(name.split("[")[0])
            except md.PackageNotFoundError:
                have = None
            if have != want:
                req_diff[name] = {"requirements": want, "installed": have}

    info = {
        "commit": cmd(["git", "-C", a.repo, "rev-parse", "HEAD"]),
        "tracked_changes": cmd(["git", "-C", a.repo, "status", "--porcelain", "--untracked-files=no"]),
        "image_id": os.environ.get("IMAGE_ID", "NOT_GIVEN"),
        "versions": {"torch": torch.__version__, "transformers": transformers.__version__, "vllm": vllm.__version__},
        "verl_path": os.path.dirname(verl.__file__),
        "python": os.path.realpath(sys.executable),
        "requirements_differences": req_diff,
        "judge_server": cmd([os.environ.get("JUDGE_VLLM", "vllm"), "--version"]),
        "model_server_args": a.model_server_args,
        "env": {k: os.environ.get(k) for k in ["PILOT", "MAX_PROMPT_LENGTH", "MAX_MODEL_LEN", "OUTPUT_ROOT"]},
        "container_memory": {
            "cgroup_dir": a.cgroup_dir,
            "memory.max": open(os.path.join(a.cgroup_dir, "memory.max")).read().strip(),
            "memory.swap.max": open(os.path.join(a.cgroup_dir, "memory.swap.max")).read().strip(),
            "dev_shm_bytes": os.statvfs("/dev/shm").f_frsize * os.statvfs("/dev/shm").f_blocks,
        },
        "gpu_memory_at_start": cmd(
            ["nvidia-smi", "--query-gpu=index,uuid,name,memory.used,memory.total", "--format=csv,noheader"]
        ).splitlines(),
        "models": {},
        "data": {},
    }
    jobs = {}
    with ProcessPoolExecutor(max_workers=8) as pool:
        for spec in a.model:
            name, d = spec.split("=", 1)
            info["models"][name] = {"dir": d, "hf_revision": hf_revision(d), "files": {}}
            for f in files_of(d):
                jobs[pool.submit(sha256, f)] = ("models", name, f)
        for spec in a.data_file:
            name, f = spec.split("=", 1)
            info["data"][name] = {"file": f, "realpath": os.path.realpath(f)}
            jobs[pool.submit(sha256, f)] = ("data", name, f)
        for spec in a.data_dir:
            name, d = spec.split("=", 1)
            info["data"][name] = {"dir": d, "hf_revision": hf_revision(d)}
        for fut, (kind, name, f) in jobs.items():
            if kind == "models":
                info["models"][name]["files"][os.path.basename(f)] = {"bytes": os.path.getsize(f), "sha256": fut.result()}
            else:
                info["data"][name].update({"bytes": os.path.getsize(f), "sha256": fut.result()})
    with open(a.out, "w") as f:
        json.dump(info, f, indent=1)


if __name__ == "__main__":
    main()
