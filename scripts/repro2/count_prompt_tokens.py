"""Prompt token counts through the image path of verl (process_image) and the processor with the training chat template.

Counts every training row and every item of the fast set. Writes a JSON summary with the largest count of each set.
"""

import argparse
import json
import os
import sys
from multiprocessing import Pool

import datasets

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "eval"))

FAST_JSON = {"vstar": "vstar.json", "zoombench": "zoombench.json", "hrbench-4k": "hr_bench_4k.json", "hrbench-8k": "hr_bench_8k.json"}
_proc = None
_tmpl = None


def init(model_dir):
    global _proc, _tmpl
    from transformers import AutoProcessor

    _proc = AutoProcessor.from_pretrained(model_dir, trust_remote_code=True)
    with open(os.path.join(REPO, "chat_templates", "perception_chat_template_qwen35.jinja")) as f:
        _tmpl = f.read()


def count(job):
    from verl.utils.dataset.vision_utils import process_image

    content, image_path = job
    parts = []
    for i, seg in enumerate(content.split("<image>")):
        if i:
            parts.append({"type": "image"})
        if seg:
            parts.append({"type": "text", "text": seg})
    img = process_image({"path": image_path}, image_patch_size=_proc.image_processor.patch_size)
    text = _proc.apply_chat_template([{"role": "user", "content": parts}], chat_template=_tmpl, tokenize=False,
                                     add_generation_prompt=True)
    return int(_proc(text=[text], images=[img], return_tensors="pt")["input_ids"].shape[-1])


def summary(counts, names):
    i = max(range(len(counts)), key=lambda k: counts[k])
    return {"n": len(counts), "max": counts[i], "max_item": names[i], "over_8192": sum(c > 8192 for c in counts),
            "over_16896": sum(c > 16896 for c in counts), "counts": dict(zip(names, counts))}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir", required=True)
    p.add_argument("--train-parquet", required=True)
    p.add_argument("--eval-data-dir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--workers", type=int, default=32)
    a = p.parse_args()
    from infer import make_sample_uid

    sets = {}
    ds = datasets.load_dataset("parquet", data_files=a.train_parquet, split="train")
    sets["train"] = ([(ex["prompt"][0]["content"], ex["images"][0]["path"]) for ex in ds], [str(i) for i in range(len(ds))])
    for bench, fname in FAST_JSON.items():
        with open(os.path.join(a.eval_data_dir, fname)) as f:
            items = json.load(f)
        jobs = [("<image>" + it.get("query", "").replace("<image>", "").strip(), it["images"][0]) for it in items]
        sets[bench] = (jobs, [make_sample_uid(it, bench) for it in items])
    res = {}
    with Pool(a.workers, initializer=init, initargs=(a.model_dir,)) as pool:
        for name, (jobs, names) in sets.items():
            counts = pool.map(count, jobs, chunksize=8)
            res[name] = summary(counts, names)
            print(name, json.dumps({k: v for k, v in res[name].items() if k != "counts"}), flush=True)
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
