"""Build the inputs of one run: train parquet, in-training evaluation parquet, standalone benchmark JSONs.

Full mode: all training rows (row_index added to extra_info), the fast set, the 6 benchmark JSONs.
Pilot mode: the N training prompts with the most prompt tokens first, then N other rows (N: --pilot-train-rows, default 96);
for each benchmark the item with the most image pixels and random.Random(0).sample(rest, 19).
"""

import argparse
import json
import math
import os
import random
import sys

import datasets
from PIL import Image
from transformers import AutoTokenizer

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "eval"))
from infer import make_sample_uid  # noqa: E402

FAST = ["vstar", "zoombench", "hrbench-4k", "hrbench-8k"]
FULL = FAST + ["mme-realworld", "mme-realworld-cn"]
BENCH_JSON = {
    "vstar": "vstar.json",
    "zoombench": "zoombench.json",
    "hrbench-4k": "hr_bench_4k.json",
    "hrbench-8k": "hr_bench_8k.json",
    "mme-realworld": "MME_RealWorld.json",
    "mme-realworld-cn": "MME_RealWorld_CN.json",
}
PILOT_TRAIN_FIRST = 96  # default of --pilot-train-rows
PILOT_PER_BENCH_RANDOM = 19


class PromptCounter:
    """Prompt token count = text tokens of the rendered template + image tokens of the resized image."""

    def __init__(self, model_dir, chat_template_file):
        self.tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
        with open(chat_template_file) as f:
            self.template = f.read()
        with open(os.path.join(model_dir, "preprocessor_config.json")) as f:
            cfg = json.load(f)
        self.factor = cfg["patch_size"] * cfg["merge_size"]
        self.min_pixels = cfg["size"]["shortest_edge"]
        self.max_pixels = cfg["size"]["longest_edge"]

    def image_tokens(self, path):
        with Image.open(path) as im:
            w, h = im.size
        f = self.factor
        h_bar = max(f, round(h / f) * f)
        w_bar = max(f, round(w / f) * f)
        if h_bar * w_bar > self.max_pixels:
            beta = math.sqrt((h * w) / self.max_pixels)
            h_bar = max(f, math.floor(h / beta / f) * f)
            w_bar = max(f, math.floor(w / beta / f) * f)
        elif h_bar * w_bar < self.min_pixels:
            beta = math.sqrt(self.min_pixels / (h * w))
            h_bar = math.ceil(h * beta / f) * f
            w_bar = math.ceil(w * beta / f) * f
        return (h_bar // f) * (w_bar // f), w * h

    def count(self, content, image_path):
        parts = []
        for i, seg in enumerate(content.split("<image>")):
            if i:
                parts.append({"type": "image"})
            if seg:
                parts.append({"type": "text", "text": seg})
        text = self.tok.apply_chat_template(
            [{"role": "user", "content": parts}], chat_template=self.template, tokenize=False, add_generation_prompt=True
        )
        n_img, pixels = self.image_tokens(image_path)
        # the rendered text holds one <|image_pad|> per image; the processor expands it to n_img tokens
        return len(self.tok(text, add_special_tokens=False).input_ids) - 1 + n_img, pixels


def build_train(src_parquet, out_path, pilot, counter, lengths, pilot_rows=PILOT_TRAIN_FIRST):
    ds = datasets.load_dataset("parquet", data_files=src_parquet, split="train")
    ds = ds.map(lambda ex, i: {"extra_info": {**ex["extra_info"], "row_index": i}}, with_indices=True)
    counts = [counter.count(ex["prompt"][0]["content"], ex["images"][0]["path"])[0] for ex in ds]
    lengths["train"] = summarize(counts)
    if pilot:
        order = sorted(range(len(ds)), key=lambda i: (-counts[i], i))
        first = order[:pilot_rows]
        rest = sorted(order[pilot_rows:])
        second = random.Random(0).sample(rest, pilot_rows)
        ds = ds.select(first + second)
        lengths["pilot_train_rows"] = {"update1": first, "update2": second}
    ds.to_parquet(out_path)
    return len(ds)


def pick_items(items, counter, pilot):
    """Return the list of positions (idx values) of the items to use."""
    if not pilot:
        return list(range(len(items)))
    pixels = [counter.image_tokens(it["images"][0])[1] for it in items]
    top = max(range(len(items)), key=lambda i: (pixels[i], -i))
    rest = [i for i in range(len(items)) if i != top]
    return [top] + random.Random(0).sample(rest, PILOT_PER_BENCH_RANDOM)


def build_eval(eval_data_dir, out_dir, val_path, pilot, counter, lengths):
    os.makedirs(out_dir, exist_ok=True)
    val_rows = []
    selection = {}
    for bench in FULL:
        with open(os.path.join(eval_data_dir, BENCH_JSON[bench])) as f:
            items = json.load(f)
        idx = pick_items(items, counter, pilot)
        chosen = [items[i] for i in idx]
        selection[bench] = idx
        with open(os.path.join(out_dir, BENCH_JSON[bench]), "w") as f:
            json.dump(chosen, f, ensure_ascii=False, indent=2)
        counts = []
        for it in chosen:
            query = it.get("query", "").replace("<image>", "").strip()
            n, _ = counter.count("<image>" + query, it["images"][0])
            counts.append(n)
            if bench in FAST:
                val_rows.append(
                    {
                        "data_source": "zoom-bench",
                        "prompt": [{"role": "user", "content": "<image>" + query}],
                        "images": [{"path": it["images"][0]}],
                        "ability": "visual_question_answering",
                        "reward_model": {"style": "rule", "ground_truth": it.get("response", "")},
                        "extra_info": {
                            "row_index": len(val_rows),
                            "item": f"{bench}|{make_sample_uid(it, bench)}",
                        },
                    }
                )
        lengths[bench] = summarize(counts)
    datasets.Dataset.from_list(val_rows).to_parquet(val_path)
    return selection, len(val_rows)


def summarize(counts):
    s = sorted(counts)
    return {
        "n": len(s),
        "max": s[-1],
        "p50": s[len(s) // 2],
        "p90": s[int(len(s) * 0.9)],
        "over_8192": sum(c > 8192 for c in s),
        "over_9216": sum(c > 9216 for c in s),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir", required=True)
    p.add_argument("--train-parquet", required=True)
    p.add_argument("--eval-data-dir", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--pilot-train-rows", type=int, default=PILOT_TRAIN_FIRST,
                   help="pilot: training rows of each update (the most prompt tokens first, then a random sample)")
    a = p.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    counter = PromptCounter(a.model_dir, os.path.join(REPO, "chat_templates", "perception_chat_template_qwen35.jinja"))
    lengths = {}
    n_train = build_train(a.train_parquet, os.path.join(a.out_dir, "train.parquet"), a.pilot, counter, lengths,
                          a.pilot_train_rows)
    selection, n_val = build_eval(
        a.eval_data_dir, os.path.join(a.out_dir, "eval_json"), os.path.join(a.out_dir, "val_fast.parquet"),
        a.pilot, counter, lengths,
    )
    info = {"pilot": a.pilot, "train_rows": n_train, "val_rows": n_val, "selection": selection, "prompt_tokens": lengths}
    with open(os.path.join(a.out_dir, "INPUTS.json"), "w") as f:
        json.dump(info, f, indent=1)
    print(json.dumps({"train_rows": n_train, "val_rows": n_val, "prompt_tokens": lengths}, indent=1))


if __name__ == "__main__":
    main()
