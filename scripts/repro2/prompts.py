"""Rendered prompts for PROMPTS.json.

render:   the prompt of the first item of each benchmark for one served model, from the server
          (/tokenize with the request of eval/infer.py, then decode) and from the processor of the model directory.
assemble: join the model files with the first training row and the first in-training evaluation row,
          check the think block and list each difference between B, P and O.
"""

import argparse
import difflib
import json
import os
import re
import sys
import urllib.request

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "eval"))

EMPTY_THINK = "<think>\n\n</think>\n\n"


def collapse(text):
    return re.sub(r"((<\|[a-z_]+\|>))\1+", lambda m: f"{m.group(2)}x{len(m.group(0)) // len(m.group(2))}", text)


def messages_for(item, bench):
    from infer import image_to_data_uri, pick_image_path

    query = item.get("query", "").replace("<image>", "").strip()
    return [
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": image_to_data_uri(pick_image_path(item), bench)}},
                {"type": "text", "text": query},
            ],
        }
    ]


def render(a):
    from transformers import AutoProcessor

    proc = AutoProcessor.from_pretrained(a.model_dir, trust_remote_code=True)
    out = {}
    for bench, fname in json.loads(a.benches).items():
        with open(os.path.join(a.eval_json_dir, fname)) as f:
            item = json.load(f)[0]
        msgs = messages_for(item, bench)
        entry = {}
        body = {
            "model": a.tag,
            "messages": msgs,
            "add_generation_prompt": True,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        try:
            req = urllib.request.Request(
                f"http://127.0.0.1:{a.port}/tokenize", json.dumps(body).encode(), {"Content-Type": "application/json"}
            )
            tokens = json.load(urllib.request.urlopen(req, timeout=600))["tokens"]
            entry["server"] = collapse(proc.tokenizer.decode(tokens, skip_special_tokens=False))
        except Exception as e:  # the processor rendering below stays the record
            entry["server_error"] = repr(e)
        hf_msgs = [{"role": "user", "content": [{"type": "image"}, msgs[0]["content"][1]]}]
        entry["processor"] = proc.apply_chat_template(
            hf_msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        out[bench] = entry
    with open(a.out, "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


def first_prompt_raw(path):
    with open(path) as f:
        for line in f:
            row = json.loads(line)
            if row.get("prompt_raw"):
                return row["prompt_raw"]
    return None


def assemble(a):
    res = {"models": {}, "training_row": None, "in_training_eval_item": None, "checks": {}, "differences": {}}
    for tag in a.tags.split(","):
        path = os.path.join(a.prompt_dir, f"{tag}.json")
        if os.path.exists(path):
            with open(path) as f:
                res["models"][tag] = json.load(f)
    rollout_files = sorted((n for n in os.listdir(a.rollout_dir) if n.endswith(".jsonl") and n[:-6].isdigit()),
                           key=lambda s: int(s[:-6]))
    res["training_row"] = first_prompt_raw(os.path.join(a.rollout_dir, rollout_files[0]))
    res["in_training_eval_item"] = first_prompt_raw(os.path.join(a.evalsteps_raw_dir, "0.jsonl"))
    for name in ["training_row", "in_training_eval_item"]:
        res["checks"][name] = {"ends_with_empty_think": bool(res[name] and res[name].endswith(EMPTY_THINK))}
    for tag, benches in res["models"].items():
        for bench, entry in benches.items():
            text = entry.get("server") or entry["processor"]
            res["checks"][f"{tag}/{bench}"] = {
                "source": "server" if entry.get("server") else "processor",
                "ends_with_empty_think": text.endswith(EMPTY_THINK),
                "think_open_count": text.count("<think>"),
            }
    tags = sorted(res["models"])
    for i, t1 in enumerate(tags):
        for t2 in tags[i + 1 :]:
            for bench in res["models"][t1]:
                x = res["models"][t1][bench]
                y = res["models"][t2].get(bench, {})
                tx = x.get("server") or x["processor"]
                ty = y.get("server") or y.get("processor", "")
                diff = list(difflib.unified_diff(tx.splitlines(), ty.splitlines(), t1, t2, lineterm="", n=0))
                res["differences"][f"{t1}-{t2}/{bench}"] = diff
    with open(a.out, "w") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="mode", required=True)
    r = sub.add_parser("render")
    r.add_argument("--tag", required=True)
    r.add_argument("--model-dir", required=True)
    r.add_argument("--port", required=True)
    r.add_argument("--eval-json-dir", required=True)
    r.add_argument("--benches", required=True, help="JSON object bench -> json file name")
    r.add_argument("--out", required=True)
    s = sub.add_parser("assemble")
    s.add_argument("--prompt-dir", required=True)
    s.add_argument("--rollout-dir", required=True)
    s.add_argument("--evalsteps-raw-dir", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--tags", default="B,P,O", help="comma-separated model tags of the prompt files")
    a = p.parse_args()
    render(a) if a.mode == "render" else assemble(a)


if __name__ == "__main__":
    main()
