"""Test of RayPPOTrainer._prepare_opsd_teacher_messages with the chat template of the run, and of
RayPPOTrainer._write_teacher_prompt_check on a small fake batch.

Usage: python scripts/opsd1/test_teacher_prompt_check.py --tokenizer-dir <model B> --out <json>
"""

import argparse
import json
import os
import sys
import tempfile
from types import SimpleNamespace

import numpy as np
import torch
from transformers import AutoTokenizer

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
from omegaconf import OmegaConf  # noqa: E402

from verl.trainer.ppo.ray_trainer import RayPPOTrainer  # noqa: E402

ACTOR_YAML = os.path.join(REPO, "verl", "trainer", "config", "actor", "actor.yaml")
CHAT_TEMPLATE = os.path.join(REPO, "chat_templates", "perception_chat_template_qwen35.jinja")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tokenizer-dir", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    tok = AutoTokenizer.from_pretrained(a.tokenizer_dir, trust_remote_code=True)
    with open(CHAT_TEMPLATE) as f:
        template = f.read()
    hint_template = OmegaConf.load(ACTOR_YAML).self_distillation.answer_hint_template
    results = {}

    # 1. rendered teacher text = rendered student text with the hint before the end of the last user message
    student_msgs = [{"role": "user", "content": [{"type": "image", "image": "x.jpg"}, {"type": "text", "text": "Which one?\n(A) a\n(B) b"}]}]
    teacher_msgs = RayPPOTrainer._prepare_opsd_teacher_messages(None, student_msgs, "B", hint_template)
    s = tok.apply_chat_template(student_msgs, chat_template=template, tokenize=False, add_generation_prompt=True)
    t = tok.apply_chat_template(teacher_msgs, chat_template=template, tokenize=False, add_generation_prompt=True)
    hint = hint_template.format(answer="B")
    end = s.rfind("<|im_end|>")
    results["rendered_teacher_equals_student_with_hint"] = t == s[:end] + hint + s[end:]
    results["student_messages_unchanged"] = len(student_msgs[0]["content"]) == 2

    # 2. TEACHER_PROMPT_CHECK.json on a fake batch of 4 rows (uids a, a, b, c), left-padded prompts
    texts = [s, s + "", s.replace("Which one?", "Which one of these two?"), s.replace("Which", "What")]
    answers = ["B", "B", "A", "C"]
    ids = [tok(x, add_special_tokens=False).input_ids for x in texts]
    width = max(len(x) for x in ids)
    pad = tok.pad_token_id or 0
    prompts = torch.tensor([[pad] * (width - len(x)) + x for x in ids])
    mask = torch.tensor([[0] * (width - len(x)) + [1] * len(x) for x in ids])
    response = torch.tensor([[1, 2, 3]] * 4)
    attention_mask = torch.cat([mask, torch.ones_like(response)], dim=1)
    pv = [torch.arange(12, dtype=torch.float32).reshape(3, 4) for _ in range(4)]
    grid = torch.tensor([[1, 1, 3]])
    student_mm = [{"pixel_values": v, "image_grid_thw": grid, "images_seqlens": torch.tensor([3])} for v in pv]
    teacher_mm = [{"pixel_values": v.clone(), "image_grid_thw": grid.clone()} for v in pv]
    teacher_mm[2]["pixel_values"][1, 2] += 0.5  # row 2: one differing value
    teacher_ids, starts = [], []
    for x, ans in zip(texts, answers, strict=True):
        e = x.rfind("<|im_end|>")
        tid = tok(x[:e] + hint_template.format(answer=ans) + x[e:], add_special_tokens=False).input_ids
        teacher_ids.append(torch.tensor(tid + [1, 2, 3]))
        starts.append(torch.tensor(len(tid)))
    batch = SimpleNamespace(
        batch={"prompts": prompts, "attention_mask": attention_mask},
        non_tensor_batch={"uid": np.array(["a", "a", "b", "c"], dtype=object), "multi_modal_inputs": np.array(student_mm, dtype=object)},
    )
    stub = SimpleNamespace(tokenizer=tok, global_steps=1, _image_tensor_difference=RayPPOTrainer._image_tensor_difference)
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "TEACHER_PROMPT_CHECK.json")
        os.environ["TEACHER_PROMPT_CHECK_PATH"] = path
        RayPPOTrainer._write_teacher_prompt_check(stub, batch, answers, hint_template, teacher_ids, starts, teacher_mm, 10240)
        with open(path) as f:
            rec = json.load(f)
        first_mtime = os.path.getmtime(path)
        RayPPOTrainer._write_teacher_prompt_check(stub, batch, answers, hint_template, teacher_ids, starts, teacher_mm, 10240)
        results["second_call_keeps_file"] = os.path.getmtime(path) == first_mtime
    rows = {r["row"]: r for r in rec["rows"]}
    # the longest prompt is row 2; then the first rows of the other uids: row 0 (a), row 3 (c)
    results["rows_selected"] = [r["row"] for r in rec["rows"]] == [2, 0, 3]
    results["text_check_true"] = all(r["teacher_text_equals_student_text_with_hint_before_end_of_user_turn"] for r in rec["rows"])
    results["hint_present"] = all(r["hint_in_teacher_text"] for r in rec["rows"])
    results["token_counts"] = all(r["student_prompt_tokens"] == len(ids[r["row"]]) and r["teacher_prompt_tokens"] == int(starts[r["row"]])
                                  for r in rec["rows"])
    results["equal_rows_flag_true"] = rows[0]["pixel_values_equal"] and rows[0]["image_grid_thw_equal"] and rows[0]["difference"] is None
    d2 = rows[2]["difference"]
    results["differing_row_reported"] = (not rows[2]["pixel_values_equal"]) and rows[2]["image_grid_thw_equal"] and d2 is not None \
        and d2["differing_value_count"] == 1 and d2["first_differing"][0]["flat_index"] == 6 \
        and d2["first_differing"][0]["teacher"] - d2["first_differing"][0]["student"] == 0.5
    results["pass"] = all(v for k, v in results.items())
    with open(a.out, "w") as f:
        json.dump(results, f, indent=1)
    print(json.dumps(results, indent=1))
    if not results["pass"]:
        raise SystemExit("test_teacher_prompt_check: a check failed")


if __name__ == "__main__":
    main()
