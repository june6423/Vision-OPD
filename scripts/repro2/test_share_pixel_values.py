"""Unit test: shared pixel_values in AgentLoopWorker give the same rollout batch.

Run: python -m pytest scripts/repro2/test_share_pixel_values.py
The test makes the multi-modal inputs of 3 prompts x 8 responses with the Qwen2-VL image processor
(patch 16, temporal patch 2, merge 2), once with sharing off and once with sharing on. It compares each tensor
of the batch of _postprocess, each multi_modal_inputs tensor, and the same after a pickle round trip and a reorder.
"""

import pickle

import numpy as np
import torch
from PIL import Image
from transformers import BatchFeature
from transformers.models.qwen2_vl.image_processing_qwen2_vl import Qwen2VLImageProcessor

from verl.experimental.agent_loop.agent_loop import AgentLoopMetrics, AgentLoopWorker, _InternalAgentLoopOutput
from verl.protocol import DataProto

N_RESP = 8


class StubTokenizer:
    def decode(self, ids, skip_special_tokens=True):
        return "text"


class StubProcessor:
    """Text part is a stub; the image part is the real Qwen2-VL image processor."""

    def __init__(self):
        self.image_processor = Qwen2VLImageProcessor(
            patch_size=16, temporal_patch_size=2, merge_size=2, min_pixels=65536, max_pixels=16777216,
            image_mean=[0.5, 0.5, 0.5], image_std=[0.5, 0.5, 0.5],
        )

    def __call__(self, text, images, videos=None, video_metadatas=None, return_tensors="pt", do_sample_frames=False):
        out = dict(self.image_processor(images=images, return_tensors="pt"))
        out["input_ids"] = torch.zeros(1, 4, dtype=torch.long)
        out["attention_mask"] = torch.ones(1, 4, dtype=torch.long)
        return BatchFeature(out)


def make_worker(share):
    w = AgentLoopWorker.__new__(AgentLoopWorker)
    w.processor = StubProcessor()
    w.tokenizer = StubTokenizer()
    w._shared_pixel_values = [] if share else None
    return w


def prompt_images():
    rng = np.random.default_rng(0)
    sizes = [(640, 480), (640, 480), (512, 768)]  # prompts 0 and 1: same size, other content
    return [Image.fromarray(rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)) for w, h in sizes]


def rollout(share, order):
    """_postprocess output of the requests in the given order (index = prompt * N_RESP + response)."""
    w = make_worker(share)
    images = prompt_images()
    gen = torch.Generator().manual_seed(1)
    ids = {r: torch.randint(0, 1000, (1, 12), generator=gen) for r in range(len(images) * N_RESP)}
    outs = []
    for r in order:
        p = r // N_RESP
        mm_out = type("O", (), {"multi_modal_data": {"images": [images[p]]}})()
        mm_out.extra_fields = {}
        mmi = w._compute_multi_modal_inputs(mm_out, ids[r])
        outs.append(
            _InternalAgentLoopOutput(
                prompt_ids=ids[r][:, :4], response_ids=ids[r][:, 4:], input_ids=ids[r],
                position_ids=torch.arange(12).unsqueeze(0), response_mask=torch.ones(1, 8, dtype=torch.long),
                attention_mask=torch.ones(1, 12, dtype=torch.long), multi_modal_inputs=mmi,
                multi_modal_data={"images": [images[p]]}, num_turns=2, metrics=AgentLoopMetrics(),
                extra_fields=mm_out.extra_fields,
            )
        )
    return w._postprocess(outs)


def assert_same(a: DataProto, b: DataProto):
    assert sorted(a.batch.keys()) == sorted(b.batch.keys())
    for k in a.batch.keys():
        assert a.batch[k].dtype == b.batch[k].dtype and torch.equal(a.batch[k], b.batch[k]), k
    assert sorted(a.non_tensor_batch.keys()) == sorted(b.non_tensor_batch.keys())
    for x, y in zip(a.non_tensor_batch["multi_modal_inputs"], b.non_tensor_batch["multi_modal_inputs"], strict=True):
        assert sorted(x.keys()) == sorted(y.keys())
        for k in x:
            assert x[k].dtype == y[k].dtype and x[k].shape == y[k].shape and torch.equal(x[k], y[k]), k


def n_storages(d: DataProto):
    return len({m["pixel_values"].untyped_storage().data_ptr() for m in d.non_tensor_batch["multi_modal_inputs"]})


def test_shared_pixel_values_same_batch():
    order = list(range(3 * N_RESP))
    off, on = rollout(False, order), rollout(True, order)
    assert_same(off, on)
    assert n_storages(off) == 3 * N_RESP
    assert n_storages(on) == 3
    assert off.non_tensor_batch["multi_modal_inputs"][0]["pixel_values"].dtype == torch.float32


def test_shared_pixel_values_mixed_order_pickle_reorder():
    order = list(np.random.default_rng(2).permutation(3 * N_RESP))
    off, on = rollout(False, order), rollout(True, order)
    assert_same(off, on)
    on2 = pickle.loads(pickle.dumps(on))
    assert_same(off, on2)
    assert n_storages(on2) == 3  # the shared tensor stays shared after the round trip
    idx = torch.tensor(list(reversed(range(len(on2)))))
    off.reorder(idx)
    on2.reorder(idx)
    assert_same(off, on2)


def test_sharing_is_off_outside_a_call():
    assert AgentLoopWorker._shared_pixel_values is None


# ---------- teacher_multi_modal_inputs of RayPPOTrainer._maybe_build_self_distillation_batch ----------


def teacher_batch(order):
    """Batch of 3 prompts x 8 responses in the given row order (rows of one prompt need not be adjacent)."""
    images = prompt_images()
    gen = torch.Generator().manual_seed(3)
    n = len(order)
    raw_prompt = np.empty(n, dtype=object)
    bbox_images = np.empty(n, dtype=object)
    for row, r in enumerate(order):
        raw_prompt[row] = [{"role": "user", "content": f"prompt {r // N_RESP}"}]
        bbox_images[row] = [images[r // N_RESP]]
    return DataProto.from_dict(
        tensors={
            "input_ids": torch.randint(0, 1000, (n, 12), generator=gen),
            "responses": torch.randint(0, 1000, (n, 8), generator=gen),
            "response_mask": torch.ones(n, 8, dtype=torch.long),
        },
        non_tensors={"raw_prompt": raw_prompt, "bbox_images": bbox_images},
    )


def make_trainer():
    from omegaconf import OmegaConf

    import verl.trainer.ppo.ray_trainer as rt

    t = rt.RayPPOTrainer.__new__(rt.RayPPOTrainer)
    t.config = OmegaConf.create(
        {"actor_rollout_ref": {"actor": {
            "policy_loss": {"loss_mode": "vopd"},
            "self_distillation": {"teacher_always_on": True, "teacher_image_key": "bbox_images",
                                  "max_reprompt_len": 64},
        }}}
    )
    t.tokenizer = type("Tok", (), {"pad_token_id": 0})()
    image_processor = StubProcessor().image_processor
    t._raise_if_response_contains_visual_special_tokens = lambda *a: None
    t._prepare_teacher_messages = lambda raw, imgs, teacher_prompt_messages=None: imgs

    def build_inputs(messages, responses, response_mask, max_prompt_len):  # stub of the prompt part, real images
        mmi = dict(image_processor(images=messages, return_tensors="pt"))
        prompt = torch.zeros(4, dtype=torch.long)
        return (torch.cat([prompt, responses]), torch.cat([torch.ones(4, dtype=torch.long), response_mask]),
                torch.arange(4 + responses.shape[0]), torch.tensor(4), mmi)

    t._build_teacher_prompt_inputs = build_inputs
    return t, rt


def teacher_data(share, order, monkeypatch):
    t, rt = make_trainer()
    if not share:  # sharing off: the share function does nothing
        monkeypatch.setattr(rt, "share_equal_pixel_values", lambda lst: None, raising=False)
    data, _ = t._maybe_build_self_distillation_batch(teacher_batch(order), torch.zeros(len(order), 8))
    monkeypatch.undo()
    return data


def assert_same_teacher(a: DataProto, b: DataProto):
    for k in a.batch.keys():
        assert a.batch[k].dtype == b.batch[k].dtype and torch.equal(a.batch[k], b.batch[k]), k
    xs, ys = a.non_tensor_batch["teacher_multi_modal_inputs"], b.non_tensor_batch["teacher_multi_modal_inputs"]
    assert len(xs) == len(ys)
    for x, y in zip(xs, ys, strict=True):
        assert sorted(x.keys()) == sorted(y.keys())
        for k in x:
            assert x[k].dtype == y[k].dtype and x[k].shape == y[k].shape and torch.equal(x[k], y[k]), k


def n_teacher_storages(d: DataProto):
    return len({m["pixel_values"].untyped_storage().data_ptr() for m in d.non_tensor_batch["teacher_multi_modal_inputs"]})


def test_shared_teacher_pixel_values_same_batch_pickle(monkeypatch):
    order = list(np.random.default_rng(4).permutation(3 * N_RESP))  # rows mixed, as after _balance_batch
    off, on = teacher_data(False, order, monkeypatch), teacher_data(True, order, monkeypatch)
    assert_same_teacher(off, on)
    assert n_teacher_storages(off) == 3 * N_RESP
    assert n_teacher_storages(on) == 3
    assert on.non_tensor_batch["teacher_multi_modal_inputs"][0]["pixel_values"].dtype == torch.float32
    on2 = pickle.loads(pickle.dumps(on))
    assert_same_teacher(off, on2)
    assert n_teacher_storages(on2) == 3  # the shared tensor stays shared after the round trip


def test_count_pixel_values_objects(monkeypatch):
    from verl.trainer.ppo.ray_trainer import count_pixel_values_objects

    order = list(range(3 * N_RESP))
    assert count_pixel_values_objects(rollout(False, order).non_tensor_batch["multi_modal_inputs"]) == (24, 24)
    assert count_pixel_values_objects(rollout(True, order).non_tensor_batch["multi_modal_inputs"]) == (24, 3)
    on = pickle.loads(pickle.dumps(teacher_data(True, order, monkeypatch)))
    assert count_pixel_values_objects(on.non_tensor_batch["teacher_multi_modal_inputs"]) == (24, 3)
    assert count_pixel_values_objects([]) == (0, 0)


# ---------- PIXEL_VALUES_CHECK.json: digest before the share and at the forward ----------


def test_tensor_digest():
    from verl.utils.pixel_values_check import row_digests, tensor_digest

    a = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    assert tensor_digest(a) == tensor_digest(a.clone())
    b = a.clone()
    b[2, 3] = 0.5
    assert tensor_digest(a) != tensor_digest(b)
    assert tensor_digest(a) != tensor_digest(a.to(torch.float64))
    assert tensor_digest(a) != tensor_digest(a.reshape(4, 3))
    assert row_digests(torch.cat([a, b]), [3, 3]) == [tensor_digest(a), tensor_digest(b)]


def forward_check(kind, mmi_list, digests):
    """Run the forward-side check of DataParallelPPOActor on one micro-batch; return (rows equal, seconds)."""
    from verl.utils.model import extract_multi_modal_inputs
    from verl.workers.actor.dp_actor import DataParallelPPOActor

    actor = DataParallelPPOActor.__new__(DataParallelPPOActor)
    actor._pixel_values_check = {"actor": [0, 0.0], "teacher": [0, 0.0]}
    micro_batch = {"multi_modal_inputs": mmi_list, "pixel_values_digest": digests}
    if kind == "teacher":
        micro_batch["pixel_values_check_kind"] = "teacher"
    actor._check_pixel_values_at_forward(micro_batch, extract_multi_modal_inputs(micro_batch["multi_modal_inputs"]))
    return actor._pixel_values_check[kind]


def test_pixel_values_check_actor_and_teacher(monkeypatch):
    order = list(np.random.default_rng(5).permutation(3 * N_RESP))
    off = rollout(False, order)
    on = pickle.loads(pickle.dumps(rollout(True, order)))
    # digest before the share: the same in both runs, one per row
    assert list(off.non_tensor_batch["pixel_values_digest"]) == list(on.non_tensor_batch["pixel_values_digest"])
    assert len(set(on.non_tensor_batch["pixel_values_digest"])) == 3
    idx = torch.tensor(list(np.random.default_rng(6).permutation(len(on))))
    on.reorder(idx)  # as _balance_batch
    mb = on[:10]  # one micro-batch
    assert forward_check("actor", list(mb.non_tensor_batch["multi_modal_inputs"]),
                         mb.non_tensor_batch["pixel_values_digest"])[0] == 10
    rows = list(on.non_tensor_batch["multi_modal_inputs"])
    assert forward_check("actor", rows, on.non_tensor_batch["pixel_values_digest"])[0] == 24
    # a changed value of one shared tensor changes 8 rows
    rows[0]["pixel_values"][0, 0] += 1.0
    assert forward_check("actor", rows, on.non_tensor_batch["pixel_values_digest"])[0] == 16

    t_on = pickle.loads(pickle.dumps(teacher_data(True, order, monkeypatch)))
    t_off = teacher_data(False, order, monkeypatch)
    assert list(t_on.non_tensor_batch["teacher_pixel_values_digest"]) == list(
        t_off.non_tensor_batch["teacher_pixel_values_digest"]
    )
    assert forward_check("teacher", list(t_on.non_tensor_batch["teacher_multi_modal_inputs"]),
                         t_on.non_tensor_batch["teacher_pixel_values_digest"])[0] == 24


def test_write_pixel_values_check(tmp_path):
    import json

    from omegaconf import OmegaConf

    import verl.trainer.ppo.ray_trainer as rt

    t = rt.RayPPOTrainer.__new__(rt.RayPPOTrainer)
    t.config = OmegaConf.create({"trainer": {"rollout_data_dir": str(tmp_path / "rollouts")}})
    t._teacher_digest_seconds = 0.5
    batch = rollout(True, list(range(3 * N_RESP)))
    batch.non_tensor_batch["pixel_values_digest_seconds"] = np.full(24, 0.25, dtype=object)
    metrics = {"actor/pixel_values_check/actor_rows_equal": 24.0, "actor/pixel_values_check/actor_forward_seconds": 1.0,
               "actor/pixel_values_check/teacher_rows_equal": 23.0,
               "actor/pixel_values_check/teacher_forward_seconds": 2.0}
    for step in (1, 2):
        t.global_steps = step
        t._write_pixel_values_check(batch, {"actor": (24, 3), "teacher": (24, 3)}, metrics)
    records = json.loads((tmp_path / "PIXEL_VALUES_CHECK.json").read_text())
    assert len(records) == 4
    assert records[2] == {"update": 2, "kind": "actor", "rows": 24, "distinct_objects": 3,
                          "rows_equal_at_forward": 24, "check_seconds": 7.0}
    assert records[3] == {"update": 2, "kind": "teacher", "rows": 24, "distinct_objects": 3,
                          "rows_equal_at_forward": 23, "check_seconds": 2.5}

    import importlib.util
    import os

    spec = importlib.util.spec_from_file_location(
        "watch_training", os.path.join(os.path.dirname(__file__), "watch_training.py"))
    watch = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(watch)
    assert watch.pixel_values_mismatch(str(tmp_path / "PIXEL_VALUES_CHECK.json")) == (
        "PIXEL_VALUES_CHECK update 1 teacher: 23 of 24 rows equal")
    assert watch.pixel_values_mismatch(str(tmp_path / "none.json")) is None
