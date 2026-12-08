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
        mmi = w._compute_multi_modal_inputs(mm_out, ids[r])
        outs.append(
            _InternalAgentLoopOutput(
                prompt_ids=ids[r][:, :4], response_ids=ids[r][:, 4:], input_ids=ids[r],
                position_ids=torch.arange(12).unsqueeze(0), response_mask=torch.ones(1, 8, dtype=torch.long),
                attention_mask=torch.ones(1, 12, dtype=torch.long), multi_modal_inputs=mmi,
                multi_modal_data={"images": [images[p]]}, num_turns=2, metrics=AgentLoopMetrics(),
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
