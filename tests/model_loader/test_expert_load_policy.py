# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""register_expert_load_policy: each hook with a stub policy, and the stock
behavior with none registered. No TPU; the loaders are faked."""

import contextlib
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from vllm_torchtpu import model_loader_patches as mlp

_EXPERT = "model.layers.3.block_sparse_moe.experts.{}.w1.weight"


class StubPolicy:
    def __init__(self, skip=None, keep_all=False):
        self.skip, self.keep_all = skip, keep_all
        self.events: list = []

    def skip_expert_tensor(self, name, expert_id, local_expert_ids):
        self.events.append(("skip", expert_id))
        return self.skip

    def keeps_all_experts(self):
        return self.keep_all

    @contextlib.contextmanager
    def loading(self, model):
        self.events.append(("enter", model))
        try:
            yield
        finally:
            self.events.append(("exit", model))

    def widen_external_filter(self):
        self.events.append(("widen",))

    def note_write(self, layer, local_id, result, expert_id, weight_name, shard_id):
        self.events.append(("write", local_id, result, expert_id, shard_id))


@pytest.fixture
def register():
    def _register(policy):
        mlp.register_expert_load_policy(policy)
        return policy

    yield _register
    mlp.register_expert_load_policy(None)


@pytest.mark.parametrize("skip", [True, False])
def test_policy_decision_overrides_the_stock_filter(register, skip):
    policy = register(StubPolicy(skip=skip))
    # Expert 0 is local and 500 is not: the policy's answer wins for both.
    assert mlp._should_skip(_EXPERT.format(0), {0}) is skip
    assert mlp._should_skip(_EXPERT.format(500), {0}) is skip
    assert policy.events == [("skip", 0), ("skip", 500)]


def test_policy_none_falls_back_to_the_stock_filter(register):
    register(StubPolicy(skip=None))
    assert not mlp._should_skip(_EXPERT.format(0), {0})
    assert mlp._should_skip(_EXPERT.format(500), {0})


def test_unregistering_restores_the_stock_filter(register):
    policy = register(StubPolicy(skip=False))
    assert not mlp._should_skip(_EXPERT.format(500), {0})
    mlp.register_expert_load_policy(None)
    assert mlp._should_skip(_EXPERT.format(500), {0})
    assert policy.events == [("skip", 500)]


def test_keeps_all_experts_turns_the_expert_filter_off(register):
    config = SimpleNamespace(
        model_config=SimpleNamespace(is_moe=True, get_num_experts=lambda: 8),
        parallel_config=SimpleNamespace(
            enable_expert_parallel=True,
            enable_ep_weight_filter=True,
            enable_eplb=False,
        ),
    )
    register(StubPolicy(keep_all=True))
    with patch("vllm.config.get_current_vllm_config", return_value=config):
        assert mlp._compute_local_expert_ids() is None


@pytest.mark.parametrize("fail", [False, True])
def test_runai_load_weights_runs_inside_the_policy_context(register, fail):
    import torch
    from vllm.model_executor.model_loader import runai_streamer_loader as rsl

    policy = register(StubPolicy())
    model = torch.nn.Module()

    class FakeLoader:
        _get_weights_iterator = MagicMock()

        def load_weights(self, actual_model, model_config):
            policy.events.append(("load",))
            if fail:
                raise RuntimeError("load failed")

    with patch.object(rsl, "RunaiModelStreamerLoader", FakeLoader):
        mlp.patch_runai_sharded_expert_streaming()
        loader = FakeLoader()
        if fail:
            with pytest.raises(RuntimeError, match="load failed"):
                loader.load_weights(model, None)
        else:
            loader.load_weights(model, None)
    assert policy.events == [("enter", model), ("load",), ("exit", model)]
    assert loader._loading_model is None


def test_runai_iterator_widens_the_external_filter_first(register):
    from vllm.model_executor.model_loader import runai_streamer_loader as rsl

    policy = register(StubPolicy())
    original = MagicMock(name="original_get_weights_iterator")

    class FakeLoader:
        _get_weights_iterator = original
        load_weights = MagicMock()

    def local_ids(model_config):
        policy.events.append(("ids",))

    with (
        patch.object(rsl, "RunaiModelStreamerLoader", FakeLoader),
        patch.object(mlp, "_compute_local_expert_ids", side_effect=local_ids),
    ):
        mlp.patch_runai_sharded_expert_streaming()
        loader = FakeLoader()
        FakeLoader._get_weights_iterator(loader, "gs://b/m", None)
    assert policy.events == [("widen",), ("ids",)]
    original.assert_called_once_with(loader, "gs://b/m", None, None)


def test_default_loader_rejects_a_registered_policy(register, monkeypatch):
    from vllm.model_executor.model_loader import (
        default_loader,
        ep_weight_filter,
        weight_utils,
    )

    original = MagicMock(name="original_get_weights_iterator")
    for module, name in (
        (default_loader.DefaultModelLoader, "_get_weights_iterator"),
        (weight_utils, "should_skip_weight"),
        (ep_weight_filter, "should_skip_weight"),
        (weight_utils, "safetensors_weights_iterator"),
        (default_loader, "safetensors_weights_iterator"),
    ):
        monkeypatch.setattr(module, name, getattr(module, name))
    monkeypatch.setattr(
        default_loader.DefaultModelLoader, "_get_weights_iterator", original
    )
    monkeypatch.setattr(weight_utils, "_tpu_ep_filter_patch", False, raising=False)
    mlp.patch_default_loader_ep_weight_filter()
    patched = default_loader.DefaultModelLoader._get_weights_iterator
    source = SimpleNamespace(is_unused_weight=None)

    patched(None, source)
    original.assert_called_once_with(None, source)
    register(StubPolicy())
    with pytest.raises(NotImplementedError, match="runai_streamer"):
        patched(None, source)


def _patch_write_staging(monkeypatch, orig_loader, stager):
    from vllm.model_executor.layers.fused_moe import RoutedExperts
    from vllm.model_executor.model_loader import base_loader

    monkeypatch.setattr(RoutedExperts, "weight_loader", orig_loader)
    monkeypatch.setattr(
        RoutedExperts, "_tpu_expert_staging_patch", False, raising=False
    )
    monkeypatch.setattr(
        base_loader,
        "process_weights_after_loading",
        base_loader.process_weights_after_loading,
    )
    monkeypatch.setattr(mlp, "EXPERT_WRITE_HOOK", False)
    monkeypatch.setattr(mlp, "ExpertParamStager", lambda: stager)
    mlp.patch_moe_expert_write_staging()
    assert mlp.EXPERT_WRITE_HOOK is True
    return RoutedExperts.weight_loader


def _layer(local_ids):
    return SimpleNamespace(
        _map_global_expert_id_to_local_expert_id=lambda e: local_ids.get(e, -1)
    )


def test_note_write_sees_direct_path_writes(register, monkeypatch):
    """CPU parameters and experts of other ranks take the direct path."""
    import torch

    policy = register(StubPolicy())

    def orig_loader(self, param, w, name, shard, expert, return_success=False):
        return expert != 9

    stager = SimpleNamespace(staging=lambda p: True)
    loader = _patch_write_staging(monkeypatch, orig_loader, stager)
    param = torch.nn.Parameter(torch.zeros(2))
    layer = _layer({0: 0})
    loader(layer, param, None, "w1", "w1", 0, return_success=True)
    loader(layer, param, None, "w1", "w1", 9, return_success=True)
    assert policy.events == [
        ("write", 0, True, 0, "w1"),
        ("write", -1, False, 9, "w1"),
    ]


def test_note_write_sees_staged_writes(register, monkeypatch):
    """A local expert of a TPU parameter being staged is written to the host
    stand-in; the policy sees that write too."""
    policy = register(StubPolicy())
    written = []
    host = object()

    def orig_loader(self, param, w, name, shard, expert, return_success=False):
        assert param is host
        return True

    stager = SimpleNamespace(
        staging=lambda p: True,
        host_param=lambda p: host,
        written=lambda p, expert, shard: written.append((expert, shard)),
    )
    loader = _patch_write_staging(monkeypatch, orig_loader, stager)
    param = SimpleNamespace(data=SimpleNamespace(device=SimpleNamespace(type="tpu")))
    loader(_layer({4: 1}), param, None, "w2", "w2", 4, return_success=True)
    assert written == [(4, "w2")]
    assert policy.events == [("write", 1, True, 4, "w2")]


def test_no_policy_no_notifications(monkeypatch):
    import torch

    mlp.register_expert_load_policy(None)
    calls = []

    def orig_loader(self, param, w, name, shard, expert, return_success=False):
        calls.append(expert)
        return True

    loader = _patch_write_staging(
        monkeypatch, orig_loader, SimpleNamespace(staging=lambda p: True)
    )
    loader(_layer({0: 0}), torch.nn.Parameter(torch.zeros(2)), None, "w1", "w1", 0)
    assert calls == [0]
