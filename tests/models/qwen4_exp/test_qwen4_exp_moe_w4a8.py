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
"""Unit tests for Qwen4Exp W4A8 routing_moe weight-dtype and plan wiring."""

from __future__ import annotations

import dataclasses
from unittest.mock import patch

import jax.numpy as jnp
import pytest

from vllm_torchtpu.layers.adapter.quantization.compressed_tensors.compressed_tensors_moe.compressed_tensors_moe_w4a16 import (  # noqa: E501
    VllmCompressedTensorsW4A16MoEMethod,
)
from vllm_torchtpu.models.qwen4_exp.adapter import moe as moe_adapter
from vllm_torchtpu.models.qwen4_exp.layers.moe import (
    _resolve_scale_ndim,
    _RoutingMoEQuantMethod,
)


@dataclasses.dataclass(frozen=True)
class _FakeGmmPlan:
    acc_dtype: jnp.dtype | None = None


@dataclasses.dataclass(frozen=True)
class _FakeMoEPlan:
    gmm_plan: _FakeGmmPlan | None = None


def _modern_routing_moe(*, plan=None, w_dtype=None):
    del plan, w_dtype


def _legacy_routing_moe(*, moe_plan=None):
    del moe_plan


class _FakeW4A8QuantMethod:
    def __init__(self) -> None:
        self.carrier_enabled = False

    def enable_routing_moe_weight_carrier(self) -> None:
        self.carrier_enabled = True

    @property
    def routing_moe_weight_dtype(self) -> str | None:
        return "int4" if self.carrier_enabled else None

    @property
    def routing_moe_acc_dtype(self) -> str | None:
        return "float32"


def test_quant_method_protocol_and_scale_ndim() -> None:
    """W4A8 quant methods satisfy _RoutingMoEQuantMethod and resolve 4D scales."""
    fake = _FakeW4A8QuantMethod()
    assert isinstance(fake, _RoutingMoEQuantMethod)
    assert _resolve_scale_ndim(fake) == 4
    assert fake.routing_moe_weight_dtype is None
    fake.enable_routing_moe_weight_carrier()
    assert fake.routing_moe_weight_dtype == "int4"
    assert fake.routing_moe_acc_dtype == "float32"

    # Ensure VllmCompressedTensorsW4A16MoEMethod implements the protocol methods.
    for attr in (
        "enable_routing_moe_weight_carrier",
        "routing_moe_weight_dtype",
        "routing_moe_acc_dtype",
    ):
        assert hasattr(VllmCompressedTensorsW4A16MoEMethod, attr)


def test_resolve_routing_moe_kwargs_passes_w_dtype_when_supported() -> None:
    """Forwards static w_dtype directly to modular.routing_moe with no HBM bitcast."""
    with (
        patch.object(moe_adapter.modular, "routing_moe", _modern_routing_moe),
        patch.object(moe_adapter.gmm_plan_lib, "RoutingGmmPlan", _FakeGmmPlan),
        patch.object(moe_adapter.plan, "RoutingMoEPlan", _FakeMoEPlan),
    ):
        call_kwargs, fallback = moe_adapter._resolve_routing_moe_kwargs(
            moe_plan=None,
            w_dtype=jnp.dtype(jnp.int4),
            acc_dtype=jnp.dtype(jnp.float32),
            storage_w_dtype=jnp.dtype(jnp.float4_e2m1fn),
        )
    assert fallback is None
    assert call_kwargs == {
        "plan": _FakeMoEPlan(gmm_plan=_FakeGmmPlan(acc_dtype=jnp.dtype(jnp.float32))),
        "w_dtype": jnp.dtype(jnp.int4),
    }


def test_resolve_routing_moe_kwargs_supports_generic_same_bitwidth_carrier() -> None:
    """Supports any same-bitwidth carrier (not hardcoded to 4-bit INT4)."""
    with (
        patch.object(moe_adapter.modular, "routing_moe", _modern_routing_moe),
        patch.object(moe_adapter.gmm_plan_lib, "RoutingGmmPlan", _FakeGmmPlan),
        patch.object(moe_adapter.plan, "RoutingMoEPlan", _FakeMoEPlan),
    ):
        call_kwargs, fallback = moe_adapter._resolve_routing_moe_kwargs(
            moe_plan=None,
            w_dtype=jnp.dtype(jnp.float8_e4m3fn),
            acc_dtype=None,
            storage_w_dtype=jnp.dtype(jnp.int8),
        )
    assert fallback is None
    assert call_kwargs == {
        "plan": None,
        "w_dtype": jnp.dtype(jnp.float8_e4m3fn),
    }


def test_resolve_routing_moe_kwargs_falls_back_when_tokamax_lacks_w_dtype() -> None:
    """Falls back to XLA bitcast and legacy moe_plan on older Tokamax builds."""
    with (
        patch.object(moe_adapter.modular, "routing_moe", _legacy_routing_moe),
        patch.object(moe_adapter.gmm_plan_lib, "RoutingGmmPlan", _FakeGmmPlan),
        patch.object(moe_adapter.plan, "RoutingMoEPlan", _FakeMoEPlan),
    ):
        call_kwargs, fallback = moe_adapter._resolve_routing_moe_kwargs(
            moe_plan=None,
            w_dtype=jnp.dtype(jnp.int4),
            acc_dtype=None,
            storage_w_dtype=jnp.dtype(jnp.float4_e2m1fn),
        )
    assert fallback == jnp.dtype(jnp.int4)
    assert call_kwargs == {
        "moe_plan": _FakeMoEPlan(
            gmm_plan=_FakeGmmPlan(acc_dtype=jnp.dtype(jnp.float32))
        ),
    }


def test_resolve_routing_moe_kwargs_fp8_leaves_defaults_unchanged() -> None:
    """FP8 path with no overrides keeps plan unset and Tokamax defaults intact."""
    with patch.object(moe_adapter.modular, "routing_moe", _modern_routing_moe):
        call_kwargs, fallback = moe_adapter._resolve_routing_moe_kwargs(
            moe_plan=None,
            w_dtype=None,
            acc_dtype=None,
            storage_w_dtype=jnp.dtype(jnp.float8_e4m3fn),
        )
    assert call_kwargs == {"plan": None}
    assert fallback is None


def test_resolve_routing_moe_kwargs_rejects_mismatched_bitwidth() -> None:
    """Rejects w_dtype whose bitwidth does not match the storage weight dtype."""
    with pytest.raises(ValueError, match="same bitwidth"):
        moe_adapter._resolve_routing_moe_kwargs(
            moe_plan=None,
            w_dtype=jnp.dtype(jnp.int4),
            acc_dtype=None,
            storage_w_dtype=jnp.dtype(jnp.float8_e4m3fn),
        )


def test_parse_dtypes_generic_and_rejects_invalid() -> None:
    """Resolves valid JAX dtypes generically and rejects invalid strings."""
    assert moe_adapter._parse_jax_dtype("int4", arg_name="w_dtype") == jnp.dtype(
        jnp.int4
    )
    assert moe_adapter._parse_jax_dtype("uint4", arg_name="w_dtype") == jnp.dtype(
        jnp.uint4
    )
    assert moe_adapter._parse_jax_dtype(
        "float8_e4m3fn", arg_name="w_dtype"
    ) == jnp.dtype(jnp.float8_e4m3fn)
    assert moe_adapter._parse_acc_dtype("float32") == jnp.dtype(jnp.float32)
    assert moe_adapter._parse_acc_dtype("bfloat16") == jnp.dtype(jnp.bfloat16)

    with pytest.raises(ValueError, match="w_dtype"):
        moe_adapter._parse_jax_dtype("fp8", arg_name="w_dtype")
    with pytest.raises(ValueError, match="acc_dtype"):
        moe_adapter._parse_acc_dtype("int32")
