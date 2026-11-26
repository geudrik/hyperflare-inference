# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Indexed checkpoint total_size bounds and ModelOpt quantization declarations."""

import json
import struct

import pytest

from ignition.preparation.checkpoint import CheckpointError, inspect_indexed_checkpoint
from ignition.preparation.quantization import linear_format, projection_group_format, quantized_layers


def _write_indexed(directory, total_size):
    payload = bytes(range(16))
    header = json.dumps({
        "weight": {"dtype": "U8", "shape": [4, 4], "data_offsets": [0, len(payload)]},
    }).encode()
    (directory / "weights.safetensors").write_bytes(
        struct.pack("<Q", len(header)) + header + payload
    )
    index = {"weight_map": {"weight": "weights.safetensors"}}
    if total_size is not ...:
        index["metadata"] = {"total_size": total_size}
    (directory / "model.safetensors.index.json").write_text(json.dumps(index))
    return len(payload)


@pytest.mark.parametrize("delta", [0, 23_372_872])
def test_indexed_checkpoint_accepts_total_size_at_or_above_payload_bytes(tmp_path, delta):
    payload_bytes = _write_indexed(tmp_path, 16 + delta)
    manifest = inspect_indexed_checkpoint(tmp_path)
    assert manifest.tensors["weight"].nbytes == payload_bytes


@pytest.mark.parametrize("declared", [..., None, True, False, "16", 16.0, 15, 0, -1])
def test_indexed_checkpoint_rejects_invalid_or_undersized_total_size(tmp_path, declared):
    _write_indexed(tmp_path, declared)
    with pytest.raises(CheckpointError, match="index total_size is invalid"):
        inspect_indexed_checkpoint(tmp_path)


@pytest.mark.parametrize("method", ["modelopt", "modelopt_mixed"])
def test_quantized_layers_accepts_modelopt_and_modelopt_mixed(method):
    layers = {"proj": {"quant_algo": "FP8"}}
    config = {"quantization_config": {
        "quant_method": method,
        "quant_algo": "MIXED_PRECISION",
        "quantized_layers": layers,
    }}
    assert quantized_layers(config) is layers


@pytest.mark.parametrize("override", [
    {"quant_method": "fp8"},
    {"quant_algo": "FP8"},
    {"kv_cache_quant_algo": "FP8"},
])
def test_quantized_layers_rejects_unsupported_config(override):
    quant = {
        "quant_method": "modelopt_mixed",
        "quant_algo": "MIXED_PRECISION",
        "quantized_layers": {},
    } | override
    with pytest.raises(ValueError, match="expected modelopt MIXED_PRECISION"):
        quantized_layers({"quantization_config": quant})


def test_projection_group_format_allows_uniform_tensor_fp8_and_rejects_mixed():
    layers = {
        "q": {"quant_algo": "FP8"},
        "k": {"quant_algo": "FP8"},
        "v": {"quant_algo": "FP8"},
        "nv": {"quant_algo": "NVFP4", "group_size": 16},
    }
    assert projection_group_format(layers, ("q", "k", "v")) == "tensor_fp8"
    with pytest.raises(ValueError, match="same quantization format"):
        projection_group_format(layers, ("q", "nv"))
    with pytest.raises(ValueError, match="nonempty"):
        projection_group_format(layers, ())


def test_indexed_checkpoint_accepts_exl3_i16_and_f16_tensors(tmp_path):
    trellis_bytes = bytes(2 * 8 * 8 * 48)
    suh_bytes = bytes(2 * 128)
    payload = trellis_bytes + suh_bytes
    header = json.dumps({
        "proj.trellis": {"dtype": "I16", "shape": [8, 8, 48], "data_offsets": [0, len(trellis_bytes)]},
        "proj.suh": {"dtype": "F16", "shape": [128], "data_offsets": [len(trellis_bytes), len(payload)]},
    }).encode()
    (tmp_path / "weights.safetensors").write_bytes(
        struct.pack("<Q", len(header)) + header + payload
    )
    index = {
        "weight_map": {
            "proj.trellis": "weights.safetensors",
            "proj.suh": "weights.safetensors",
        },
        "metadata": {"total_size": len(payload)},
    }
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps(index))
    manifest = inspect_indexed_checkpoint(tmp_path)
    assert manifest.tensors["proj.trellis"].dtype == "I16"
    assert manifest.tensors["proj.suh"].dtype == "F16"


def test_exl3_linear_format_and_projection_group_validation():
    layers = {
        "gate": {"quant_algo": "EXL3", "codebook": "lut_e4m3", "bits": 3, "group_size": 128},
        "up": {"quant_algo": "EXL3", "codebook": "lut_e4m3", "bits": 3, "group_size": 128},
        "k4": {"quant_algo": "EXL3", "codebook": "lut_e4m3", "bits": 4, "group_size": 128},
        "bad": {"quant_algo": "EXL3", "codebook": "lut_e4m3", "bits": 5},
    }
    assert linear_format(layers, "gate") == "exl3"
    assert projection_group_format(layers, ("gate", "up")) == "exl3"
    with pytest.raises(ValueError, match="share codebook and bit width"):
        projection_group_format(layers, ("gate", "k4"))
    with pytest.raises(ValueError, match="invalid EXL3 linear declaration"):
        linear_format(layers, "bad")
