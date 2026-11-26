# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""EXL3 and EXLR8 expert quantization selection and multi-manifest container verification."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ignition.declaration import Checkpoint, RankCosts, Recipe, SamplingDefaults
from ignition.errors import UsageError
from ignition.preparation.quantization import expert_format, quantized_layers
from ignition.registry import ResolvedModel, _exlr8_container, _snapshot_cached, resolve


@pytest.mark.parametrize(
    ("entry", "expected"),
    [
        (
            {
                "quant_algo": "EXL3",
                "codebook": "lut_e4m3",
                "bits": 3,
                "rate_structure": "uniform",
                "manifest": "exl3-k3/exl3-manifest.json",
            },
            ("exl3", "a8"),
        ),
        (
            {
                "quant_algo": "EXL3",
                "codebook": "lut_e4m3",
                "bits": 3,
                "rate_structure": "uniform",
                "intermediate_hadamard": True,
                "manifest": "exl3-k3/exl3-manifest.json",
            },
            ("exl3", "a16"),
        ),
        (
            {
                "quant_algo": "EXL3",
                "codebook": "mul1_e4m3",
                "bits": 2,
                "fc2_bits": 4,
                "rate_structure": "per_expert_projection",
                "manifest": "exl3/exl3-manifest.json",
            },
            ("exl3", "a8"),
        ),
        (
            {
                "quant_algo": "EXL3",
                "codebook": "mcg",
                "bits": 4,
                "rate_structure": "uniform",
                "manifest": "exl3/exl3-manifest.json",
            },
            ("exl3", "a16"),
        ),
        (
            {
                "quant_algo": "EXLR8",
                "codebook": "mul1_e4m3",
                "profile": "bit322",
            },
            ("exlr8", "a8"),
        ),
        (
            {
                "quant_algo": "EXLR8",
                "codebook": "mcg",
            },
            ("exlr8", "a16"),
        ),
    ],
)
def test_expert_format_selects_a8_vs_a16_for_exl3_and_exlr8(entry, expected):
    table = {"model.layers.6.mlp.experts": entry}
    assert expert_format(table, "model.layers.6.mlp.experts") == expected


@pytest.mark.parametrize(
    "bad_entry",
    [
        {
            "quant_algo": "EXL3",
            "codebook": "mul1_e4m3",
            "bits": 5,
            "rate_structure": "uniform",
            "manifest": "exl3/exl3-manifest.json",
        },
        {
            "quant_algo": "EXL3",
            "codebook": "mul1_e4m3",
            "bits": 3,
            "rate_structure": "per_expert_projection",
            "manifest": "exl3/exl3-manifest.json",
        },
        {
            "quant_algo": "EXL3",
            "codebook": "lut_e4m3",
            "bits": 3,
            "rate_structure": "uniform",
            "intermediate_hadamard": "yes",
            "manifest": "exl3/exl3-manifest.json",
        },
        {
            "quant_algo": "EXLR8",
            "codebook": "unknown_cb",
        },
    ],
)
def test_expert_format_fails_closed_on_invalid_trellis_contracts(bad_entry):
    with pytest.raises(ValueError):
        expert_format({"model.layers.6.mlp.experts": bad_entry}, "model.layers.6.mlp.experts")


def _write_dummy_exlr8_dir(
    root: Path,
    *,
    missing_k4: bool = False,
    manifest_format: str = "exlr8-v2-manifest",
) -> int:
    (root / "manifests").mkdir(parents=True)
    (root / "dense").mkdir(parents=True)
    (root / "experts").mkdir(parents=True)
    (root / "config.json").write_text(json.dumps({"architectures": ["GlmMoeDsaForCausalLM"]}))
    low_rate_manifest = {
        "format": manifest_format,
        "name": "bit200",
        "layers": {
            "3": {
                "gate": [2, 2],
                "up": [2, 2],
                "down": [2, 2],
                "shared": {"gate": 3, "up": 3, "down": 3},
            }
        },
    }
    mixed_rate_manifest = {
        "format": manifest_format,
        "name": "bit322",
        "layers": {
            "3": {
                "gate": [2, 2],
                "up": [2, 2],
                "down": [4, 4],
                "shared": {"gate": 3, "up": 3, "down": 3},
            }
        },
    }
    (root / "manifests" / "exlr8-manifest-bit200.json").write_text(json.dumps(low_rate_manifest))
    (root / "manifests" / "exlr8-manifest-bit322.json").write_text(json.dumps(mixed_rate_manifest))
    files = [
        root / "dense" / "exlr8-vocab.safetensors",
        root / "dense" / "exlr8-dense-000.safetensors",
        root / "experts" / "exlr8-layer-003.index.safetensors",
        root / "experts" / "exlr8-layer-003.k2.safetensors",
        root / "experts" / "exlr8-layer-003.k3.safetensors",
    ]
    if not missing_k4:
        files.append(root / "experts" / "exlr8-layer-003.k4.safetensors")
    total = 0
    for idx, path in enumerate(files, start=1):
        payload = b"x" * (64 * idx)
        path.write_bytes(payload)
        total += len(payload)
    return total


def _dummy_recipe() -> Recipe:
    return Recipe(
        name="glm_moe_dsa",
        served_model_name="GLM-5.3",
        prepare=lambda *args, **kwargs: None,
        usage=lambda *args, **kwargs: (),
        sampling_defaults=SamplingDefaults(temperature=1.0, top_p=1.0, top_k=-1),
        checkpoints=(
            Checkpoint(
                alias="glm-5.3-exlr8",
                repository="kindlingai/glm-5.3-exlr8-k2-k3-k4",
                revision="c61022955565d143035dd4b0994fb6654c9c4899",
                architecture="GlmMoeDsaForCausalLM",
                stored_bytes=1000,
                device_bytes=500,
            ),
        ),
        context=65536,
        page_tokens=64,
        concurrency=4,
        max_concurrency=8,
        prefill_chunk=1024,
        max_draft_tokens=0,
        ranks={4: RankCosts(4096, 4096, 1 << 20)},
        plain_ranks={4: RankCosts(4096, 4096, 1 << 20)},
    )


def test_registry_resolves_and_verifies_exlr8_directory(tmp_path: Path):
    snap = tmp_path / "glm53_exlr8"
    expected_bytes = _write_dummy_exlr8_dir(snap)
    manifests = _exlr8_container(snap)
    assert manifests is not None and len(manifests) == 2
    assert _snapshot_cached(snap) is True

    resolved = resolve(str(snap), tmp_path, recipes=(_dummy_recipe(),))
    assert isinstance(resolved, ResolvedModel)
    assert resolved.checkpoint.stored_bytes == expected_bytes
    assert resolved.checkpoint.device_bytes == round(500 * (expected_bytes / 1000))
    resolved.verify(tmp_path)


def test_registry_detects_incomplete_or_unsupported_exlr8_containers(tmp_path: Path):
    incomplete = tmp_path / "glm53_exlr8_incomplete"
    _write_dummy_exlr8_dir(incomplete, missing_k4=True)
    assert _snapshot_cached(incomplete) is False
    with pytest.raises(UsageError, match="missing required exlr8 layer shards"):
        resolve(str(incomplete), tmp_path, recipes=(_dummy_recipe(),))

    bad_format = tmp_path / "glm53_exlr8_bad_format"
    _write_dummy_exlr8_dir(bad_format, manifest_format="exlr8-v99-manifest")
    assert _snapshot_cached(bad_format) is False
    with pytest.raises(UsageError, match="unreadable checkpoint manifest"):
        resolve(str(bad_format), tmp_path, recipes=(_dummy_recipe(),))


def test_quantized_layers_preserves_mixed_exl3_nvfp4_entries():
    config = {
        "quantization_config": {
            "quant_method": "modelopt_mixed",
            "quant_algo": "MIXED_PRECISION",
            "kv_cache_quant_algo": None,
            "ignore": ["lm_head", "model.layers.78*"],
            "quantized_layers": {
                "model.layers.3.mlp.experts": {
                    "quant_algo": "NVFP4",
                    "group_size": 16,
                },
                "model.layers.6.mlp.experts": {
                    "quant_algo": "EXL3",
                    "codebook": "lut_e4m3",
                    "bits": 3,
                    "rate_structure": "uniform",
                    "manifest": "exl3-k3/exl3-manifest.json",
                },
                "model.layers.69.mlp.experts": {
                    "quant_algo": "EXL3",
                    "codebook": "mul1_e4m3",
                    "bits": 3,
                    "fc2_bits": 4,
                    "rate_structure": "per_expert_projection",
                    "manifest": "exl3-k3-k4/exl3-manifest.json",
                },
                "model.layers.77.mlp.experts": {
                    "quant_algo": "NVFP4",
                    "group_size": 16,
                },
            },
        }
    }
    table = quantized_layers(config)
    assert expert_format(table, "model.layers.3.mlp.experts") == ("nvfp4", "a4")
    assert expert_format(table, "model.layers.6.mlp.experts") == ("exl3", "a8")
    assert expert_format(table, "model.layers.69.mlp.experts") == ("exl3", "a8")
    assert expert_format(table, "model.layers.77.mlp.experts") == ("nvfp4", "a4")
    assert "model.layers.78.mlp.experts" not in table
