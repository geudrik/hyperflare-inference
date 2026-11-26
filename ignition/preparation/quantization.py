# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Supported ModelOpt projection storage declarations."""

from collections.abc import Mapping


def quantized_layers(config):
    quant = config.get("quantization_config")
    if (not isinstance(quant, Mapping) or quant.get("quant_method") not in ("modelopt", "modelopt_mixed")
            or quant.get("quant_algo") != "MIXED_PRECISION"
            or quant.get("kv_cache_quant_algo") is not None):
        raise ValueError("expected modelopt MIXED_PRECISION with unquantized KV")
    layers = quant.get("quantized_layers")
    if not isinstance(layers, Mapping):
        raise ValueError("missing quantized_layers mapping")
    return layers


def linear_format(layers, prefix):
    entry = layers.get(prefix)
    if not isinstance(entry, Mapping):
        raise ValueError(f"{prefix}: missing quantized_layers declaration")
    algo = entry.get("quant_algo")
    if algo == "FP8_PB_WO":
        if (entry.get("weight_block_size") != [128, 128] or entry.get("group_size") is not None
                or entry.get("weight_scale_encoding") is not None):
            raise ValueError(f"{prefix}: unsupported block-FP8 quantization {entry!r}")
        return "block_fp8"
    if algo in ("IQ2_XXS", "Q8_0"):
        group, payload = (256, 66) if algo == "IQ2_XXS" else (32, 34)
        if (entry.get("group_size") != group or entry.get("block_payload_bytes") != payload
                or entry.get("packing") != "ggml" or entry.get("weight_scale_encoding") is not None):
            raise ValueError(f"{prefix}: invalid {algo} block encoding {entry!r}")
        return algo.lower()
    if algo == "EXL3":
        codebook = entry.get("codebook")
        bits = entry.get("bits")
        allowed_bits = _EXL3_CODEBOOK_BITS.get(codebook, frozenset())
        if (codebook not in _EXL3_CODEBOOK_BITS
                or type(bits) is not int or bits not in allowed_bits
                or entry.get("group_size") not in (None, 128)
                or entry.get("weight_scale_encoding") is not None):
            raise ValueError(f"{prefix}: invalid EXL3 linear declaration {entry!r}")
        return "exl3"
    if algo == "FP8" and entry.get("group_size") is None and entry.get("weight_scale_encoding") is None:
        return "tensor_fp8"
    group = {"MXFP8": 32, "MXFP4": 32, "NVFP4": 16, "W4A16_NVFP4": 16}.get(algo)
    declared_group = entry.get("group_size")
    block = entry.get("weight_block_size")
    if algo == "MXFP8" and block == [1, 32] and declared_group is None:
        declared_group = 32
    if (group is None or declared_group != group
            or (block is not None and block != [1, group])):
        raise ValueError(f"{prefix}: unsupported linear quantization {entry!r}")
    if entry.get("weight_scale_encoding") is not None:
        raise ValueError(f"{prefix}: dense projections require ordinary block scales")
    return algo.lower() if algo in ("MXFP8", "MXFP4") else "nvfp4"


def projection_group_format(layers, prefixes):
    if not prefixes:
        raise ValueError("projection group must be nonempty")
    formats = [linear_format(layers, prefix) for prefix in prefixes]
    if len(set(formats)) != 1:
        raise ValueError("fused projections must use the same quantization format")
    if formats[0] == "exl3":
        specs = {(layers[prefix]["codebook"], layers[prefix]["bits"]) for prefix in prefixes}
        if len(specs) != 1:
            raise ValueError("fused EXL3 projections must share codebook and bit width")
    return formats[0]


_EXL3_CODEBOOK_BITS = {
    "lut_e4m3": frozenset((2, 3, 4)),
    "mul1_e4m3": frozenset((2, 3, 4)),
    "mcg": frozenset((3, 4, 5)),
    "lut_fp16": frozenset((5, 6)),
}


def expert_format(layers, prefix):
    entry = layers.get(prefix)
    if not isinstance(entry, Mapping):
        raise ValueError(f"{prefix}: missing expert quantization declaration")
    if entry.get("quant_algo") == "EXL3":
        codebook = entry.get("codebook")
        rate_structure = entry.get("rate_structure", "uniform")
        bits = entry.get("bits")
        fc2_bits = entry.get("fc2_bits")
        intermediate_hadamard = entry.get("intermediate_hadamard", False)
        manifest = entry.get("manifest")
        allowed_bits = _EXL3_CODEBOOK_BITS.get(codebook, frozenset())
        valid_fc2 = (
            fc2_bits is None
            if rate_structure == "uniform"
            else type(fc2_bits) is int and fc2_bits in allowed_bits
        )
        if (codebook not in _EXL3_CODEBOOK_BITS
                or rate_structure not in ("uniform", "per_expert_projection")
                or type(bits) is not int or bits not in allowed_bits
                or not valid_fc2
                or type(intermediate_hadamard) is not bool
                or not isinstance(manifest, str) or not manifest
                or entry.get("weight_scale_encoding") is not None):
            raise ValueError(f"{prefix}: invalid EXL3 expert declaration {entry!r}")
        mode = "a8" if codebook in ("lut_e4m3", "mul1_e4m3") and not intermediate_hadamard else "a16"
        return "exl3", mode
    if entry.get("quant_algo") == "EXLR8":
        codebook = entry.get("codebook", "mul1_e4m3")
        profile = entry.get("profile")
        if (codebook not in ("mul1_e4m3", "mcg")
                or (profile is not None and (not isinstance(profile, str) or not profile))
                or entry.get("weight_scale_encoding") is not None):
            raise ValueError(f"{prefix}: invalid EXLR8 expert declaration {entry!r}")
        return "exlr8", ("a8" if codebook == "mul1_e4m3" else "a16")
    if entry.get("weight_scale_encoding") in ("csf", "csf_32x2_v1"):
        if entry.get("quant_algo") == "NVFP4" and entry.get("group_size") == 16:
            return "nvfp4_csf", "a4"
        raise ValueError(f"{prefix}: unsupported compressed expert scales")
    fmt = linear_format(layers, prefix)
    if fmt in ("iq2_xxs", "q8_0"):
        return fmt, "a16"
    if fmt == "mxfp8":
        return fmt, "a8"
    if fmt not in ("nvfp4", "mxfp4"):
        raise ValueError(f"{prefix}: expected FP4, EXL3, EXLR8, or GGML block-quantized experts")
    mode = "a16" if entry["quant_algo"] == "W4A16_NVFP4" else "a8" if fmt == "mxfp4" else "a4"
    return fmt, mode
