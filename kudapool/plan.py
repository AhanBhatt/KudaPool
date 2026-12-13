"""Validate the pinned Qwen model and size a bounded resident runtime."""

import argparse
import hashlib
import json
from math import prod
import os
from pathlib import Path
import struct

from . import assets

MIB = 1 << 20
ALIGNMENT = 256
HEADROOM = 512 * MIB
CONFIG = Path(__file__).with_name("configs") / "qwen05b.json"


def align(size):
    return (size + ALIGNMENT - 1) & -ALIGNMENT


def packed_layout(parts):
    regions = {}
    end = 0
    for name, shape in parts.items():
        size = prod(shape) * 4
        regions[name] = {"shape": list(shape), "offset_bytes": end, "payload_bytes": size}
        end += align(size)
    return end, regions


def expected_shapes(model):
    e = model["hidden_size"]
    q = e
    kv = model["num_key_value_heads"] * e // model["num_attention_heads"]
    ff = model["intermediate_size"]
    shapes = {"embed_tokens.weight": (model["vocab_size"], e), "norm.weight": (e,)}
    for layer in range(model["num_hidden_layers"]):
        prefix = f"layers.{layer}."
        shapes.update({
            prefix + "input_layernorm.weight": (e,),
            prefix + "post_attention_layernorm.weight": (e,),
            prefix + "self_attn.o_proj.weight": (e, q),
            prefix + "mlp.gate_proj.weight": (ff, e),
            prefix + "mlp.up_proj.weight": (ff, e),
            prefix + "mlp.down_proj.weight": (e, ff),
        })
        for name, width in (("q_proj", q), ("k_proj", kv), ("v_proj", kv)):
            shapes[prefix + f"self_attn.{name}.weight"] = (width, e)
            shapes[prefix + f"self_attn.{name}.bias"] = (width,)
    return shapes


def checkpoint_census(model_directory, model):
    """Count unique BF16 payloads, validating spans without reading tensor values."""
    path = model_directory / "model.safetensors"
    with path.open("rb") as stream:
        (header_bytes,) = struct.unpack("<Q", stream.read(8))
        if not 0 < header_bytes <= 100_000_000:
            raise ValueError("Invalid safetensors header length")
        header = json.loads(stream.read(header_bytes))
    shapes = expected_shapes(model)
    weights = {}
    spans = []
    for name, entry in header.items():
        if name == "__metadata__":
            continue
        if not name.startswith("model."):
            raise ValueError(f"Unexpected checkpoint tensor {name}")
        canonical = name.removeprefix("model.")
        shape = tuple(entry["shape"])
        if entry["dtype"] != "BF16" or shapes.get(canonical) != shape:
            raise ValueError(f"Unexpected checkpoint dtype or shape for {name}")
        count = prod(shape)
        start, end = entry["data_offsets"]
        if end - start != count * 2:
            raise ValueError(f"Invalid BF16 byte span for {name}")
        weights[canonical] = count * 4
        spans.append((start, end))
    if set(weights) != set(shapes):
        raise ValueError(f"Checkpoint is missing tensors: {sorted(set(shapes) - set(weights))}")
    cursor = 0
    for start, end in sorted(spans):
        if start != cursor:
            raise ValueError("Safetensors payloads overlap or leave gaps")
        cursor = end
    if cursor != path.stat().st_size - 8 - header_bytes:
        raise ValueError("Checkpoint payload length does not match its header")
    return weights


def make_plan(cfg, model_directory):
    pins = assets.SOURCES["model"]
    if (cfg["model_id"], cfg["model_revision"], cfg["dtype"]) != (pins["repo_id"], pins["revision"], "float32"):
        raise ValueError("v1 requires the pinned Qwen2.5-0.5B-Instruct model and FP32")
    limits = {
        "context_tokens": (1, 2048), "page_tokens": (16, 16),
        "max_active_requests": (1, 4), "max_queued_requests": (0, 64),
        "prefill_tokens_per_step": (1, 128), "max_token_rows_per_step": (1, 132),
        "arena_mib": (1, ((1 << 63) - 1) // MIB), "kv_mib": (1, ((1 << 63) - 1) // MIB),
        "workspace_mib": (1, 512), "metadata_mib": (1, 16),
    }
    for name, (minimum, maximum) in limits.items():
        if type(cfg[name]) is not int or not minimum <= cfg[name] <= maximum:
            raise ValueError(f"{name} must be between {minimum} and {maximum}")
    rows, batch = cfg["max_token_rows_per_step"], cfg["max_active_requests"]
    if rows < cfg["prefill_tokens_per_step"] + batch:
        raise ValueError("Workspace rows must cover prefill plus one decode row per active request")
    model = json.loads((model_directory / "config.json").read_text(encoding="utf-8"))
    if (model["model_type"] != "qwen2" or not model["tie_word_embeddings"] or
        model["use_sliding_window"] or model["hidden_act"] != "silu"):
        raise ValueError("Unsupported Qwen model configuration")
    return layout_plan(cfg, model, checkpoint_census(model_directory, model))


def layout_plan(cfg, model, weight_sizes):
    """Size the same workspace and page layout for the real and tiny models."""
    rows, batch = cfg["max_token_rows_per_step"], cfg["max_active_requests"]
    ctx, page = cfg["context_tokens"], cfg["page_tokens"]
    e, v, ff = (model[name] for name in ("hidden_size", "vocab_size", "intermediate_size"))
    h, hk = model["num_attention_heads"], model["num_key_value_heads"]
    if e % h or h % hk or e // h % 2:
        raise ValueError("Invalid query, KV head or rotation dimensions")
    hd = e // h
    kv_token_bytes = 2 * model["num_hidden_layers"] * hk * hd * 4
    kv_page_bytes = kv_token_bytes * page
    weights_payload = sum(weight_sizes.values())
    weights_aligned = sum(align(size) for size in weight_sizes.values())
    workspace_required, workspace_regions = packed_layout({
        "hidden": (rows, e), "residual": (rows, e), "normalized": (rows, e),
        "query": (rows, h, hd), "attention": (rows, e),
        "key": (rows, hk, hd), "value": (rows, hk, hd),
        "gate": (rows, ff), "up": (rows, ff),
        "last_hidden": (batch, e), "logits": (batch, v),
    })
    metadata_required, metadata_regions = packed_layout({
        "cos": (ctx, hd // 2), "sin": (ctx, hd // 2),
        "tokens": (rows,), "positions": (rows,), "slots": (rows,),
        "row_requests": (rows,), "pages": (batch, (ctx + page - 1) // page),
        "last_rows": (batch,), "greedy_ids": (batch,),
    })
    caps = {name: cfg[f"{name}_mib"] * MIB for name in ("arena", "kv", "workspace", "metadata")}
    required = weights_aligned + caps["kv"] + caps["workspace"] + caps["metadata"]
    reasons = []
    if required > caps["arena"]:
        reasons.append(f"model reservation needs {required} bytes, arena has {caps['arena']}")
    if workspace_required > caps["workspace"]:
        reasons.append(f"workspace needs {workspace_required} bytes, capacity is {caps['workspace']}")
    if metadata_required > caps["metadata"]:
        reasons.append(f"metadata needs {metadata_required} bytes, capacity is {caps['metadata']}")
    pages = caps["kv"] // kv_page_bytes
    if pages < 1:
        reasons.append("KV capacity cannot hold one full page")
    return {
        "accepted": not reasons, "rejection_reasons": reasons,
        "validation": "static_model_layout",
        "arena_reserved_bytes": caps["arena"], "required_headroom_bytes": HEADROOM,
        "required_reserved_payload_and_alignment_bytes": required,
        "initially_unassigned_bytes": max(0, caps["arena"] - required),
        "weights": {
            "unique_storages": len(weight_sizes), "unique_fp32_bytes": weights_payload,
            "aligned_bytes": weights_aligned, "alignment_bytes": weights_aligned - weights_payload,
            "embedding_bytes": weight_sizes["embed_tokens.weight"],
            "tied": {} if "lm_head.weight" in weight_sizes else {"lm_head.weight": "embed_tokens.weight"},
        },
        "kv": {"reserved_bytes": caps["kv"], "bytes_per_token": kv_token_bytes,
               "bytes_per_page": kv_page_bytes, "pages": pages, "token_slots": pages * page,
               "unused_tail_bytes": caps["kv"] - pages * kv_page_bytes},
        "workspace": {"reserved_bytes": caps["workspace"], "required_bytes": workspace_required,
                      "regions": workspace_regions},
        "metadata": {"reserved_bytes": caps["metadata"], "required_bytes": metadata_required,
                     "regions": metadata_regions},
    }


def main(argv):
    root = Path(os.environ.get("KUDAPOOL_DATA", Path.home() / "kudapool-data"))
    parser = argparse.ArgumentParser(prog="python -m kudapool plan", description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--model", type=Path, default=root / assets.SOURCES["model"]["path"])
    parser.add_argument("--arena-mib", type=int)
    parser.add_argument("--kv-mib", type=int)
    args = parser.parse_args(argv)
    try:
        cfg = json.loads(args.config.read_text(encoding="utf-8"))
        model_lock = json.loads(assets.LOCK.read_text(encoding="utf-8"))["model"]["files"]
        for name in ("config.json", "model.safetensors"):
            with (args.model / name).open("rb") as stream:
                observed = hashlib.file_digest(stream, "sha256").hexdigest()
            if observed != model_lock[name]["sha256"]:
                raise ValueError(f"{name} does not match the pinned asset")
        for field in ("arena_mib", "kv_mib"):
            value = getattr(args, field)
            if value is not None:
                cfg[field] = value
        evidence = make_plan(cfg, args.model)
    except (KeyError, OSError, ValueError, struct.error) as error:
        parser.error(str(error))
    print(json.dumps(evidence, indent=2))
    return 0 if evidence["accepted"] else 1
