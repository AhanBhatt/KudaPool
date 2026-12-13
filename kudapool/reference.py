"""Generate the CPU FP32 oracle for the locked Qwen prompt split."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from . import assets

PROMPTS = slice(64, 96)
MAX_INPUT = 128
OUTPUT_TOKENS = 16


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_imports(*modules):
    prefix = Path(sys.prefix).resolve()
    if sys.prefix == sys.base_prefix:
        raise RuntimeError("Run the oracle using the isolated CPU reference virtual environment")
    for module in modules:
        if not Path(module.__file__).resolve().is_relative_to(prefix):
            raise RuntimeError(f"Unexpected {module.__name__} import from {module.__file__}")


def make_reference(data_root, output, threads):
    import torch
    import transformers
    from transformers import AutoModelForCausalLM

    verify_imports(torch, transformers)
    if torch.version.cuda is not None or not torch.__version__.endswith("+cpu"):
        raise RuntimeError("Reference requires official CPU-only PyTorch")
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    source = assets.verify(data_root)
    workload = data_root / "workloads"
    manifest_path = workload / "workload_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    development = workload / manifest["splits"]["development"]["path"]
    if file_hash(development) != manifest["splits"]["development"]["sha256"]:
        raise ValueError("Development workload differs from the manifest")
    with development.open(encoding="utf-8") as stream:
        records = [json.loads(row) for row in stream][PROMPTS]
    if len(records) != PROMPTS.stop - PROMPTS.start:
        raise ValueError("Workload is missing reference prompts")
    if manifest["tokenizer"]["revision"] != source["model"]["revision"]:
        raise ValueError("Workload tokenizer revision differs from model revision")
    model_path = data_root / source["model"]["path"]
    model = AutoModelForCausalLM.from_pretrained(
        model_path, dtype=torch.float32, attn_implementation="eager",
        local_files_only=True, trust_remote_code=False,
    ).eval()
    if any(param.dtype != torch.float32 or param.device.type != "cpu"
           for param in model.parameters()):
        raise RuntimeError("Reference model is not fully CPU FP32")
    vocab = model.config.vocab_size
    if model.get_input_embeddings().weight is not model.get_output_embeddings().weight:
        raise RuntimeError("Reference model lost its tied embeddings")
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as temporary, torch.inference_mode():
        stage = Path(temporary)
        index = []
        with (stage / "logits.f32le").open("wb") as raw:
            for prompt in records:
                # Preserve the original absolute positions for the first 128 IDs.
                ids = prompt["token_ids"][:MAX_INPUT]
                prev = torch.tensor([ids], dtype=torch.long)
                cache = None
                accepted, margins = [], []
                offset = raw.tell()
                for step in range(OUTPUT_TOKENS):
                    out = model(input_ids=prev, past_key_values=cache, use_cache=True,
                                logits_to_keep=1)
                    cache = out.past_key_values
                    values = out.logits[0, -1]
                    if values.numel() != vocab or not torch.isfinite(values).all().item():
                        raise RuntimeError(f"Invalid oracle logits for {prompt['id']} step {step}")
                    top = values.topk(2).values.tolist()
                    token = int(values.argmax().item())
                    raw.write(values.numpy().astype("<f4", copy=False).tobytes())
                    accepted.append(token)
                    margins.append(top[0] - top[1])
                    prev = torch.tensor([[token]], dtype=torch.long)
                index.append({
                    "id": prompt["id"], "text_sha256": prompt["text_sha256"],
                    "original_input_tokens": prompt["token_count"], "input_ids": ids,
                    "continuation_ids": accepted, "top1_top2_margins": margins,
                    "logits_byte_offset": offset, "logits_shape": [OUTPUT_TOKENS, vocab],
                })
                print(f"{len(index)}/{len(records)} {prompt['id']}", flush=True)
        evidence = {
            "model_id": source["model"]["repo_id"],
            "model_revision": source["model"]["revision"],
            "checkpoint_sha256": source["model"]["files"]["model.safetensors"]["sha256"],
            "workload_manifest_sha256": file_hash(manifest_path),
            "torch": torch.__version__, "transformers": transformers.__version__,
            "device": "cpu", "dtype": "float32", "threads": threads,
            "unique_parameter_bytes": sum(p.numel() * p.element_size() for p in model.parameters()),
            "replay": {
                "prompt_cap": MAX_INPUT, "prompt_cap_side": "keep_first",
                "greedy_tokens": OUTPUT_TOKENS, "eos_ignored": True,
                "logits": "logits.f32le", "logits_sha256": file_hash(stage / "logits.f32le"),
            },
            "prompts": index,
        }
        (stage / "reference.json").write_text(json.dumps(evidence, indent=2) + "\n",
                                               encoding="utf-8")
        for file in ("logits.f32le", "reference.json"):
            (stage / file).replace(output / file)
    return output / "reference.json"


def main(argv):
    root = Path(os.environ.get("KUDAPOOL_DATA", Path.home() / "kudapool-data"))
    parser = argparse.ArgumentParser(prog="python -m kudapool reference", description=__doc__)
    parser.add_argument("--root", type=Path, default=root)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args(argv)
    if args.threads < 1:
        parser.error("--threads must be positive")
    try:
        path = make_reference(args.root, args.output or args.root / "reference", args.threads)
    except (OSError, ValueError, RuntimeError) as error:
        parser.error(str(error))
    print(path)
    return 0
