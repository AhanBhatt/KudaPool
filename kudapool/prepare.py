"""Tokenize and freeze the Dolly workload specified for KudaPool v1."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from . import assets

SYSTEM_TEXT = "You are a helpful assistant."
TARGETS = {"development": 128, "reporting": 512}
SOURCE_NAME = "databricks-dolly-15k.jsonl"


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def select_raw(dataset):
    unique = {}
    with dataset.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            record = json.loads(line)
            instruction, context = record["instruction"], record["context"]
            key = hashlib.sha256((instruction + "\0" + context).encode("utf-8")).hexdigest()
            if key not in unique:
                user = instruction + ("\n\nContext:\n" + context if context else "")
                unique[key] = (line_number, record["category"], user)
    return unique


def tokenize_workload(dataset, tokenizer, revision):
    records = {partition: [] for partition in TARGETS}
    unique = select_raw(dataset)
    for key in sorted(unique):
        partition = "development" if int(key[:8], 16) % 5 == 0 else "reporting"
        rows = records[partition]
        if len(rows) >= TARGETS[partition]:
            continue
        line, category, user = unique[key]
        ids = tokenizer.apply_chat_template(
            [{"role": "system", "content": SYSTEM_TEXT}, {"role": "user", "content": user}],
            add_generation_prompt=True, tokenize=True, truncation=False, return_dict=False,
        )
        if 32 <= len(ids) <= 512:
            rows.append({
                "id": f"dolly-{line}", "partition": partition, "category": category,
                "text_sha256": key, "tokenizer_revision": revision,
                "token_count": len(ids), "token_ids": ids,
            })
        if all(len(records[name]) == count for name, count in TARGETS.items()):
            return records
    counts = {name: len(rows) for name, rows in records.items()}
    raise ValueError(f"Dolly splits have insufficient qualifying prompts: {counts}")


def write_atomic(path, lines):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n",
                                dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            stream.writelines(lines)
        temporary.replace(path)
    finally:
        if temporary:
            temporary.unlink(missing_ok=True)


def prepare(data_root, output):
    from tokenizers import __version__ as tokenizers_version
    from transformers import AutoTokenizer, __version__ as transformers_version

    manifest = json.loads(assets.LOCK.read_text(encoding="utf-8"))
    dataset_source = manifest["dataset"]
    model_source = manifest["model"]
    dataset = data_root / dataset_source["path"] / SOURCE_NAME
    dataset_hash = digest(dataset)
    if dataset_hash != assets.EXPECTED[SOURCE_NAME]:
        raise ValueError(f"{SOURCE_NAME} SHA-256 mismatch: {dataset_hash}")
    model = data_root / model_source["path"]
    tokenizer_files = ("config.json", "merges.txt", "tokenizer.json", "tokenizer_config.json", "vocab.json")
    for name in tokenizer_files:
        if digest(model / name) != model_source["files"][name]["sha256"]:
            raise ValueError(f"{name} does not match the pinned tokenizer")
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True, trust_remote_code=False)
    records = tokenize_workload(dataset, tokenizer, model_source["revision"])
    splits = {}
    for partition, rows in records.items():
        path = output / f"{partition}.jsonl"
        write_atomic(path, (json.dumps(row, separators=(",", ":")) + "\n" for row in rows))
        splits[partition] = {
            "path": path.name, "sha256": digest(path), "count": len(rows),
            "tokens": sum(row["token_count"] for row in rows),
            "length_range": [min(row["token_count"] for row in rows),
                             max(row["token_count"] for row in rows)],
            "rows": [{k: v for k, v in row.items() if k != "token_ids"} for row in rows],
        }
    result = {
        "dataset": {
            "id": dataset_source["repo_id"], "revision": dataset_source["revision"],
            "sha256": dataset_hash, "license": dataset_source["license"],
            "source_url": "https://huggingface.co/datasets/databricks/databricks-dolly-15k",
        },
        "tokenizer": {
            "id": model_source["repo_id"], "revision": model_source["revision"],
            "transformers": transformers_version, "tokenizers": tokenizers_version,
            "file_hashes": {name: model_source["files"][name]["sha256"] for name in tokenizer_files},
        },
        "selection": {
            "system": SYSTEM_TEXT, "generation_prompt": True, "prompt_length": [32, 512],
            "calibration_development_indices": [0, 64],
            "reference_development_indices": [64, 96],
        },
        "splits": splits,
    }
    path = output / "workload_manifest.json"
    write_atomic(path, [json.dumps(result, indent=2) + "\n"])
    return path


def main(argv):
    default_root = Path(os.environ.get("KUDAPOOL_DATA", Path.home() / "kudapool-data"))
    parser = argparse.ArgumentParser(prog="python -m kudapool prepare", description=__doc__)
    parser.add_argument("--root", type=Path, default=default_root)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    try:
        path = prepare(args.root, args.output or args.root / "workloads")
    except ImportError:
        parser.error("Run bash kudapool/scripts/setup-assets.sh and use the assets environment.")
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(path)
    return 0
