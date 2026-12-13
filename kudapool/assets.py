"""Fetch the pinned checkpoint and prompts, or verify them entirely offline."""

import argparse
import hashlib
import json
import os
from pathlib import Path

LOCK = Path(__file__).resolve().parents[1] / "assets.lock.json"
SOURCES = {
    "model": {
        "repo_id": "Qwen/Qwen2.5-0.5B-Instruct",
        "revision": "7ae557604adf67be50417f59c2c2f167def9a775",
        "license": "Apache-2.0",
        "path": "models/qwen2.5-0.5b-instruct",
        "files": [
            "LICENSE", "README.md", "config.json", "generation_config.json",
            "merges.txt", "model.safetensors", "tokenizer.json",
            "tokenizer_config.json", "vocab.json",
        ],
    },
    "dataset": {
        "repo_id": "databricks/databricks-dolly-15k",
        "revision": "d72c16e4644a463b9c678c71d9440befd4594556",
        "license": "CC-BY-SA-3.0",
        "path": "datasets/dolly",
        "files": ["databricks-dolly-15k.jsonl"],
    },
}
# Published Qwen LFS object and the Dolly digest from the build specification.
EXPECTED = {
    "model.safetensors": "fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe",
    "databricks-dolly-15k.jsonl": "2df9083338b4abd6bceb5635764dab5d833b393b55759dffb0959b6fcbf794ec",
}


def download(root, force=False):
    from huggingface_hub import hf_hub_download

    for kind, source in SOURCES.items():
        for name in source["files"]:
            hf_hub_download(
                repo_type=kind, repo_id=source["repo_id"], revision=source["revision"],
                filename=name, local_dir=root / source["path"],
                force_download=force, token=False,
            )


def manifest(root):
    result = {}
    for kind, source in SOURCES.items():
        files = {}
        for name in source["files"]:
            path = root / source["path"] / name
            with path.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            if name in EXPECTED and digest != EXPECTED[name]:
                raise ValueError(f"{name} SHA-256 mismatch, got {digest}")
            files[name] = {"sha256": digest, "bytes": path.stat().st_size}
        result[kind] = {**source, "files": files}
    return result


def verify(root, lock=LOCK):
    expected = json.loads(lock.read_text(encoding="utf-8"))
    actual = manifest(root)
    if actual != expected:
        for kind, source in actual.items():
            for name, data in source["files"].items():
                if expected.get(kind, {}).get("files", {}).get(name) != data:
                    raise ValueError(f"{name} does not match {lock.name}, got {data}")
        raise ValueError(f"Source metadata or file list differs from {lock.name}")
    return actual


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m kudapool assets", description=__doc__)
    parser.add_argument("--root", type=Path, default=os.environ.get("KUDAPOOL_DATA", Path.home() / "kudapool-data"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verify", action="store_true", help="Check local files without network access")
    mode.add_argument("--force-download", action="store_true", help="Replace cached assets before checking")
    mode.add_argument("--create-lock", action="store_true", help="Fetch fresh files and create a missing lock")
    args = parser.parse_args(argv)
    try:
        if args.create_lock and LOCK.exists():
            raise FileExistsError(f"Refusing to replace {LOCK.name}")
        if not args.verify:
            download(args.root, force=args.force_download or args.create_lock)
        if args.create_lock:
            data = manifest(args.root)
            with LOCK.open("x", encoding="utf-8") as output:
                json.dump(data, output, indent=2)
                output.write("\n")
        data = verify(args.root)
    except ImportError:
        parser.error("Run bash kudapool/scripts/setup-assets.sh and use the assets environment.")
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps({"verified": True, **data}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
