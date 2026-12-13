"""Serve the resident Qwen engine through the existing OpenAI protocol."""

import argparse
import json
import os
from pathlib import Path

from . import backend
from .plan import CONFIG
from .runtime import load_engine


def main(argv):
    parser = argparse.ArgumentParser(prog="python -m kudapool serve", description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--root", type=Path, default=os.environ.get("KUDAPOOL_DATA",
                                                                    Path.home() / "kudapool-data"))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--model-name")
    args = parser.parse_args(argv)
    try:
        settings = json.loads(args.config.read_text(encoding="utf-8"))
        backend.load(settings["backend"])
        from vllm.entrypoints.openai.api_server import serve_resident

        def worker():
            engine, close, _ = load_engine(args.root, settings)
            return engine, close

        return serve_resident(worker, args.host, args.port, args.model_name or settings["model_id"])
    except ImportError as error:
        parser.error(f"{error}. Build the backend and run bash kudapool/scripts/setup-serving.sh")
    except (OSError, RuntimeError, ValueError) as error:
        parser.error(str(error))
    return 1
