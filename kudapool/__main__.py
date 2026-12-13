"""KudaPool host diagnostics and asset verification."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from . import backend


def main():
    if sys.argv[1:2] == ["assets"]:
        from . import assets

        return assets.main(sys.argv[2:])
    if sys.argv[1:2] == ["prepare"]:
        from . import prepare

        return prepare.main(sys.argv[2:])
    if sys.argv[1:2] == ["reference"]:
        from . import reference

        return reference.main(sys.argv[2:])
    if sys.argv[1:2] == ["plan"]:
        from . import plan

        return plan.main(sys.argv[2:])
    if sys.argv[1:2] == ["serve"]:
        from . import serve

        return serve.main(sys.argv[2:])
    if sys.argv[1:2] == ["bench"]:
        from . import bench

        return bench.main(sys.argv[2:])
    if sys.argv[1:2] == ["profile"]:
        from . import profile

        return profile.main(sys.argv[2:])
    if sys.argv[1:2] == ["report"]:
        from . import report

        return report.main(sys.argv[2:])
    parser = argparse.ArgumentParser(prog="python -m kudapool", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("assets", help="download or verify locked assets")
    commands.add_parser("prepare", help="freeze the pinned tokenized workload")
    commands.add_parser("reference", help="generate CPU FP32 reference logits")
    commands.add_parser("plan", help="validate the bounded Qwen memory layout")
    commands.add_parser("serve", help="serve Qwen with a single resident device owner")
    commands.add_parser("bench", help="run the locked CUDA workload matrix")
    commands.add_parser("profile", help="run the matched Nsight workload")
    commands.add_parser("report", help="generate the standalone recorded report")
    doctor = commands.add_parser("doctor", help="check driver, device and extension identity")
    check = commands.add_parser("check", help="verify backend identity, the tiny model or real Qwen")
    for target in (doctor, check):
        target.add_argument("--backend", choices=backend.TARGETS, default="cuda-host")
    check.add_argument("--suite", choices=["backend", "tiny", "qwen"], default="backend")
    check.add_argument("--output", type=Path)
    check.add_argument("--limit", type=int, choices=range(1, 33))
    check.add_argument("--steps", type=int, choices=range(1, 17), default=16)
    args = parser.parse_args()
    try:
        if args.command == "check" and args.suite == "qwen":
            from . import verify_qwen

            if args.backend != "cuda-host":
                check.error("the locked Qwen oracle requires cuda-host")
            data = Path(os.environ.get("KUDAPOOL_DATA", Path.home() / "kudapool-data"))
            return 0 if verify_qwen.check(data, args.output or data / "correctness",
                                          limit=args.limit, steps=args.steps) else 1
        if args.command == "check" and args.suite == "tiny":
            from . import verify_tiny

            return verify_tiny.run(args.backend, args.output)
        result = backend.run(args.backend, args.command == "check")
    except (ImportError, OSError, RuntimeError, subprocess.SubprocessError) as error:
        print(json.dumps({"passed": False, "requested": args.backend, "error": str(error)}))
        return 1
    print(json.dumps({"passed": True, **result}, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
