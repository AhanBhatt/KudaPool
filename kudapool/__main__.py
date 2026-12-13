"""KudaPool host diagnostics and asset verification."""

import argparse
import json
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
    parser = argparse.ArgumentParser(prog="python -m kudapool", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("assets", help="download or verify locked assets")
    commands.add_parser("prepare", help="freeze the pinned tokenized workload")
    commands.add_parser("reference", help="generate CPU FP32 reference logits")
    commands.add_parser("plan", help="validate the bounded Qwen memory layout")
    doctor = commands.add_parser("doctor", help="check driver, device and extension identity")
    check = commands.add_parser("check", help="run the synchronous backend smoke tests")
    for target in (doctor, check):
        target.add_argument("--backend", choices=backend.TARGETS, default="cuda-host")
    check.add_argument("--suite", choices=["backend"], default="backend")
    args = parser.parse_args()
    try:
        result = backend.run(args.backend, args.command == "check")
    except (ImportError, OSError, RuntimeError, subprocess.SubprocessError) as error:
        print(json.dumps({"passed": False, "requested": args.backend, "error": str(error)}))
        return 1
    print(json.dumps({"passed": True, **result}, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
