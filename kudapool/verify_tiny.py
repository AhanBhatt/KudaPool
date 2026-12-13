"""Run bounded fixture, alias and decoder checks in the selected backend."""

from io import StringIO
import json
import os
import sys
import unittest
from unittest.mock import patch

from . import backend


def run(target, out):
    modules = backend.load(target)
    core = modules["_torch"]
    try:
        identity = backend.identify(target, modules)
        sys.path.insert(0, str(backend.ROOT / "vLLM/tests"))
        suite = unittest.defaultTestLoader.loadTestsFromNames([
            "kudapool.tests.test_resident_model", "kudapool.tests.test_tensor_bounds",
            "kudapool.tests.test_tensor_storage",
        ])
        stream = StringIO()
        with patch.dict(os.environ, {"TEST_BACKEND": target}):
            tests = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
        report = {
            "passed": tests.wasSuccessful() and tests.testsRun > 0 and not tests.skipped,
            "identity": identity, "tests": tests.testsRun, "transcript": stream.getvalue(),
        }
    finally:
        core._backend_close()
    payload = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if out:
        out.mkdir(parents=True, exist_ok=True)
        (out / f"tiny-{target}.json").write_text(payload, encoding="utf-8")
    print(payload, end="")
    return 0 if report["passed"] else 1
