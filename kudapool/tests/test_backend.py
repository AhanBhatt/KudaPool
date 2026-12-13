"""Linux integration tests. Each extension needs its own interpreter."""

from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

from kudapool import backend


class BackendGate(unittest.TestCase):
    def rejected(self, **env):
        run = subprocess.run(
            [sys.executable, "-m", "kudapool", "check", "--backend", "cuda-host"],
            cwd=backend.ROOT, env={**os.environ, **env},
            capture_output=True, text=True, timeout=60,
        )
        self.assertEqual(run.returncode, 1, run.stderr or run.stdout)
        status = json.loads(run.stdout)
        self.assertFalse(status["passed"])
        print(status, flush=True)
        return status["error"]

    def test_hidden_gpu(self):
        error = self.rejected(CUDA_VISIBLE_DEVICES="-1")
        self.assertIn("cuInit", error)
        self.assertIn("(100)", error)

    def test_sim_in_native_directory(self):
        root = Path(os.environ.get("KUDAPOOL_BUILD", Path.home() / "kudapool-build"))
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "cuda-host").symlink_to(root / "sim", target_is_directory=True)
            self.assertIn("Requested cuda-host, loaded sim",
                          self.rejected(KUDAPOOL_BUILD=tmp))

    def test_missing_native_build(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertIn("Build cuda-host first", self.rejected(KUDAPOOL_BUILD=tmp))


class AdapterLifecycle(unittest.TestCase):
    """Run this class once per backend in separate processes."""

    def setUp(self):
        self.target = os.environ.get("TEST_BACKEND", "sim")
        self.core = backend.load(self.target)["_torch"]
        self.assertEqual(self.core._backend_info()["backend"], self.target)
        self.addCleanup(self.core._backend_close)

    def test_owner(self):
        with ThreadPoolExecutor(max_workers=1) as executor:
            for operation in (self.core._backend_info, self.core._backend_close):
                with self.assertRaisesRegex(RuntimeError, "thread"):
                    executor.submit(operation).result()
        self.assertEqual(self.core._backend_info()["backend"], self.target)

    def test_invalid_inputs_do_not_launch(self):
        for a, b in [(b"", b""), (b"x", b"x"), (bytes(4), bytes(8))]:
            with self.assertRaises(ValueError):
                self.core._backend_add(a, b)
        self.assertEqual(self.core._backend_info()["completed_launches"], 0)

    def test_close_and_reopen(self):
        for _ in range(2):
            self.assertEqual(self.core._backend_info()["completed_launches"], 0)
            raw = struct.pack("f", 3.5)
            zero, value, _ = self.core._backend_add(raw, raw)
            self.assertEqual(zero, bytes(4))
            self.assertEqual(value, struct.pack("f", 7.0))
            self.assertEqual(self.core._backend_info()["completed_launches"], 1)
            self.core._backend_close()
            self.core._backend_close()


if __name__ == "__main__":
    unittest.main()
