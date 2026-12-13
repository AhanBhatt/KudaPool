"""Python ownership rules over the KudaPool torch extension."""
import struct
import unittest

import _torch
import torch


class PythonStorage(unittest.TestCase):
    def test_mutable_and_readonly_memoryviews_are_copied(self):
        raw = bytearray(struct.pack("2f", 1, 2))
        copied = torch.frombuffer(raw)
        readonly = torch.frombuffer(memoryview(raw).toreadonly())
        raw[:] = struct.pack("2f", 3, 4)
        self.assertEqual(copied.tolist(), [1, 2])
        self.assertEqual(readonly.tolist(), [1, 2])
        copied.fill_(8)
        self.assertEqual(struct.unpack("2f", raw), (3, 4))

    def test_writing_bytes_keeps_aliases_and_preserves_original(self):
        raw = struct.pack("2f", 1, 2)
        tensor = torch.frombuffer(raw)
        view = tensor[1:]
        view.fill_(4)
        self.assertEqual(tensor.tolist(), [1, 4])
        self.assertEqual(struct.unpack("2f", raw), (1, 2))

    def test_int64_values_survive_all_python_conversions(self):
        ids = [-(1 << 63), (1 << 63) - 1, (1 << 53) + 1]
        tensor = torch.tensor(ids, dtype=torch.int64)
        self.assertEqual(tensor.tolist(), ids)
        self.assertEqual(tensor[1].item(), ids[1])
        self.assertEqual(tensor.clone().tolist(), ids)

    def test_arena_stats_are_live_and_aliases_share_allocation(self):
        _torch._arena_open(1 << 20)
        try:
            self.check_arena_aliases()
            stats = _torch._arena_stats()
            self.assertEqual(stats["free_bytes"], stats["arena_reserved_bytes"])
            self.assertEqual(stats["suballocation_count"], 0)
        finally:
            _torch._arena_close()
            _torch._backend_close()

    def check_arena_aliases(self):
        tensor = torch.tensor([1.0, 2.0, 3.0])
        gpu = tensor.to("kuda")
        view = gpu[1:]
        self.assertEqual(_torch._arena_stats()["suballocation_count"], 1)
        self.assertEqual(_torch._arena_stats()["h2d_calls"]["workspace"], 1)
        tensor[1:].fill_(4.0)
        clone = view.clone()
        self.assertEqual(clone.tolist(), [4.0, 4.0])
        stats = _torch._arena_stats()
        self.assertEqual(stats["suballocation_count"], 2)
        self.assertEqual(stats["h2d_calls"]["workspace"], 2)
        self.assertEqual(stats["d2h_calls"]["workspace"], 1)
        self.assertEqual(stats["d2d_bytes"]["workspace"], 8)
        self.assertEqual(stats["live_aligned_bytes"] + stats["free_bytes"], 1 << 20)
