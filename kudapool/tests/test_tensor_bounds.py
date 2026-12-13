"""Shape arithmetic exercised through the extension before storage access."""
import unittest

import torch


class TensorBounds(unittest.TestCase):
    def test_element_count_and_stride_overflow(self):
        limit = (1 << 63) - 1
        for shape in ((limit, 2), (0, limit, 2), (limit, 0, 2)):
            with self.subTest(shape=shape), self.assertRaisesRegex(RuntimeError, "shape product"):
                torch.zeros(shape)

    def test_byte_count_overflow(self):
        with self.assertRaisesRegex(RuntimeError, "byte count"):
            torch.zeros((1 << 62,), dtype=torch.float32)

    def test_inferred_shape_cannot_overflow(self):
        for shape in ((-1, 1 << 62, 2), (-1, -2)):
            with self.subTest(shape=shape), self.assertRaises(RuntimeError):
                torch.zeros(4).reshape(shape)

    def test_slice_constant_time_at_large_step(self):
        tensor = torch.tensor([4, 5, 6])
        self.assertEqual(tensor[::(1 << 63) - 1].tolist(), [4.0])
        self.assertEqual(tensor[10**6:].tolist(), [])
        self.assertEqual(torch.zeros(2, 0)[1].shape, (0,))

    def test_quantized_view_rejects_invalid_layout(self):
        weights = torch.frombuffer(bytes(288), torch.q4_k).reshape(2, 256)
        with self.assertRaisesRegex(RuntimeError, "quantized"):
            weights.transpose(0, 1)
