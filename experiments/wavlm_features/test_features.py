"""CPU checks with artificial activations only."""

import math
import unittest

import torch
from torch.nn import functional as F

from frozen_directsum import (
    combine_blocks,
    duplicated_late,
    early_statistics,
    pool_crops,
    project_extra,
)


class FeatureTests(unittest.TestCase):
    def test_early_population_sd(self):
        frames = torch.stack([torch.ones(512), torch.full((512,), 5.0)])
        expected = torch.cat((torch.full((512,), 3.0), torch.full((512,), 2.0)))
        torch.testing.assert_close(early_statistics(frames), expected)
        self.assertTrue(early_statistics(frames[:1])[512:].eq(0).all())

    def test_late_uses_prefix_twice(self):
        x = torch.arange(768).float()
        expected = x[:512].repeat(2)
        torch.testing.assert_close(duplicated_late(x), expected)
        torch.testing.assert_close(duplicated_late(x[:512]), expected)

    def test_projection(self):
        x = torch.full((2, 3, 1024), 5.0)
        weight = torch.zeros(64, 1024)
        weight[:, 1] = 2
        bias = torch.ones(64)
        mean = torch.full((1024,), 3.0)
        scale = torch.full((1024,), 4.0)
        y = project_extra(x, mean, scale, weight, bias)
        torch.testing.assert_close(y, F.gelu(torch.full((2, 3, 64), 2.0)))
        with self.assertRaises(ValueError):
            project_extra(x, mean, scale * 0, weight, bias)

    def test_raw_crops_before_norm(self):
        deep = torch.zeros(1, 3, 256)
        deep[0, 0, 0] = 6
        deep[0, 1:, 1] = 4
        new = torch.zeros(1, 3, 64)
        new[..., 2] = 1
        actual = pool_crops(deep, new)
        self.assertEqual(tuple(actual.shape), (1, 320))
        self.assertEqual(actual.dtype, torch.float64)
        expected = torch.zeros_like(actual)
        expected[0, :2] = torch.tensor([0.6, 0.8])
        expected[0, 258] = 1
        torch.testing.assert_close(actual, expected / math.sqrt(2))
        self.assertFalse(torch.allclose(actual, combine_blocks(deep, new).mean(1).double()))
        torch.testing.assert_close(pool_crops(deep), deep.double().mean(1).float().double())

    def test_zero_fallback(self):
        value = combine_blocks(torch.zeros(256), torch.zeros(64))
        self.assertAlmostEqual(float(value.square().sum()), 1, places=6)
        for block in (value[:256], value[256:]):
            self.assertAlmostEqual(float(block[0]), 1 / math.sqrt(2))
            self.assertTrue(block[1:].eq(0).all())

    def test_dimensions(self):
        with self.assertRaises(ValueError):
            pool_crops(torch.ones(2, 256))
        with self.assertRaises(ValueError):
            pool_crops(torch.ones(3, 256), torch.ones(1, 3, 64))
        with self.assertRaises(ValueError):
            early_statistics(torch.zeros(0, 512))
        with self.assertRaises(ValueError):
            duplicated_late(torch.zeros(256))


if __name__ == "__main__":
    unittest.main()
