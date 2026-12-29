"""Regression cases for local Rise subdivision indices."""
import unittest

import numpy as np

from glb import _triangle_indices


class RiseTriangleTests(unittest.TestCase):
    def setUp(self):
        self.indices = np.array([0, 1, 2, 0, 1, 3], dtype="<u2")

    def test_subdivision_keeps_original_indices(self):
        seg = _triangle_indices(self.indices, 3, 3, 4, 0, 1)
        np.testing.assert_array_equal(seg, [0, 1, 3])
        self.assertTrue(np.shares_memory(seg, self.indices))

    def test_out_of_range_is_not_clipped(self):
        with self.assertRaisesRegex(ValueError, "索引 3 越界"):
            _triangle_indices(self.indices, 3, 3, 3, 0, 1)
        self.assertEqual(self.indices[-1], 3)

    def test_invalid_ranges_and_truncated_faces(self):
        for start, count in [(-1, 3), (0, 0), (0, 4), (4, 3), (0, 9)]:
            with self.subTest(start=start, count=count), self.assertRaises(ValueError):
                _triangle_indices(self.indices, start, count, 4, 0, 1)


if __name__ == "__main__":
    unittest.main()
