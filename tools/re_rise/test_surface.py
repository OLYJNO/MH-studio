"""Rise packed-map regression tests. No game files required."""
import io
import unittest

import numpy as np
from PIL import Image

import glb


class SurfaceTest(unittest.TestCase):
    def pixel(self, layout, *, flip=True):
        data = np.array([[[64, 255, 128, 128]]], dtype=np.uint8)
        metal = np.array([[192]], dtype=np.uint8)
        encoded = glb._encode_surface(data, metal, layout, 0, flip, .5, 2)
        return [np.asarray(Image.open(io.BytesIO(buf)))[0, 0] for buf in encoded]

    def test_layout(self):
        for suffix, expected in [('NRRT', 'nrrt'), ('NRMR', 'nrmr'), ('NRRO', None)]:
            path = 'a_' + suffix + '.tex'
            self.assertEqual(glb._packed_layout({'NRMR_NRRTMap': path}), expected)
            self.assertIsNone(glb._packed_layout({'NRMR_NRRTmap': path}))

    def test_nrrt(self):
        normal, mr = self.pixel('nrrt')
        np.testing.assert_allclose(normal, [218, 218, 127], atol=1)
        np.testing.assert_array_equal(mr, [0, 32, 255, 255])
        reverse, _ = self.pixel('nrrt', flip=False)
        np.testing.assert_allclose(reverse, [218, 37, 127], atol=1)

    def test_nrmr(self):
        normal, mr = self.pixel('nrmr')
        direction = np.array([64., 255., 128.]) / 127.5 - 1
        np.testing.assert_allclose(normal / 127.5 - 1, direction / np.linalg.norm(direction), atol=.008)
        np.testing.assert_array_equal(mr, [0, 64, 255, 255])

    def test_zero_factor(self):
        self.assertEqual(glb._material_scale({'Metallic_Param': 0}, 'Metallic_Param'), 0)
        self.assertEqual(glb._material_scale({}, 'Metallic_Param'), 1)
        self.assertEqual(glb._material_scale({'Metallic': float('nan')}, 'Metallic'), 1)


if __name__ == '__main__':
    unittest.main()
