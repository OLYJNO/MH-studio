"""Minimal mathutils shim for running Mod3-MHW-Importer outside Blender.

Only the subset used by Mod3Mesh.BoundingBox is implemented (Vector / Matrix).
Bounding-box data is not needed for glTF export, so this stays intentionally small.
"""


class Vector(list):
    def __init__(self, seq=()):
        super().__init__(float(v) for v in seq)

    def __sub__(self, other):
        return Vector(a - b for a, b in zip(self, other))

    def __add__(self, other):
        return Vector(a + b for a, b in zip(self, other))


class Matrix(list):
    def __init__(self, rows=()):
        super().__init__([list(r) for r in rows])

    @property
    def transposed(self):
        return Matrix(zip(*self))
