"""mod3 的 numpy 批量解析（替代参考实现里逐顶点 struct.unpack 的热点）。

为什么单独写：参考实现 `Mod3Vertex.marshall()` 每个顶点要跑几十次 Cstruct 调用，
em124（121k 顶点）光解析就 21 秒。这里用 numpy 一次性读整块顶点/面数据，
语义（偏移、vertexSub 调整、10bit 权重拆分、uv 的 1-v）与参考实现逐条对齐，
由 `.tmp` 下的对拍脚本验证「顶点/面/权重/包围盒」完全一致后才切为主路径。

对外接口刻意保持与 convert.py 用到的部分一致：
  Header（含 FloatSegment.lodDistances）、Skeleton.Skeleton、Materials、MeshParts
  MeshParts[i].Header / .traditionalMeshStructure(0)
"""

from __future__ import annotations

import numpy as np


def _import_reference():
    """延迟导入参考实现（只为复用 Header/Bone/Material/PartHeader 的结构定义）。"""
    import os
    import sys

    here = os.path.dirname(os.path.abspath(__file__))
    for sub in ("Mod3-MHW-Importer-master", "Mod3-MHW-Importer-master/mod3",
                "Mod3-MHW-Importer-master/common"):
        p = os.path.join(here, sub)
        if p not in sys.path:
            sys.path.insert(0, p)
    from Mod3Components import MOD3Header, Mod3Materials          # noqa: E402
    from Mod3Skeleton import Mod3SkelletalStructure                # noqa: E402
    from Mod3Mesh import Mod3MeshPartHeader                        # noqa: E402
    from Mod3VertexBuffers import Mod3Vertex                       # noqa: E402
    from common import FileLike as FL                              # noqa: E402
    return (MOD3Header, Mod3Materials, Mod3SkelletalStructure, Mod3MeshPartHeader,
            Mod3Vertex, FL)


def _vertex_dtype(block, block_size):
    """按 blocktype 构造顶点 dtype；字段顺序必须与 Mod3Vertex.fields 一致。"""
    fields = [
        ("pos", "<f4", (3,)),
        ("nrm", "i1", (4,)),
        ("tan", "i1", (4,)),
    ]
    for i in range(int(block.get("uvs", 1))):
        fields.append((f"uv{i}", "<f2", (2,)))
    if "weights" in block:
        fields.append(("w32", "<u4", (1,)))
        if int(block["weights"]) == 8:
            fields.append(("w8", "u1", (4,)))
        fields.append(("bones", "u1", (int(block["weights"]),)))
    if block.get("colour"):
        fields.append(("col", "u1", (4,)))
    dtype = np.dtype(fields)
    if dtype.itemsize < block_size:
        # 参考实现按 blockSize 前进；多出来的字节是 padding
        dtype = np.dtype(fields + [("pad", "u1", (block_size - dtype.itemsize,))])
    elif dtype.itemsize > block_size:
        raise ValueError(f"vertex dtype {dtype.itemsize} > blockSize {block_size}")
    return dtype


def _weights_and_bones(arr, block):
    """把 4wt / 8wt 两种打包拆成 (bone_ids[N,K], weights[N,K])，与参考实现一致。"""
    n = arr.shape[0]
    w32 = arr["w32"].reshape(n).astype(np.uint32)
    if int(block["weights"]) == 4:
        w = np.empty((n, 4), dtype=np.float64)
        w[:, 0] = (w32 & 0x3FF) / 1023.0
        w[:, 1] = ((w32 >> 10) & 0x3FF) / 1023.0
        w[:, 2] = ((w32 >> 20) & 0x3FF) / 1023.0
        w[:, 3] = 1.0 - w[:, 0] - w[:, 1] - w[:, 2]
        bones = arr["bones"].astype(np.int32)
        return bones, w
    # 8 weights: 3×10bit + 4×8bit + 补 1
    # ⚠️ 4×8bit 权重和前面的 3×10bit 共用同一个 1023 分母，**不是 255**。
    # 参考实现（Mod3VertexWeightExtended.WEIGHT_MULTIPLIER）曾写 255，导致 8wt 顶点
    # 权重和最高到 2.27；convert.py 只保留 4 个最大权重再归一化时，第 4~7 个权重
    # 被当成主导（例如 0.56 的骨挤掉 0.24 的骨）→ 顶点绑到跨部位的错误骨骼，
    # 静止姿势正常（rest 蒙皮矩阵是单位阵看不出来），加载动作后被不同骨拉扯成
    # 「撕裂」。实测 em050（煌黑龙）122381 个 8wt 顶点：按 255 和最大 2.271，
    # 按 1023 后全部落在 0.988~1.002。社区同款结论见 Mod3-MHW-Importer issue #14。
    w = np.empty((n, 8), dtype=np.float64)
    w[:, 0] = (w32 & 0x3FF) / 1023.0
    w[:, 1] = ((w32 >> 10) & 0x3FF) / 1023.0
    w[:, 2] = ((w32 >> 20) & 0x3FF) / 1023.0
    w[:, 3:7] = arr["w8"].astype(np.float64) / 1023.0
    w[:, 7] = 1.0 - w[:, :7].sum(axis=1)
    bones = arr["bones"].astype(np.int32)
    return bones, w


def _weight_groups(bones, weights):
    """{bone_id: [(vertex_index, weight), ...]}；同顶点同骨合并并 clamp 0..1（unified）。"""
    n, k = bones.shape
    vidx = np.repeat(np.arange(n, dtype=np.int64), k)
    b = bones.reshape(-1)
    w = weights.reshape(-1)
    # 参考实现：keys 保留所有出现过的骨（哪怕权重 0），累加时只计 w>=0 的项
    w = np.where(w >= 0.0, w, 0.0)
    if len(vidx) == 0:
        return {}
    order = np.lexsort((b, vidx))
    vidx, b, w = vidx[order], b[order], w[order]
    new_group = np.ones(len(vidx), dtype=bool)
    new_group[1:] = (vidx[1:] != vidx[:-1]) | (b[1:] != b[:-1])
    starts = np.flatnonzero(new_group)
    sums = np.add.reduceat(w, starts)
    vidx = vidx[starts]
    b = b[starts]
    sums = np.clip(sums, 0.0, 1.0)
    out = {}
    for bone_id, v, ww in zip(b.tolist(), vidx.tolist(), sums.tolist()):
        out.setdefault(int(bone_id), []).append((int(v), float(ww)))
    return out


class FastMeshPart:
    """一个 mesh part：只在用到时用 numpy 解析顶点/面。"""

    def __init__(self, data, header, part_header, vertex_base_abs, face_base_abs,
                 blocklist):
        self._data = data
        self.Header = part_header
        self._vertex_base_abs = vertex_base_abs
        self._face_base_abs = face_base_abs
        self._block = blocklist.get(part_header.blocktype)
        self._cache = None

    def _read(self):
        if self._cache is not None:
            return self._cache
        h = self.Header
        face_off = self._face_base_abs + int(h.faceOffset) * 2
        faces = np.frombuffer(self._data, dtype="<u2", count=int(h.faceCount),
                              offset=face_off).reshape(-1, 3).astype(np.int64)

        vsub = int(h.vertexSub)
        vmin = int(faces.min()) if len(faces) else 0
        adj = max(0, vsub - vmin)
        vmax = int(faces.max()) if len(faces) else 0
        nvcount = max(int(h.vertexCount), vmax - vmin + 1)

        if self._block is None:
            raise ValueError(f"unknown blocktype 0x{h.blocktype:08x}")
        dtype = _vertex_dtype(self._block, int(h.blockSize))
        v_off = (self._vertex_base_abs + int(h.vertexOffset)
                 + int(h.blockSize) * (vsub + int(h.vertexBase) - adj))
        arr = np.frombuffer(self._data, dtype=dtype, count=nvcount, offset=v_off)

        pos = arr["pos"].astype(np.float32)
        # 参考 decomposeVertices：法线只返回 x/y/z 三个分量，切线返回 x/y/z/w
        nrm = arr["nrm"][:, :3]
        tan = arr["tan"]
        uvs = []
        for i in range(int(self._block.get("uvs", 1))):
            uv = arr[f"uv{i}"].astype(np.float32)
            uv[:, 1] = 1.0 - uv[:, 1]      # 参考 decomposeVertices 的做法
            uvs.append(uv)
        colour = arr["col"] if "colour" in self._block else None

        if "weights" in self._block:
            bones, weights = _weights_and_bones(arr, self._block)
            groups = _weight_groups(bones, weights)
        else:
            groups = {}

        self._cache = {
            "vertices": pos,
            "normals": nrm,
            "tangents": tan,
            "uvs": uvs,
            "faces": faces + adj,          # 与参考 mesh.traditionalMeshStructure 一致
            "weightGroups": groups,
            "colour": colour,
            "properties": h.externalProperties(),
        }
        return self._cache

    def traditionalMeshStructure(self, splitWeights=False):
        return self._read()

    # convert.py 会先看 len(mp.Vertices) / len(mp.Faces) 再决定要不要处理这个 part
    @property
    def Vertices(self):
        return self._read()["vertices"]

    @property
    def Faces(self):
        return self._read()["faces"]


class FastModel:
    pass


def load_mod3_fast(path):
    """快速加载 mod3（骨骼/材质/part 头 + 惰性 numpy 顶点/面）。"""
    (MOD3Header, Mod3Materials, Mod3SkelletalStructure, Mod3MeshPartHeader,
     Mod3Vertex, FL) = _import_reference()

    with open(path, "rb") as f:
        data = f.read()

    fl = FL.FileLike(data)
    header = MOD3Header()
    header.marshall(fl)

    fl.seek(header.boneOffset)
    skeleton = Mod3SkelletalStructure(header.boneCount)
    skeleton.marshall(fl)

    fl.seek(header.materialNamesOffset)
    materials = Mod3Materials(header.materialCount)
    materials.marshall(fl)

    fl.seek(header.meshOffset)
    parts = []
    for _ in range(header.meshCount):
        ph = Mod3MeshPartHeader()
        ph.marshall(fl)
        parts.append(FastMeshPart(data, header, ph, header.vertexOffset,
                                  header.facesOffset, Mod3Vertex.blocklist))

    model = FastModel()
    model.Header = header
    model.Skeleton = skeleton
    model.Materials = materials
    model.MeshParts = parts
    model._bytes = data
    return model
