#!/usr/bin/env python3
"""RE Engine `.mesh` 解析（Rise 优先），P1 起点。

字段依据：RE-Mesh-Editor（GPL，行为参考）与 alphazolam 的 010 模板（MIT）。
本文件独立实现，只读不写。

版本按**文件名后缀**解析（如 `em124_00.mesh.2109148288` → internal 100 = MHRSB），
文件头里的 version 字段只作信息。

用法：
  python tools/re_rise/mesh.py inspect <mesh> [--json]
  python tools/re_rise/mesh.py inspect <mesh> --lod 1
"""

from __future__ import annotations

import json
import struct
import sys

MESH_MAGIC = 1213416781  # b"MESH"

# file version（文件名后缀） -> internal version
FILE_VERSION_TO_INTERNAL = {
    1808282334: 75,   # DMC5
    1808312334: 80,   # RE2
    1902042334: 85,   # RE3
    2101050001: 90,   # RE8
    2109108288: 95,   # RE RT
    220128762: 96,    # RE7 RT
    2109148288: 100,  # MH Rise / Sunbreak
    230110883: 105,   # SF6
    221108797: 110,   # RE4
    231011879: 115,   # DD2
    240306278: 120,   # Kunitsu-Gami
    240423143: 124,   # DD2 new
    240424828: 125,   # Dead Rising
    240820143: 130,   # MH Wilds (beta)
    241111606: 130,   # MH Wilds
}
VERSION_RE8 = 90
VERSION_DR = 125
VERSION_DD2NEW = 124
VERSION_ONI2 = 127    # Wilds 分支起点（对照插件 file_re_mesh.py 的同名常量）
VERSION_WILDS = 130   # MH Wilds


def _u8(b, o): return b[o]
def _u16(b, o): return struct.unpack_from("<H", b, o)[0]
def _i16(b, o): return struct.unpack_from("<h", b, o)[0]
def _u32(b, o): return struct.unpack_from("<I", b, o)[0]
def _u64(b, o): return struct.unpack_from("<Q", b, o)[0]
def _f32(b, o): return struct.unpack_from("<f", b, o)[0]


class Mesh:
    def __init__(self, path):
        with open(path, "rb") as f:
            self.data = f.read()
        self.path = path
        self.file_version = int(path.rsplit(".", 1)[-1], 10)
        self.version = FILE_VERSION_TO_INTERNAL.get(self.file_version)
        if self.version is None:
            raise ValueError(f"未知的 mesh 文件版本: {path.rsplit('.', 1)[-1]}")
        self._read_header()

    # ---------------------------------------------------------------- header
    def _read_header(self):
        """读文件头。

        **Wilds（internal >= 127）的布局与旧版完全不同**（对照插件
        `file_re_mesh.py` 的 `version >= VERSION_ONI2` 分支）：

          0   magic              u32
          4   version            u32   （Wilds 这里存的是内部版本号，不是文件后缀版本）
          8   fileSize           u32
          12  lodGroupNameHash   u32   ← 旧版没有这个字段
          16  wilds_unkn1        u32
          20  nameCount          i16
          22  contentFlag        u16   （2 字节 bitflag）
          24  sf6UnknCount       i16
          26  wilds_unkn2        u32
          30  wilds_unkn3        u32
          34  wilds_unkn4        u32
          38  wilds_unkn5        i16
          40  17 个 u64 offset   （verticesOffset 在最前）

        旧版则是 0x10 contentFlag / 0x12 nameCount / 0x18 起 13 个 u64。

        用 082 的 ch90_082_0000.mesh.241111606 实测验证：
          @40  verticesOffset          = 116480
          @48  meshGroupOffset         = 176      ← LOD 头（material_count=15、total_mesh=37 全对）
          @120 skeletonOffset          = 9488
          @152 nameOffsetsOffset       = 96464
        """
        b = self.data
        magic = _u32(b, 0)
        if magic != MESH_MAGIC:
            raise ValueError(f"不是 RE mesh（magic={magic:#x}）")
        self.header_version = _u32(b, 4)
        self.file_size = _u32(b, 8)
        self.offsets = {}

        if self.version >= VERSION_WILDS:
            # ---- Wilds 布局
            self.lod_group_name_hash = _u32(b, 12)
            self.wilds_unkn1 = _u32(b, 16)
            self.name_count = _i16(b, 20)
            self.content_flag = _u16(b, 22)
            self.sf6_unkn_count = _i16(b, 24)
            self.wilds_unkn2 = _u32(b, 26)
            self.wilds_unkn3 = _u32(b, 30)
            self.wilds_unkn4 = _u32(b, 34)
            self.wilds_unkn5 = _i16(b, 38)
            fields = ["verticesOffset", "meshGroupOffset", "shadowMeshGroupOffset",
                      "occlusionMeshGroupOffset", "normalRecalcOffset", "blendShapesOffset",
                      "meshOffset", "sf6unkn1", "floatsOffset", "aabbOffset",
                      "skeletonOffset", "materialNameRemapOffset", "boneNameRemapOffset",
                      "blendShapeNameOffset", "nameOffsetsOffset", "streamingInfoOffset",
                      "sf6unkn4"]
            off = 40
        else:
            # ---- 旧布局（SF6 之前）
            self.lod_group_name_hash = 0
            self.content_flag = _u16(b, 0x10)
            self.name_count = _u16(b, 0x12)
            fields = ["meshGroupOffset", "shadowMeshGroupOffset", "occlusionMeshGroupOffset",
                      "skeletonOffset", "normalRecalcOffset", "blendShapesOffset", "aabbOffset",
                      "meshOffset", "floatsOffset", "materialNameRemapOffset",
                      "boneNameRemapOffset", "blendShapeNameOffset", "nameOffsetsOffset"]
            off = 0x18

        for name in fields:
            self.offsets[name] = _u64(b, off)
            off += 8

    def _string_at(self, off):
        end = self.data.find(b"\x00", off)
        if end < 0:
            end = len(self.data)
        return self.data[off:end].decode("utf-8", errors="replace")

    # ---------------------------------------------------------------- names
    def read_names(self):
        b = self.data
        off = self.offsets["nameOffsetsOffset"]
        self.raw_names = []
        if not off:
            return self.raw_names
        for i in range(self.name_count):
            s = _u64(b, off + i * 8)
            self.raw_names.append(self._string_at(s))
        return self.raw_names

    # ---------------------------------------------------------------- LOD
    def read_lod(self):
        b = self.data
        off = self.offsets["meshGroupOffset"]
        if not off:
            raise ValueError("没有 LOD 组（meshGroupOffset=0）")
        self.lod_group_count = _u8(b, off)
        self.material_count = _u8(b, off + 1)
        self.uv_count = _u8(b, off + 2)
        self.skin_weight_count = _u8(b, off + 3)
        self.total_mesh_count = _u16(b, off + 4)
        self.has32_index = _u8(b, off + 6)
        p = off + 8
        if self.version < VERSION_RE8:
            p += 8
        self.sphere = [_f32(b, p + i * 4) for i in range(4)]
        self.bbox = [_f32(b, p + 16 + i * 4) for i in range(8)]
        offset_offset = _u64(b, p + 48)
        self.lod_group_offsets = [_u64(b, offset_offset + i * 8) for i in range(self.lod_group_count)]

        self.lod_groups = []
        for gi, g_off in enumerate(self.lod_group_offsets):
            mesh_groups = self._read_lod_group(g_off)
            self.lod_groups.append({"index": gi, "offset": g_off, "meshGroups": mesh_groups})
        return self.lod_groups

    def _read_lod_group(self, off):
        b = self.data
        count = _u8(b, off)
        vertex_format = _u8(b, off + 1)
        distance = _f32(b, off + 4)
        offset_offset = _u64(b, off + 8)
        group_offs = [_u64(b, offset_offset + i * 8) for i in range(count)]
        groups = []
        for g_off in group_offs:
            groups.append(self._read_mesh_group(g_off, vertex_format, distance))
        return groups

    def _read_mesh_group(self, off, vertex_format, distance):
        b = self.data
        viscon = _u8(b, off)
        mesh_count = _u8(b, off + 1)
        vertex_count = _u32(b, off + 8)
        index_count = _u32(b, off + 12)
        p = off + 16
        subs = []
        for _ in range(mesh_count):
            # 对照插件 file_re_mesh.py 的 MaterialSubdivision.read：
            #   +0 materialIndex u8 / +1 isQuad u8 / +2 vertexBufferIndex u8 / +3 padding u8
            #   +4 dr_unkn0 u32           （version >= VERSION_DR 125）
            #   +8 faceCount u32 / +12 faceStartIndex u32 / +16 vertexStartIndex u32
            #   +20 streamingOffsetBytes u32 / +24 streamingPlatformSpecificOffsetBytes u32
            #   +28 dr_unkn1 u32          （version >= VERSION_DD2NEW 124）
            # Wilds 130 全部启用 → 每个 subMesh 32 字节
            mat_index = _u8(b, p)
            is_quad = _u8(b, p + 1)
            vb_index = _u8(b, p + 2)
            q = p + 4
            if self.version >= VERSION_DR:
                q += 4                     # dr_unkn0
            num_indices = _u32(b, q)       # faceCount（实为索引数）
            q += 4
            index_start = _u32(b, q)
            q += 4
            vert_start = _u32(b, q)
            q += 4
            if self.version >= VERSION_RE8:
                q += 4                     # streamingOffsetBytes
                q += 4                     # streamingPlatformSpecificOffsetBytes
            if self.version >= VERSION_DD2NEW:
                q += 4                     # dr_unkn1
            p = q
            subs.append({
                "materialIndex": mat_index,
                "isQuad": is_quad,
                "vertexBufferIndex": vb_index,
                "numIndices": num_indices,
                "numTriangles": num_indices // 3,
                "indexStart": index_start,
                "vertexStartIndex": vert_start,
            })
        return {
            "visconGroupId": viscon,
            "vertexCount": vertex_count,
            "numIndices": index_count,
            "numTriangles": index_count // 3,
            "vertexFormat": vertex_format,
            "distance": distance,
            "subMeshes": subs,
        }

    # ---------------------------------------------------------------- skeleton
    def read_skeleton(self):
        """读骨骼表（对照插件 file_re_mesh.py 的 Skeleton.read）。

        布局（从 skeletonOffset 开始顺序读）：
          boneCount            u32
          remapCount           u32
          NULL                 u64
          boneHeaderOffset     u64
          boneLocalMatrixOffset   u64
          boneWorldMatrixOffset   u64
          boneInverseMatrixOffset u64
          boneRemapList        u16 × remapCount
          (align 16)
          boneInfoList         Bone × boneCount      每骨骼 16 字节
          (align 16)
          localMatList         Matrix4x4 × boneCount  每个 64 字节（行主序 16 float）
          worldMatList         同上
          inverseMatList       同上   ← glTF skin 的 inverseBindMatrices
        """
        b = self.data
        off = self.offsets["skeletonOffset"]
        if not off:
            self.bone_count = 0
            self.bones = []
            self.bone_local_matrices = []
            self.bone_world_matrices = []
            self.bone_inverse_matrices = []
            return self.bones
        bone_count = _u32(b, off)
        remap_count = _u32(b, off + 4)
        bone_header_offset = _u64(b, off + 16)
        local_off = _u64(b, off + 24)
        world_off = _u64(b, off + 32)
        inverse_off = _u64(b, off + 40)
        self.bone_count = bone_count
        self.remap_count = remap_count
        self.bone_header_offset = bone_header_offset
        self.bone_local_matrix_offset = local_off
        self.bone_world_matrix_offset = world_off
        self.bone_inverse_matrix_offset = inverse_off

        # boneRemapList
        self.bone_remap = []
        p = off + 48
        for _ in range(remap_count):
            self.bone_remap.append(_u16(b, p))
            p += 2
        p = (p + 15) // 16 * 16        # align 16

        # boneInfoList（每骨骼 16 字节）
        self.bones = []
        for i in range(bone_count):
            self.bones.append({
                "index": _u16(b, p),
                "parent": _i16(b, p + 2),
                "sibling": _i16(b, p + 4),
                "child": _i16(b, p + 6),
                "symmetric": _i16(b, p + 8),
                "useSecondaryWeight": _i16(b, p + 10),
            })
            p += 16
        p = (p + 15) // 16 * 16

        # 三个矩阵表
        def read_mats(start, count):
            out = []
            for i in range(count):
                o = start + i * 64
                if o + 64 > len(b):
                    break
                vals = struct.unpack_from("<16f", b, o)
                out.append(vals)
            return out

        self.bone_local_matrices = read_mats(p, bone_count)
        self.bone_world_matrices = read_mats(p + bone_count * 64, bone_count)
        self.bone_inverse_matrices = read_mats(p + bone_count * 128, bone_count)
        return self.bones

    # ---------------------------------------------------------------- materials / bone names
    def read_remaps(self):
        b = self.data
        self.material_names = []
        self.bone_names = []
        if self.offsets["materialNameRemapOffset"]:
            off = self.offsets["materialNameRemapOffset"]
            for i in range(self.material_count):
                idx = _u16(b, off + i * 2)
                if idx < len(self.raw_names):
                    self.material_names.append(self.raw_names[idx])
        if self.offsets["boneNameRemapOffset"]:
            off = self.offsets["boneNameRemapOffset"]
            for i in range(self.bone_count):
                idx = _u16(b, off + i * 2)
                if idx < len(self.raw_names):
                    self.bone_names.append(self.raw_names[idx])
        for i, bone in enumerate(self.bones):
            bone["name"] = self.bone_names[i] if i < len(self.bone_names) else ""
        return self.material_names, self.bone_names

    # ---------------------------------------------------------------- summary
    def inspect(self, lod=0):
        self.read_names()
        self.read_lod()
        self.read_skeleton()
        self.read_remaps()
        lod_group = self.lod_groups[min(lod, len(self.lod_groups) - 1)]
        meshes = []
        for mg in lod_group["meshGroups"]:
            subs = []
            for s in mg["subMeshes"]:
                mat = self.material_names[s["materialIndex"]] if s["materialIndex"] < len(self.material_names) else ""
                subs.append({"material": mat, "triangles": s["numTriangles"]})
            meshes.append({
                "groupId": mg["visconGroupId"],
                "verts": mg["vertexCount"],
                "triangles": mg["numTriangles"],
                "subs": subs,
            })
        return {
            "file": self.path,
            "fileVersion": self.file_version,
            "internalVersion": self.version,
            "headerVersion": self.header_version,
            "fileSize": self.file_size,
            "contentFlag": self.content_flag,
            "nameCount": self.name_count,
            "lodGroupCount": self.lod_group_count,
            "materialCount": self.material_count,
            "uvCount": self.uv_count,
            "skinWeightCount": self.skin_weight_count,
            "totalMeshCount": self.total_mesh_count,
            "boneCount": self.bone_count,
            "boneNames": [b["name"] for b in self.bones[:10]],
            "materials": self.material_names,
            "meshes": meshes,
        }

    # ---------------------------------------------------------------- 顶点流（Wilds）
    #
    # 对照插件 file_re_mesh.py + re_mesh_parse.py：
    #   Art 文件（本文件）存结构，streaming 文件存顶点/索引数据。
    #
    #   streamingInfoOffset -> StreamingInfo { entryCount, unkn1, entryOffset,
    #                                          entries[{bufferStart, bufferLength}] }
    #   meshOffset          -> MeshBufferHeader { vertexElementOffset, vertexBufferOffset,
    #                          sunbreakOffset, totalBufferSize, vertexBufferSize,
    #                          mainVertexElementCount, vertexElementCount,
    #                          block2FaceBufferOffset, NULL, vertexElementSize, unkn1,
    #                          sunbreakSecondUnknown, sf6unkn0,
    #                          streamingVertexElementOffset, sf6unkn2 }
    #                          之后每个 streaming entry 一个 StreamingBufferHeaderEntry
    #   VertexElementStruct { typing u16, stride u16, posStartOffset u32 }（8 字节）
    #     位于 streamingVertexElementOffset + i * paddedPos(8 * mainVertexElementCount, 16)
    #
    # **RE 的顶点缓冲是「按元素分段」不是交错**：
    #   每个元素占 [posStartOffset, 下一个元素.posStartOffset)，最后一段到 posStartOffset + stride*vertexCount
    #
    VERTEX_TYPE_NAMES = ["Position", "NorTan", "UV", "UV2", "Weight", "Color",
                         "SF6Unknown", "ExtraWeight"]
    VERTEX_TYPE_STRIDE = {"Position": 12, "NorTan": 8, "UV": 4, "UV2": 4,
                          "Weight": 16, "Color": 4, "ExtraWeight": 16}

    @staticmethod
    def _padded(n, align=16):
        return (n + align - 1) // align * align

    def read_streaming_info(self):
        """读 StreamingInfo（Art 文件里）。"""
        off = self.offsets.get("streamingInfoOffset") or 0
        self.streaming_entry_count = 0
        self.streaming_entries = []
        if not off:
            return self.streaming_entries
        b = self.data
        self.streaming_entry_count = _u32(b, off)
        self.streaming_entry_offset = _u64(b, off + 8)
        for i in range(self.streaming_entry_count):
            o = self.streaming_entry_offset + i * 8
            self.streaming_entries.append((_u32(b, o), _u32(b, o + 4)))
        return self.streaming_entries

    def read_mesh_buffer(self):
        """读 MeshBufferHeader + 每个 streaming entry 的头 + 顶点元素描述。"""
        off = self.offsets.get("meshOffset") or 0
        if not off:
            return None
        b = self.data
        o = off
        mb = {}
        mb["vertexElementOffset"] = _u64(b, o); o += 8
        mb["vertexBufferOffset"] = _u64(b, o); o += 8
        mb["sunbreakOffset"] = _u64(b, o); o += 8
        mb["totalBufferSize"] = _u32(b, o); o += 4
        mb["vertexBufferSize"] = _u32(b, o); o += 4
        mb["mainVertexElementCount"] = _u16(b, o); o += 2
        mb["vertexElementCount"] = _u16(b, o); o += 2
        mb["block2FaceBufferOffset"] = _u32(b, o); o += 4
        mb["null"] = _u32(b, o); o += 4
        mb["vertexElementSize"] = _i16(b, o); o += 2
        mb["unkn1"] = _i16(b, o); o += 2
        mb["sunbreakSecondUnknown"] = _u64(b, o); o += 8
        mb["sf6unkn0"] = _u64(b, o); o += 8
        mb["streamingVertexElementOffset"] = _u64(b, o); o += 8
        mb["sf6unkn2"] = _u64(b, o); o += 8
        self.mesh_buffer = mb

        # 每个 streaming entry 的 StreamingBufferHeaderEntry
        hdrs = []
        for i in range(self.streaming_entry_count):
            sh = {}
            sh["unkn0"] = _u64(b, o); o += 8
            sh["totalBufferSize"] = _u32(b, o); o += 4
            sh["vertexBufferLength"] = _u32(b, o); o += 4
            sh["mainVertexElementCount"] = _u16(b, o); o += 2
            sh["vertexElementCount"] = _u16(b, o); o += 2
            sh["unpaddedBufferSize"] = _u32(b, o); o += 4
            sh["unpaddedBufferSize2"] = _u32(b, o); o += 4
            o += 9 * 4        # unkn7..unkn15
            hdrs.append(sh)
        self.streaming_buffer_headers = hdrs

        # 每个 entry 的顶点元素描述
        el_count = mb["mainVertexElementCount"]
        step = self._padded(8 * el_count, 16)
        elements = []
        for i in range(self.streaming_entry_count):
            base = mb["streamingVertexElementOffset"] + i * step
            els = []
            for j in range(el_count):
                eo = base + j * 8
                typ = _u16(b, eo)
                stride = _u16(b, eo + 2)
                start = _u32(b, eo + 4)
                els.append({
                    "type": typ,
                    "name": (self.VERTEX_TYPE_NAMES[typ]
                             if typ < len(self.VERTEX_TYPE_NAMES) else "Unknown%d" % typ),
                    "stride": stride,
                    "posStartOffset": start,
                })
            elements.append(els)
        self.vertex_elements = elements
        return mb

    def read_vertices(self, streaming_path):
        """从 streaming 文件读顶点数据。

        返回 {entry_index: {elementName: [...]}}，以及每个 entry 的 vertexCount。
        """
        import numpy as np

        self.read_streaming_info()
        self.read_mesh_buffer()
        # Small standalone parts can store the entire LOD in the Art file.
        self.inline_vertices = self.streaming_entry_count == 0
        if self.inline_vertices:
            mb = self.mesh_buffer
            start, total = mb["vertexBufferOffset"], mb["totalBufferSize"]
            vlen = mb["vertexBufferSize"]
            base, count = mb["vertexElementOffset"], mb["mainVertexElementCount"]
            if not (0 < vlen < total and 0 < start <= len(self.data) - total
                    and 0 < count <= 64 and 0 < base <= len(self.data) - count * 8):
                raise ValueError("无有效的内嵌顶点和索引缓冲")
            elems = []
            for typ, stride, offset in struct.iter_unpack("<HHI", self.data[base:base+count*8]):
                name = self.VERTEX_TYPE_NAMES[typ] if typ < len(self.VERTEX_TYPE_NAMES) else f"Unknown{typ}"
                elems.append({"type": typ, "name": name, "stride": stride, "posStartOffset": offset})
            self.vertex_elements = [elems]
            self.streaming_entries = [(start, total)]
            self.streaming_buffer_headers = [{"vertexBufferLength": vlen, "unpaddedBufferSize": total}]
            self.streaming_entry_count = 1
            sb = self.data
        else:
            with open(streaming_path, "rb") as stream:
                sb = stream.read()

        result = {}
        counts = {}
        for i in range(self.streaming_entry_count):
            bstart, _ = self.streaming_entries[i]
            sh = self.streaming_buffer_headers[i]
            vlen = sh["vertexBufferLength"]
            vbuf = sb[bstart:bstart + vlen]
            els = self.vertex_elements[i]
            if not els:
                continue

            # 顶点数：用 Position 段的长度
            pos_el = next((e for e in els if e["type"] == 0), None)
            if pos_el is None:
                continue
            pos_start = pos_el["posStartOffset"]
            next_start = None
            for e in els:
                if e["posStartOffset"] > pos_start:
                    next_start = e["posStartOffset"]
                    break
            pos_end = next_start if next_start is not None else len(vbuf)
            vcount = (pos_end - pos_start) // max(pos_el["stride"], 1)
            counts[i] = vcount

            d = {}
            for idx, e in enumerate(els):
                name = e["name"]
                if name in d:
                    continue          # 有些 mesh 有重复元素，取第一个
                start = e["posStartOffset"]
                end = (els[idx + 1]["posStartOffset"]
                       if idx + 1 < len(els) else start + e["stride"] * vcount)
                seg = vbuf[start:end]
                if name == "Position":
                    a = np.frombuffer(seg[:vcount * 12], dtype="<3f")
                    d[name] = a.reshape(-1, 3)
                elif name == "NorTan":
                    a = np.frombuffer(seg[:vcount * 8], dtype="<4b").reshape(-1, 4)
                    a = np.delete(a, 3, axis=1).astype(np.float32) / 127.0
                    d["Normal"] = a[::2]      # 偶数项是法线
                    d["Tangent"] = a[1::2]    # 奇数项是切线
                elif name in ("UV", "UV2"):
                    a = np.frombuffer(seg[:vcount * 4], dtype="<e").astype(np.float32)
                    a = a.reshape(-1, 2).copy()
                    # 不翻转 V（采样验证：不翻转更接近贴图均值）
                    d[name] = a
                elif name == "Weight":
                    # 关键：Wilds 的 Weight 是 16 字节/顶点，但**不是** 8 个 u8 索引：
                    #   前 8 字节 = 一个 u64 位域，压着 6 个 10 位骨骼索引
                    #              （插件 CompressedSixWeightIndices_bits：
                    #                w0:10 w1:10 w2:10 pad0:2 w3:10 w4:10 w5:10 pad1:2）
                    #   后 8 字节 = 8 个 u8 权重（前 6 个有效，/255）
                    # 之前把前 8 字节当成 8 个 u8 索引 → 索引全错 → 权重绑到无关骨骼，
                    # 表现为「骨骼对全身生效」和「一碰物理就扭曲」。
                    raw = np.frombuffer(seg[:vcount * 16], dtype=np.uint8).reshape(-1, 16)
                    bits = raw[:, 0:8].copy().view(np.uint64).ravel()
                    idx6 = np.empty((len(bits), 6), dtype=np.uint16)
                    idx6[:, 0] = bits & 0x3FF
                    idx6[:, 1] = (bits >> 10) & 0x3FF
                    idx6[:, 2] = (bits >> 20) & 0x3FF
                    idx6[:, 3] = (bits >> 32) & 0x3FF   # 跳过 pad0(2 位)
                    idx6[:, 4] = (bits >> 42) & 0x3FF
                    idx6[:, 5] = (bits >> 52) & 0x3FF
                    d["BoneIndices"] = idx6                          # (vcount, 6)
                    d["BoneWeights"] = raw[:, 8:14].astype(np.float32) / 255.0
            result[i] = d

        self.vertex_counts = counts
        return result


def main():
    if len(sys.argv) < 3:
        print(__doc__)
        return 1
    path = sys.argv[2]
    lod = 0
    if "--lod" in sys.argv:
        lod = int(sys.argv[sys.argv.index("--lod") + 1])
    mesh = Mesh(path)
    info = mesh.inspect(lod=lod)
    if "--json" in sys.argv:
        print(json.dumps(info, ensure_ascii=False, indent=2))
        return 0
    print(f"file      : {info['file']}")
    print(f"version   : file={info['fileVersion']} internal={info['internalVersion']} "
          f"header={info['headerVersion']}  fileSize={info['fileSize']}  contentFlag={info['contentFlag']:#06x}")
    print(f"names     : {info['nameCount']}   bones: {info['boneCount']}   materials: {info['materialCount']}")
    print(f"LOD       : groups={info['lodGroupCount']} uv={info['uvCount']} skinWeights={info['skinWeightCount']} "
          f"totalMesh={info['totalMeshCount']}")
    print(f"materials : {', '.join(info['materials'])}")
    print(f"bone names: {', '.join(info['boneNames'])}")
    print(f"meshes@LOD{lod}: {len(info['meshes'])}")
    for m in info["meshes"]:
        subs = "; ".join(f"{s['material']}({s['triangles']}t)" for s in m["subs"])
        print(f"  group {m['groupId']:>3}  verts {m['verts']:>6}  tris {m['triangles']:>6}  {subs}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
