#!/usr/bin/env python3
"""RE Engine `.mdf2` 解析（Rise 优先）：材质名 + 贴图槽路径。

字段依据：RE-Mesh-Editor 的 file_re_mdf.py（GPL，只参考格式）+ 实机数据。
版本按文件名后缀（如 `.mdf2.23` → 23 = MHRSB）。

用法：
  python tools/re_rise/mdf.py inspect <mdf2> [--json]
"""

from __future__ import annotations

import json
import struct
import sys

MDF_MAGIC = 4605005  # b"MDF\x00"


def _u16(b, o): return struct.unpack_from("<H", b, o)[0]
def _u32(b, o): return struct.unpack_from("<I", b, o)[0]
def _i32(b, o): return struct.unpack_from("<i", b, o)[0]
def _u64(b, o): return struct.unpack_from("<Q", b, o)[0]


def read_utf16(b: bytes, off: int) -> str:
    end = off
    while end + 1 < len(b) and b[end:end + 2] != b"\x00\x00":
        end += 2
    return b[off:end].decode("utf-16le", errors="replace")


class Material:
    def __init__(self):
        self.name = ""
        self.shader_type = 0
        self.flags = 0
        self.textures = []  # (type, path)
        self.props = {}
        self.mmtr = ""


class Mdf:
    def __init__(self, path):
        with open(path, "rb") as f:
            self.data = f.read()
        self.path = path
        self.version = int(path.rsplit(".", 1)[-1], 10)
        self._read()

    def _read(self):
        b = self.data
        if _u32(b, 0) != MDF_MAGIC:
            raise ValueError(f"不是 mdf2（magic={_u32(b, 0):#x}）")
        self.version_header = _u16(b, 4)
        count = _u16(b, 6)
        self.material_count = count
        self.materials = []
        off = 16  # header: magic u32 + version u16 + count u16 + flags u64
        for _ in range(count):
            m = Material()
            name_off = _u64(b, off)
            name_hash = _u32(b, off + 8)
            prop_block = _i32(b, off + 12)
            prop_count = _i32(b, off + 16)
            tex_count = _i32(b, off + 20)
            p = off + 24
            if self.version >= 19:
                p += 8  # GPBF counts
            if self.version >= 31:
                p += 4  # bakeTextureArraySize
            shader_type = _i32(b, p)
            flags = _i32(b, p + 4)
            p += 8
            if self.version >= 31:
                p += 12  # flagsB + shaderLODNum
            prop_headers = _u64(b, p)
            tex_headers = _u64(b, p + 8)
            p += 16
            if self.version >= 19:
                p += 8  # GPUBufferOffset
            prop_data = _u64(b, p)
            mmtr_path = _u64(b, p + 8)
            p += 16
            if self.version >= 31:
                p += 8

            m.name = read_utf16(b, name_off)
            m.shader_type = shader_type
            m.flags = flags
            m.name_hash = name_hash
            if 0 < mmtr_path < len(b):
                m.mmtr = read_utf16(b, mmtr_path)
            # Rise MDF 23 的属性头为名称指针、两个哈希、块内字节偏移、浮点数个数。
            if self.version == 23 and 0 < prop_headers and 0 < prop_data:
                for k in range(min(prop_count, (len(b) - prop_headers) // 24)):
                    key, rel, width = struct.unpack_from("<Q8xIH", b, prop_headers + 24 * k)
                    end = rel + width * 4
                    if not (0 < key < len(b) and 1 <= width <= 4
                            and end <= prop_block and prop_data + end <= len(b)):
                        continue
                    values = struct.unpack_from(f"<{width}f", b, prop_data + rel)
                    m.props[read_utf16(b, key)] = values[0] if width == 1 else values
            for t in range(tex_count):
                t_off = tex_headers + t * (32 if self.version >= 13 else 24)
                type_off = _u64(b, t_off)
                path_off = _u64(b, t_off + 16)
                m.textures.append((read_utf16(b, type_off), read_utf16(b, path_off)))
            self.materials.append(m)
            off = p  # 下一条材质（80 字节）

    def inspect(self):
        out = {"file": self.path, "version": self.version, "materials": []}
        for m in self.materials:
            out["materials"].append({
                "name": m.name,
                "shaderType": m.shader_type,
                "flags": m.flags,
                "textures": [{"type": t, "path": p} for t, p in m.textures],
            })
        return out


def main():
    if len(sys.argv) < 3:
        print(__doc__)
        return 1
    mdf = Mdf(sys.argv[2])
    info = mdf.inspect()
    if "--json" in sys.argv:
        print(json.dumps(info, ensure_ascii=False, indent=2))
        return 0
    print(f"file    : {info['file']}")
    print(f"version : {info['version']}  materials {len(info['materials'])}")
    for m in info["materials"]:
        print(f"  [{m['name']}] shader={m['shaderType']} flags={m['flags']}")
        for t in m["textures"]:
            print(f"    {t['type']:<20} {t['path']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
