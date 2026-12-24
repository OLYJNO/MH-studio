#!/usr/bin/env python3
"""RE Engine `.tex` 解析 / BC 解码（Rise 优先）。

Rise 的 TEX 使用 RE 格式，包含尺寸、格式及 mip 表。兼容 BC1/3/4/5/7 及 R8、RG8、RGBA8。

用法：
  python tools/re_rise/tex.py inspect <tex>
  python tools/re_rise/tex.py png <tex> <out.png> [--mip 0]
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import struct
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "re_convert"))
from artifact_output import same_output, staging_dir
from texture_decode import PIXEL_BYTES, decode_rgba, mip_bytes, valid_png

# RE tex format -> (kind, block bytes)
FORMATS = {
    70: ("BC1", 8), 71: ("BC1", 8), 72: ("BC1", 8),
    73: ("BC3", 16), 74: ("BC3", 16), 75: ("BC3", 16),
    79: ("BC4", 8), 80: ("BC4", 8), 81: ("BC4", 8),
    82: ("BC5", 16), 83: ("BC5", 16), 84: ("BC5", 16),
    97: ("BC7", 16), 98: ("BC7", 16), 99: ("BC7", 16),
    28: ("RGBA8", 4), 29: ("RGBA8", 4),
    49: ("RG8", 2),
    61: ("R8", 1),
}


def _u16(b, o): return struct.unpack_from("<H", b, o)[0]
def _u32(b, o): return struct.unpack_from("<I", b, o)[0]
def _u64(b, o): return struct.unpack_from("<Q", b, o)[0]


class Tex:
    def __init__(self, path, *, data=None):
        if data is None:
            with open(path, "rb") as f:
                data = f.read()
        self.data = data
        self.path = path
        self._read_header()

    def _read_header(self):
        b = self.data
        if len(b) < 32 or b[:4] != b"TEX\0":
            raise ValueError("TEX 头部缺失或 magic 无效")
        self.version = _u32(b, 4)
        self.width = _u16(b, 8)
        self.height = _u16(b, 10)
        self.depth = _u16(b, 12)
        self.image_count = b[14]
        self.mip_header_size = b[15]
        self.mip_count = self.mip_header_size // 16
        self.format = _u32(b, 16)
        self.has32 = self.version > 27
        self.header_size = 40 if self.has32 else 32
        self.kind, self.block_bytes = FORMATS.get(self.format, (None, 0))
        table_end = self.header_size + self.mip_header_size
        if not self.width or not self.height or not self.mip_count or self.mip_header_size % 16 or table_end > len(b):
            raise ValueError("TEX 尺寸或 mip 表无效")

        # mip 表：每条 16 字节（offset u64, scanline u32, size u32）
        self.mips = []
        p = self.header_size
        for _ in range(self.mip_count):
            self.mips.append({
                "offset": _u64(b, p),
                "scanline": _u32(b, p + 8),
                "size": _u32(b, p + 12),
            })
            p += 16

    def read_mip(self, index=0):
        if not 0 <= index < self.mip_count:
            raise ValueError(f"mip {index} 越界")
        mip = self.mips[index]
        start = mip["offset"]
        end = start + mip["size"]
        if start < self.header_size + self.mip_header_size or end > len(self.data):
            raise ValueError(f"mip {index} 数据超出 TEX 范围")
        return self.data[start:end]

    def decode(self, mip_index=0):
        """Return logical width, height and RGBA bytes for a selected mip."""
        if not self.kind:
            return None
        data = self.read_mip(mip_index)
        w = max(self.width >> mip_index, 1)
        h = max(self.height >> mip_index, 1)
        rows = h if self.kind in PIXEL_BYTES else (h + 3) // 4
        row_bytes = mip_bytes(w, h, self.kind) // rows
        pitch = self.mips[mip_index]["scanline"]
        if pitch > row_bytes:
            if len(data) < (rows - 1) * pitch + row_bytes:
                raise ValueError(f"mip {mip_index} 行距超出 TEX 数据范围")
            data = b"".join(data[i * pitch:i * pitch + row_bytes] for i in range(rows))
        raw = decode_rgba(data, w, h, self.kind)
        return (w, h, raw) if raw is not None else None

    def to_png(self, out_path, mip_index=0):
        from PIL import Image
        res = self.decode(mip_index)
        if not res:
            raise RuntimeError(f"解码失败（format={self.format} kind={self.kind}）")
        w, h, raw = res
        if same_output(self.path, out_path):
            raise ValueError("PNG 输出不能覆盖源 TEX")
        with staging_dir(Path(out_path).absolute().parent) as work:
            candidate = work / "texture.png"
            Image.frombytes("RGBA", (w, h), raw).save(candidate)
            if not valid_png(candidate):
                raise ValueError("PNG 校验失败")
            os.replace(candidate, out_path)
        return out_path


def main():
    parser = argparse.ArgumentParser(description="读取 RE Engine TEX")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("inspect").add_argument("path")
    png = sub.add_parser("png")
    png.add_argument("path")
    png.add_argument("out", nargs="?")
    png.add_argument("--mip", type=int, default=0)
    args = parser.parse_args()
    try:
        tex = Tex(args.path)
        if args.cmd == "png":
            print(tex.to_png(args.out or args.path + ".png", args.mip))
            return 0
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"TEX 处理失败：{exc}\n")
    if args.cmd == "inspect":
        print(f"file    : {tex.path}")
        print(f"version : {tex.version}  size {tex.width}x{tex.height}x{tex.depth}  "
              f"images {tex.image_count}  mips {tex.mip_count}")
        print(f"format  : {tex.format} ({tex.kind}, {tex.block_bytes} B/block)")
        for i, m in enumerate(tex.mips):
            print(f"  mip{i}: offset {m['offset']}  scanline {m['scanline']}  size {m['size']}")
        print(f"file size: {len(tex.data)}")
        return 0


if __name__ == "__main__":
    sys.exit(main())
