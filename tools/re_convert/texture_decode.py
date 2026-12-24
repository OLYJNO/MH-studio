"""Byte layouts and RGBA decoding shared by World and RE texture readers."""

import ctypes
from functools import lru_cache
import hashlib
import io
import os
from pathlib import Path
import struct

from artifact_output import file_lock, staging_dir


BLOCK_BYTES = {"BC1": 8, "BC3": 16, "BC4": 8, "BC5": 16, "BC6H": 16, "BC7": 16}
PIXEL_BYTES = {"R8": 1, "RG8": 2, "RGBA8": 4}
DXGI_KINDS = {28: "RGBA8", 49: "RG8", 61: "R8", 71: "BC1", 77: "BC3", 80: "BC4",
              83: "BC5", 95: "BC6H", 98: "BC7"}
NATIVE = {kind: "read_" + kind.lower() for kind in ("BC1", "BC3", "BC4", "BC5")}
TEX_DLL = Path(__file__).with_name("tex") / "read_dxgi_format.dll"
DECODER_REVISION = "rgba-layout-v2-pillow-bc7"


def mip_bytes(width, height, kind):
    if not (0 < width <= 16384 and 0 < height <= 16384):
        raise ValueError(f"无效纹理尺寸：{width}×{height}")
    if kind in PIXEL_BYTES:
        return width * height * PIXEL_BYTES[kind]
    return ((width + 3) // 4) * ((height + 3) // 4) * BLOCK_BYTES[kind]


def dds_header(w, h, mips, dxgi):
    kind = DXGI_KINDS[dxgi]
    mips = max(1, mips)
    compressed = kind in BLOCK_BYTES
    flags = 0x1007 | (0x80000 if compressed else 0x8) | (0x20000 if mips > 1 else 0)
    pitch = mip_bytes(w, h, kind) if compressed else w * PIXEL_BYTES[kind]
    caps = 0x1000 | (0x400008 if mips > 1 else 0)
    return (b"DDS " + struct.pack("<7I", 124, flags, h, w, pitch, 0, mips) + bytes(44)
            + struct.pack("<II4s", 32, 4, b"DX10") + bytes(20) + struct.pack("<5I", caps, 0, 0, 0, 0)
            + struct.pack("<5I", dxgi, 3, 0, 1, 0))


@lru_cache(maxsize=4)
def native_decoder(path=TEX_DLL):
    try:
        dll = ctypes.CDLL(os.fspath(path))
        for name in NATIVE.values():
            fn = getattr(dll, name)
            fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint, ctypes.c_uint]
            fn.restype = ctypes.c_int
        return dll
    except (OSError, AttributeError):
        return None


def decode_rgba(data, width, height, kind, *, dll_path=TEX_DLL):
    """Decode one mip and crop padded BC blocks to the logical dimensions."""
    needed = mip_bytes(width, height, kind)
    if len(data) < needed:
        raise ValueError(f"{kind} mip 截断：需要 {needed}，实际 {len(data)} 字节")
    data = data[:needed]
    if kind == "RGBA8":
        return data
    if kind in ("R8", "RG8"):
        size = width * height
        pixels = bytearray(b"\0\0\0\xff" * size)
        stride = PIXEL_BYTES[kind]
        pixels[0::4] = data[0::stride]
        if stride == 2:
            pixels[1::4] = data[1::stride]
        return bytes(pixels)
    if kind == "BC7":
        # Use Pillow's maintained BC7 decoder. The shipped legacy DLL differs by mode.
        from PIL import Image
        with Image.open(io.BytesIO(dds_header(width, height, 1, 98) + data)) as image:
            return image.convert("RGBA").tobytes()
    if kind not in NATIVE or not (dll := native_decoder(dll_path)):
        return None
    padded_w, padded_h = (width + 3) & ~3, (height + 3) & ~3
    src = (ctypes.c_uint8 * needed).from_buffer_copy(data)
    dst = (ctypes.c_uint8 * (padded_w * padded_h * 4))()
    if getattr(dll, NATIVE[kind])(src, dst, padded_w, padded_h) != 0:
        return None
    rgba = bytes(dst)
    if width == padded_w:
        return rgba[:width * height * 4]
    stride = padded_w * 4
    return b"".join(rgba[row * stride:row * stride + width * 4] for row in range(height))


@lru_cache(maxsize=8)
def decoder_identity(*extra_paths):
    from PIL import __version__
    parts = [DECODER_REVISION, __version__]
    for path in (TEX_DLL, *extra_paths):
        try:
            with open(path, "rb") as stream:
                parts.append(hashlib.file_digest(stream, "sha256").hexdigest())
        except FileNotFoundError:
            parts.append("missing")
    return ":".join(parts)


def valid_png(path):
    from PIL import Image
    try:
        with Image.open(path) as image:
            if image.format != "PNG":
                return False
            image.verify()
    except (OSError, SyntaxError, ValueError):
        return False
    return True


def png_cache(source, data, directory, render, *, identity, stem=None, force=False):
    """Publish an immutable PNG addressed by source, bytes and decoder identity."""
    directory = Path(directory)
    path_key = os.path.normcase(os.path.abspath(source)).encode("utf-8")
    key = hashlib.sha256(path_key + b"\0" + identity.encode("utf-8") + b"\0")
    key.update(data)
    fingerprint = key.hexdigest()
    target = directory / f"{(stem or Path(source).stem)[:50]}-{fingerprint}.png"
    if not force and valid_png(target):
        return str(target)
    with staging_dir(directory) as work:
        candidate = work / "decoded.png"
        render(candidate)
        if not valid_png(candidate):
            raise ValueError(f"未生成有效 PNG：{source}")
        with file_lock(target):
            if force or not valid_png(target):
                os.replace(candidate, target)
    return str(target)
