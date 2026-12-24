"""Monster Hunter World .lmt (MT Framework motion list) reader.

Pure python, no bpy. Format reverse-engineered by the MHW modding community
(Strackeror/MHW-LMT-Loader); this module reimplements the reading half only.

Layout
------
LMT header          0x00 magic "LMT\\0", short version, short entry_count,
                    remaining header fields to 0x18, then uint64 motion offsets.
AnimationBlock      96 bytes: uint64 bone_paths_offset, int bone_path_count,
                    int frame_count, int loop_frame, int[17], uint64 events.
BonePath            48 bytes, see struct below, one per animated channel.
Keyframe buffer     bit-packed quantised keys, decoded by `_Key` below.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field

LMT_MAGIC = b"LMT\0"
KEY_SIZE = {1: 12, 2: 16, 3: 16, 4: 8, 5: 4, 6: 8, 7: 4, 9: 16,
            11: 4, 12: 4, 13: 4, 14: 6, 15: 5}


class LMTError(ValueError):
    def __init__(self, message, *, index=None, kind="invalid"):
        self.index = index
        self.kind = kind
        super().__init__(message if index is None else f"动作 #{index}：{message}")

# usage codes found in BonePath.usage:
#   0 / 3 = rotation (local / armature space, 3 only ever appears on the root)
#   1 / 4 = translation (local / armature space)
#   2     = scale — 3 components in [0,1] remapped by bounds into ~[0.95,1.25];
#           treated as a rotation by the old code, which spun two neck bones
USAGE_ROTATION = (0, 3)
USAGE_TRANSLATION = (1, 4)
USAGE_SCALE = (2,)


@dataclass
class Bounds:
    """Per-channel quantisation window: value = stored * mult + add."""

    mult: tuple
    add: tuple


@dataclass
class Key:
    frame: int  # frames elapsed since the previous key
    value: tuple  # (x, y, z) or (x, y, z, w)


@dataclass
class BonePath:
    buffer_type: int
    usage: int
    joint_type: int
    bone_id: int
    weight: float
    reference_frame: tuple
    bounds: Bounds | None
    buffer: bytes

    @property
    def is_rotation(self) -> bool:
        return self.usage in USAGE_ROTATION

    @property
    def is_translation(self) -> bool:
        return self.usage in USAGE_TRANSLATION

    @property
    def is_scale(self) -> bool:
        return self.usage in USAGE_SCALE


@dataclass
class Motion:
    index: int
    frame_count: int
    loop_frame: int
    paths: list = field(default_factory=list)

    @property
    def duration_frames(self) -> int:
        return self.frame_count


class _Bits:
    """LSB-first bit reader over little-endian words, matching the game."""

    def __init__(self, data: bytes, word_bytes: int):
        self.words = []
        for i in range(0, len(data), word_bytes):
            chunk = data[i : i + word_bytes]
            self.words.append(int.from_bytes(chunk.ljust(word_bytes, b"\0"), "little"))
        self.elem_bits = word_bytes * 8
        self.word_bits = self.elem_bits

    def take(self, bits: int, scale: int = 0) -> float:
        val = 0
        left = bits
        idx = 0
        cur_bits = min(self.elem_bits, left)
        while left > 0:
            val = (val << cur_bits) | (self.words[idx] & ((1 << cur_bits) - 1))
            left -= cur_bits
            idx += 1
            cur_bits = min(self.word_bits, left)
        self.skip(bits)
        maxval = (1 << bits) - 1
        if scale == 1:
            return val / maxval
        if scale == -1:
            if val > (maxval >> 1):
                val -= maxval
            return val / (maxval >> 1)
        return val

    def skip(self, bits: int) -> None:
        left = bits
        while left > 0:
            step = min(left, self.elem_bits)
            self.elem_bits -= step
            left -= step
            if self.elem_bits == 0:
                self.words = self.words[1:]
                self.elem_bits = self.word_bits
            else:
                self.words[0] >>= step


def _lerp3(v, b: Bounds | None):
    if b is None:
        return v
    return tuple(v[i] * b.mult[i] + b.add[i] for i in range(3))


def _lerpq(v, b: Bounds | None):
    if b is None:
        return v
    return tuple(v[i] * b.mult[i] + b.add[i] for i in range(4))


def _decode_key(io, kind: int, bounds: Bounds | None) -> Key:
    """Decode one key. `io` is (bytes, pos) cursor; returns Key and new pos."""
    data, pos = io

    def u32():
        nonlocal pos
        v = struct.unpack_from("<I", data, pos)[0]
        pos += 4
        return v

    def f32(n):
        nonlocal pos
        v = struct.unpack_from("<" + "f" * n, data, pos)
        pos += 4 * n
        return v

    def u16(n):
        nonlocal pos
        v = struct.unpack_from("<" + "H" * n, data, pos)
        pos += 2 * n
        return v

    def u8(n):
        nonlocal pos
        v = data[pos : pos + n]
        pos += n
        return v

    if kind == 1:  # baseFloatVectorKey: 3 floats, implicit frame 1
        return Key(1, f32(3)), pos
    if kind in (2, 3, 9):  # floatVectorKey: 3 floats + uint32 frame
        val = f32(3)
        return Key(u32(), val), pos
    if kind == 4:  # shortVectorKey: 3x uint16 + uint8 frame
        val = tuple(x / 65535 for x in u16(3))
        frame = struct.unpack_from("<H", data, pos)[0]
        pos += 2
        return Key(frame, _lerp3(val, bounds)), pos
    if kind == 5:  # byteVectorKey: 3x uint8 + uint8 frame
        val = tuple(x / 255 for x in u8(4)[:3])
        frame = data[pos - 1]
        return Key(frame, _lerp3(val, bounds)), pos
    if kind == 6:  # 64-bit word: w,z,y,x @14 signed bits, frame @8
        bits = _Bits(data[pos : pos + 8], 8)
        pos += 8
        w = bits.take(14, -1) * 2
        z = bits.take(14, -1) * 2
        y = bits.take(14, -1) * 2
        x = bits.take(14, -1) * 2
        return Key(bits.take(8), (x, y, z, w)), pos
    if kind == 7:  # 32-bit word: w,z,y,x @7 unsigned bits, frame @4
        bits = _Bits(data[pos : pos + 4], 4)
        pos += 4
        w = bits.take(7, 1)
        z = bits.take(7, 1)
        y = bits.take(7, 1)
        x = bits.take(7, 1)
        val = _lerpq((x, y, z, w), bounds)
        return Key(bits.take(4), val), pos
    if kind in (11, 12, 13):  # two components @14 bits + frame @4
        bits = _Bits(data[pos : pos + 4], 4)
        pos += 4
        q = [0.0, 0.0, 0.0, 1.0]
        axis = {11: 0, 12: 1, 13: 2}[kind]
        if bounds is not None:
            q[axis] = bits.take(14, 1)
            q[3] = bits.take(14, 1)
            q = list(_lerpq(tuple(q), bounds))
        else:
            q[3] = bits.take(14) / 0xFFF
            raw = bits.take(14)
            if raw > 0x1FFF:
                raw = -(0x1FFF - raw)
            q[axis] = raw / 0x8FF
        return Key(bits.take(4), tuple(q)), pos
    if kind == 14:  # 3x uint16: 4x @11 bits + frame @4
        raw = struct.unpack_from("<HHH", data, pos)
        pos += 6
        bits = _Bits(b"".join(struct.pack("<H", v) for v in raw), 2)
        x = bits.take(11, 1)
        y = bits.take(11, 1)
        z = bits.take(11, 1)
        w = bits.take(11, 1)
        val = _lerpq((x, y, z, w), bounds)
        return Key(bits.take(4), val), pos
    if kind == 15:
        # 5 bytes: 4x uint8 + 4-bit frame at bit 36 (bits 32..35 unused).
        # ⚠️ AsteriskAmpersand 的 loader 在这里读 9 bit，对 MHW 的 em 系列是错的：
        # 用 9 bit 解出来的四元数每个关键帧跳 20~25°，8 bit 只跳 1~5°，
        # 而且 8 bit 解第一帧的结果与 reference_frame 完全吻合。
        # 这是"整个模型抽搐"的主因。
        bits = _Bits(data[pos : pos + 5], 5)
        pos += 5
        x = bits.take(8, 1)
        y = bits.take(8, 1)
        z = bits.take(8, 1)
        w = bits.take(8, 1)
        bits.take(4)  # 未使用的 4 bit
        val = _lerpq((x, y, z, w), bounds)
        return Key(bits.take(4), val), pos
    raise ValueError(f"unsupported key encoding {kind}")


def decode_keys(path: BonePath) -> list[Key]:
    """Decode a channel buffer. Empty buffers fall back to the reference frame."""
    if not path.buffer:
        ref = path.reference_frame
        if path.is_rotation:
            # reference_frame is stored x,y,z,w
            return [Key(0, tuple(ref[0:4]))]
        return [Key(0, tuple(ref[0:3]))]

    stride = KEY_SIZE.get(path.buffer_type)
    if stride is None or len(path.buffer) % stride:
        raise LMTError(f"键缓冲区长度 {len(path.buffer)} 与编码 {path.buffer_type} 不符")
    keys = []
    cursor = (path.buffer, 0)
    while cursor[1] < len(path.buffer):
        key, pos = _decode_key(cursor, path.buffer_type, path.bounds)
        keys.append(key)
        cursor = (path.buffer, pos)
    return keys


class LMT:
    def __init__(self, data: bytes):
        if len(data) < 16 or data[:4] != LMT_MAGIC:
            raise LMTError(f"LMT 文件头无效（标记 {data[:4]!r}，实际 {len(data)} 字节）")
        self.version, self.entry_count = struct.unpack_from("<hh", data, 4)
        if self.entry_count < 0:
            raise LMTError(f"LMT 动作声明数无效：{self.entry_count}")
        self.table_end = 0x18 + 8 * self.entry_count
        if self.entry_count and self.table_end > len(data):
            read = max(0, (len(data) - 0x18) // 8)
            raise LMTError(f"LMT 动作偏移表截断：声明 {self.entry_count} 项，实读 {read} 项")
        self.motion_offsets = (list(struct.unpack_from(f"<{self.entry_count}Q", data, 0x18))
                               if self.entry_count else [])
        self.data = data
        self._overlap_header = self._detect_overlap()
        self._cache: dict[int, Motion | None] = {}
        self._errors: dict[int, LMTError] = {}

    def _detect_overlap(self):
        # Stock em124 sets 01 and 08 declare one extra slot. Its word is also
        # the first motion header's paths offset because that header is aligned
        # immediately before the declared end of the table.
        start = self.table_end - 8
        if self.entry_count < 2 or self.motion_offsets[0] != start or start % 16 or start + 96 > len(self.data):
            return None
        paths, count, frames, _ = struct.unpack_from("<Qiii", self.data, start)
        if 0 < count <= 4096 and 0 <= frames <= 100000 and start + 96 <= paths <= len(self.data) - count * 48:
            return start
        return None

    def _span(self, offset, size, label, index):
        if offset < self.table_end or size < 0 or offset + size > len(self.data):
            raise LMTError(f"{label}越界（偏移 {offset}，长度 {size}，文件 {len(self.data)} 字节）", index=index)

    def _path_alias(self, offset):
        # Some stock lists point otherwise unused entries into a different
        # motion's complete BonePath table. They are reportable aliases, not clips.
        for other in self.motion_offsets:
            if other == offset or not self.table_end <= other <= len(self.data) - 96:
                continue
            start, count, frames, _ = struct.unpack_from("<Qiii", self.data, other)
            if (0 < count <= 4096 and 0 <= frames <= 100000 and
                    self.table_end <= start <= offset < start + count * 48 <= len(self.data) and
                    (offset - start) % 48 == 0):
                return True
        return False

    def _header(self, index):
        off = self.motion_offsets[index]
        if not off:
            return None
        if self._overlap_header is not None and index == self.entry_count - 1:
            raise LMTError(f"末槽与首动作头重叠，偏移 {off} 指向首动作的骨骼路径表", index=index, kind="path-alias")
        if off != self._overlap_header:
            self._span(off, 96, "动作头", index)
        paths_off, path_count, frame_count, loop_frame = struct.unpack_from("<Qiii", self.data, off)
        if not (0 <= path_count <= 4096 and 0 <= frame_count <= 100000):
            kind = "path-alias" if self._path_alias(off) else "invalid"
            detail = "偏移指向其他动作的骨骼路径表" if kind == "path-alias" else "动作头的路径数或帧数无效"
            raise LMTError(f"{detail}（偏移 {off}）", index=index, kind=kind)
        if path_count:
            self._span(paths_off, path_count * 48, "骨骼路径表", index)
        return paths_off, path_count, frame_count, loop_frame

    def motion(self, index: int) -> Motion | None:
        if type(index) is not int or not 0 <= index < self.entry_count:
            raise LMTError(f"LMT 动作索引 {index} 越界（共 {self.entry_count} 项）")
        if index in self._errors:
            raise self._errors[index]
        if index in self._cache:
            return self._cache[index]
        try:
            self._cache[index] = self._read_motion(index)
        except LMTError as exc:
            self._errors[index] = exc
            raise
        return self._cache[index]

    def _read_motion(self, index):
        header = self._header(index)
        if header is None:
            return None
        paths_off, path_count, frame_count, loop_frame = header
        d = self.data
        paths = []
        for i in range(path_count):
            o = paths_off + i * 48
            btype = d[o]
            usage = d[o + 1]
            jtype = d[o + 2]
            bone_id, weight, bsize, boff = struct.unpack_from("<ifii", d, o + 4)
            ref = struct.unpack_from("<4f", d, o + 24)
            bounds_off = struct.unpack_from("<q", d, o + 40)[0]
            bounds = None
            if bounds_off:
                self._span(bounds_off, 32, f"路径 {i} 的 bounds", index)
                bounds = Bounds(
                    struct.unpack_from("<4f", d, bounds_off),
                    struct.unpack_from("<4f", d, bounds_off + 16),
                )
            if bsize:
                self._span(boff, bsize, f"路径 {i} 的键缓冲区", index)
                stride = KEY_SIZE.get(btype)
                if stride is None or bsize % stride:
                    raise LMTError(f"路径 {i} 的键长度 {bsize} 与编码 {btype} 不符", index=index)
            buf = d[boff : boff + bsize] if bsize else b""
            paths.append(
                BonePath(btype, usage, jtype, bone_id, weight, ref, bounds, buf)
            )

        return Motion(index, frame_count, loop_frame, paths)

    def summary(self) -> list[tuple[int, int, int, int, bool]]:
        """(index, frame_count, loop_frame, path_count, has_paths) per motion."""
        out = []
        for i in range(self.entry_count):
            try:
                header = self._header(i)
            except LMTError:
                out.append((i, 0, 0, 0, True))
                continue
            if header is None:
                out.append((i, 0, 0, 0, False))
                continue
            _, pc, fc, lf = header
            out.append((i, fc, lf, pc, True))
        return out
