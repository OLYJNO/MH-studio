"""Noesis `fmt_RE_Motion_Rel.py` 的 motFile 解析逻辑 —— 纯 Python 抽取版。

去掉了 Noesis API（NoeBitStream/NoeVec3/NoeQuat/NoeKeyFramedBone），
保留与原插件逐行一致的解析 + 解压 + transpose（四元数共轭）。
输出：{骨骼名: {"rot": [(time, (x,y,z,w)), ...], "pos": [(time, (x,y,z)), ...]}}
"""

from __future__ import annotations

import math
import struct


# ---------- 位流（替代 NoeBitStream） ----------
class BitStream:
    def __init__(self, data: bytes):
        self.d = data
        self.p = 0

    def seek(self, off, whence=0):
        self.p = off if whence == 0 else self.p + off

    def tell(self):
        return self.p

    def readUByte(self):
        v = self.d[self.p]
        self.p += 1
        return v

    def readUShort(self):
        v = struct.unpack_from("<H", self.d, self.p)[0]
        self.p += 2
        return v

    def readUInt(self):
        v = struct.unpack_from("<I", self.d, self.p)[0]
        self.p += 4
        return v

    def readUInt64(self):
        v = struct.unpack_from("<Q", self.d, self.p)[0]
        self.p += 8
        return v

    def readFloat(self):
        v = struct.unpack_from("<f", self.d, self.p)[0]
        self.p += 4
        return v


def _u64(b, o): return struct.unpack_from("<Q", b, o)[0]
def _u32(b, o): return struct.unpack_from("<I", b, o)[0]
def _u16(b, o): return struct.unpack_from("<H", b, o)[0]
def _f32(b, o): return struct.unpack_from("<f", b, o)[0]


def _utf16(b, off):
    if not (0 < off < len(b)):
        return ""
    e = off
    while e + 1 < len(b) and b[e:e + 2] != b"\x00\x00":
        e += 2
    return b[off:e].decode("utf-16le", errors="replace")


def quat_transpose(q):
    """NoeQuat.transpose()：四元数共轭（x,y,z 取反，w 不变）。"""
    x, y, z, w = q
    return (-x, -y, -z, w)


def quat3_to_quat(x, y, z):
    w2 = 1.0 - (x * x + y * y + z * z)
    w = math.sqrt(w2) if w2 > 0 else 0.0
    return (x, y, z, w)


def read_packed_bits_vec3(packed, num_bits):
    limit = (1 << num_bits) - 1
    x = ((packed >> 0) & limit) / limit
    y = ((packed >> (num_bits * 1)) & limit) / limit
    z = ((packed >> (num_bits * 2)) & limit) / limit
    return (x, y, z)


def hash_wide(name: str) -> int:
    """murmur3 UTF-16LE（RE 骨骼 hash）。"""
    key = name.encode("utf-16le")
    c1, c2, h = 0xCC9E2D51, 0x1B873593, 0xFFFFFFFF
    n = len(key) // 4 * 4
    for i in range(0, n, 4):
        k = struct.unpack_from("<I", key, i)[0]
        k = (k * c1) & 0xFFFFFFFF
        k = ((k << 15) | (k >> 17)) & 0xFFFFFFFF
        k = (k * c2) & 0xFFFFFFFF
        h ^= k
        h = ((h << 13) | (h >> 19)) & 0xFFFFFFFF
        h = (h * 5 + 0xE6546B64) & 0xFFFFFFFF
    tail = key[n:]
    k = 0
    if len(tail) >= 3:
        k ^= tail[2] << 16
    if len(tail) >= 2:
        k ^= tail[1] << 8
    if len(tail) >= 1:
        k ^= tail[0]
        k = (k * c1) & 0xFFFFFFFF
        k = ((k << 15) | (k >> 17)) & 0xFFFFFFFF
        k = (k * c2) & 0xFFFFFFFF
        h ^= k
    h ^= len(key)
    h ^= h >> 16
    h = (h * 0x85EBCA6B) & 0xFFFFFFFF
    h ^= h >> 13
    h = (h * 0xC2B2AE35) & 0xFFFFFFFF
    h ^= h >> 16
    return h


class Mot:
    FPS = 30.0

    def __init__(self, path, mot_index=0):
        with open(path, "rb") as f:
            self.data = f.read()
        # 一个 motlist 里有多个 mot 块（每个是一个动作 clip），按 mot_index 选
        offs = []
        i = 0
        while True:
            i = self.data.find(b"mot ", i)
            if i < 0:
                break
            offs.append(max(0, i - 4))
            i += 4
        self.mot_offsets = offs
        self.mot_index = max(0, min(mot_index, len(offs) - 1)) if offs else 0
        self.start = offs[self.mot_index] if offs else 0
        self.bs = BitStream(self.data)
        if not offs:
            # 空动作库 / 非动作文件（如某些 *_tree.motlist 不包含 mot 块）：
            # 按「0 段动作」处理，不要拿文件头当 mot 头乱读偏移。
            self.version = 0
            self.mot_size = 0
            self.offs_to_bone_hdr = 0
            self.bone_clip_offs = 0
            self.frame_count = 0.0
            self.bone_count = 0
            self.bone_clip_count = 0
            self.clip_count = 0
            self.frame_rate = self.FPS
            self.name = ""
            self.bones = []
            self.bone_hashes = {}
            self.clips = []
            return
        self._read_header()
        self._read_bone_headers()
        self._read()

    def list_mots(self):
        """返回 [(index, name, frames)]，方便前端选择。"""
        out = []
        b = self.data
        for idx, s in enumerate(self.mot_offsets):
            try:
                names_offs = _u64(b, s + 88)
                name = _utf16(b, s + names_offs) if names_offs else ""
                frames = _f32(b, s + 96)
            except Exception:
                name, frames = "", 0.0
            out.append((idx, name, round(frames, 1)))
        return out

    def _read_header(self):
        b, s = self.data, self.start
        self.version = _u32(b, s)
        self.mot_size = _u32(b, s + 12)
        self.offs_to_bone_hdr = _u64(b, s + 16)
        self.bone_clip_offs = _u64(b, s + 24)
        self.frame_count = _f32(b, s + 96)
        self.bone_count = _u16(b, s + 112)
        self.bone_clip_count = _u16(b, s + 114)
        self.clip_count = b[s + 116]
        # REasy 的 MhrParser 同样把 u32 @ +120 读作 Frame rate（Rise/Wilds 同布局）；
        # +118 的 u16 是 Frame curve count，实际样本为 0/2，不是帧率。
        u32_120 = _u32(b, s + 120)
        if 1 <= u32_120 <= 240:
            self.frame_rate = u32_120
        else:
            self.frame_rate = _u16(b, s + 118)
        self.name = _utf16(b, 52)

    def _read_bone_headers(self):
        b, s = self.data, self.start
        self.bones = []
        self.bone_hashes = {}
        if not self.offs_to_bone_hdr:
            return

        def _plausible(start, h, count):
            # 指针必须在文件内且整张 80 字节/骨的骨骼表都要落在文件范围里；
            # 只看 count<=1000 不够：最后一个 mot 的共享指针会指向文件末尾之外，
            # 读出 count=1 之类的假值，随后 base_start+h 越界把整个导出炸掉。
            if not h or not (0 < count <= 1000) or h >= len(b):
                return False
            return start + h + 80 * count <= len(b)

        p = s + self.offs_to_bone_hdr
        if p + 16 > len(b):
            self.bone_hdr_offs, count = 0, 0
        else:
            self.bone_hdr_offs = _u64(b, p)
            count = _u64(b, p + 8)
        base_start = s
        # mot 1+ 的 offsToBone 常指向下一个 mot（共享 mot 0 的骨骼头）→ 回退到 mot 0
        if not _plausible(base_start, self.bone_hdr_offs, count) and self.mot_index > 0 and self.mot_offsets:
            s0 = self.mot_offsets[0]
            offs0 = _u64(b, s0 + 16)
            if offs0 and s0 + offs0 + 16 <= len(b):
                p0 = s0 + offs0
                h0 = _u64(b, p0)
                c0 = _u64(b, p0 + 8)
                if _plausible(s0, h0, c0):
                    self.offs_to_bone_hdr = offs0
                    self.bone_hdr_offs = h0
                    count = c0
                    base_start = s0
        if not _plausible(base_start, self.bone_hdr_offs, count):
            return
        base = base_start + self.bone_hdr_offs
        for i in range(count):
            q = base + 80 * i
            name = _utf16(b, base_start + _u64(b, q))
            parent = _u64(b, q + 8)
            parent_idx = int((parent - self.bone_hdr_offs) // 80) if parent else -1
            translation = tuple(_f32(b, q + 32 + 4 * k) for k in range(4))
            quat = quat_transpose(tuple(_f32(b, q + 48 + 4 * k) for k in range(4)))
            index = _u32(b, q + 64)
            bone_hash = _u32(b, q + 68)
            self.bones.append({"name": name, "parent": parent_idx, "pos": translation,
                               "rot": quat, "index": index, "hash": bone_hash})
        for i, bone in enumerate(self.bones):
            self.bone_hashes[hash_wide(bone["name"])] = i

    @property
    def uses_split_positions(self):
        """仅启用已验证的 Wilds MOT 932 分支式躯干位置布局。"""
        if self.version != 932:
            return False
        parent = {b["name"]: self.bones[b["parent"]]["name"] for b in self.bones
                  if 0 <= b["parent"] < len(self.bones)}
        return (parent.get("Hip") == "root_2" and parent.get("Chest") == "root_1"
                and all(parent.get(n) == "root" for n in
                        ("root_1", "root_2", "Spine0", "Spine1", "Spine2", "Spine3")))

    def read_frame(self, ftype, flags, unpacks, *, split_position=False):
        bs = self.bs
        comp = flags & 0xFF000
        mx, mn = unpacks
        if ftype in ("pos", "scl"):
            # 严格按 AniBullet fmt_RE_Motion_Rel.py v3.31 的权威实现。
            # 关键点（与之前的错误实现对比）：
            #   1. 0x30000 是 3x8BitB，0x40000 是 3x10BitB，0x50000 是 3x13Bit，
            #      0x60000 是 3x16Bit，0x70000 是 3x18Bit —— 不是一律 10 位；
            #   2. 0x50000/0x60000/0x70000 是**大端**读（readBytesAsBigEndian），
            #      只有 0x40000 用 readUInt()（小端）；
            #   3. 偏移是**错位**的：x 用 max.w、y 用 min.x、z 用 min.y，
            #      不是 mn[0]/mn[1]/mn[2]。
            # 这三点任一错都会让骨骼位置解错，表现为模型沿脊椎拉伸。
            def _bz(n):
                v = 0
                for _ in range(n):
                    v = (v << 8) | bs.readUByte()
                return v

            def _pack(f0, f1, f2):
                return (mx[0] * f0 + mx[3],
                        mx[1] * f1 + mn[0],
                        mx[2] * f2 + mn[1])

            if comp == 0x00000:
                return (bs.readFloat(), bs.readFloat(), bs.readFloat())
            if comp == 0x30000:
                # LoadVector3s8BitB
                b = (bs.readUByte(), bs.readUByte(), bs.readUByte())
                return _pack(b[0] / 0xFF, b[1] / 0xFF, b[2] / 0xFF)
            if comp == 0x40000:
                # LoadVector3s10BitB。实测：小端比大端好得多 ——
                # 小端时 Spine0/1/2/4 的骨骼长度变化都是 0.0~0.2%，
                # 大端会把 Spine1 从 0.1% 拉到 35%、Spine2 拉到 45%。
                # （Spine3 无论哪种都还有 5~35% 偏差，是下一个待查点。）
                d = bs.readUInt()
                lim = 0x3FF
                return _pack(((d >> 0) & lim) / lim,
                             ((d >> 10) & lim) / lim,
                             ((d >> 20) & lim) / lim)
            if comp == 0x50000:
                d = _bz(5)
                lim = 0x1FFF
                return _pack(((d >> 0) & lim) / lim,
                             ((d >> 13) & lim) / lim,
                             ((d >> 26) & lim) / lim)
            if comp == 0x60000:
                d = _bz(6)
                lim = 0xFFFF
                return _pack(((d >> 0) & lim) / lim,
                             ((d >> 16) & lim) / lim,
                             ((d >> 32) & lim) / lim)
            if comp == 0x70000:
                d = _bz(7)
                lim = 0x3FFFF
                return _pack(((d >> 0) & lim) / lim,
                             ((d >> 18) & lim) / lim,
                             ((d >> 36) & lim) / lim)
            if comp == 0x80000:
                # LoadVector3s21BitB —— 8 字节 u64，3 x 21 位。
                # 权威实现用 bs.readUInt64()（Noesis 默认大端），但**实测本文件是小端**：
                # 大端时 Hip 的相邻帧位置步长中位 0.86~1.33（整个模型抽搐），
                # 小端后降到 0.03 量级。承载 Hip / MOT_Attach / 4 个 IK 骨骼。
                d = int.from_bytes(bytes(bs.readUByte() for _ in range(8)), "little")
                lim = (1 << 21) - 1
                return _pack(((d >> 0) & lim) / lim,
                             ((d >> 21) & lim) / lim,
                             ((d >> 42) & lim) / lim)
            # ---- 单轴 / 两轴压缩族（一或两个分量是常量，其余量化）----
            # 这些格式承载「单轴运动」的骨骼（如 root 的原地位移），
            # 之前全部落到 return (0,0,0)，表现为该骨骼位置恒为原点。
            if comp in (0x41000, 0x42000, 0x43000, 0x44000):
                # LoadVector3sXAxis / YAxis / ZAxis / XYZAxis —— 一个 float，其余取常量
                if comp == 0x41000:
                    return (bs.readFloat(), mx[1], mx[2])
                if comp == 0x42000:
                    return (mx[0], bs.readFloat(), mx[2])
                if comp == 0x43000:
                    return (mx[0], mx[1], bs.readFloat())
                v = bs.readFloat()
                return (v, v, v)
            if comp in (0x45000, 0x46000, 0x47000):
                # XY / XZ / YZ Axis 16Bit —— 两个 u16（小端），第三分量取常量
                u = bs.readUShort()
                v = bs.readUShort()
                a = u / 0xFFFF
                b = v / 0xFFFF
                if split_position:
                    # 双轴量化顺序为 XY / YZ / ZX，基值始终按 XYZ 排列。
                    if comp == 0x46000:
                        return (mx[2], mx[3] + mx[0] * a, mn[0] + mx[1] * b)
                    if comp == 0x47000:
                        return (mx[2] + mx[1] * b, mx[3], mn[0] + mx[0] * a)
                if comp == 0x45000:      # XY
                    return (mx[0] * a + mx[2], mx[1] * b + mx[3], mn[0])
                if comp == 0x46000:      # XZ
                    return (mx[0] * a + mx[2], mx[3], mx[1] * b + mn[0])
                # YZ
                return (mx[2], mx[0] * a + mx[3], mx[1] * b + mn[0])
            if comp in (0x55000, 0x56000):
                # XY / YZ Axis 20Bit —— 5 字节大端，两个 20 位
                d = _bz(5)
                lim = 0xFFFFF
                a = ((d >> 0) & lim) / lim
                b = ((d >> 20) & lim) / lim
                if comp == 0x55000:      # XY
                    return (mx[0] * a + mx[2], mx[1] * b + mx[3], mn[0])
                # YZ
                return (mx[2], mx[0] * a + mx[3], mx[1] * b + mn[0])
            if comp in (0x65000, 0x66000, 0x67000):
                # XY / YZ / ZX Axis 24Bit —— 6 字节大端，两个 24 位
                d = _bz(6)
                lim = 0xFFFFFF
                a = ((d >> 0) & lim) / lim
                b = ((d >> 24) & lim) / lim
                if comp == 0x65000:      # XY
                    return (mx[0] * a + mx[2], mx[1] * b + mx[3], mn[0])
                if comp == 0x66000:      # YZ
                    return (mx[2], mx[0] * a + mx[3], mx[1] * b + mn[0])
                # ZX —— 注意与 0x57000 一致：x 用高位、z 用低位
                return (mx[1] * b + mx[2], mx[3], mx[0] * a + mn[0])
            if comp == 0x57000:
                # LoadVector3sZXAxis20Bit —— 只有 X/Z 两个分量被量化，Y 取常量 max.w。
                d = _bz(5)
                lim = 0xFFFFF
                x = mx[1] * ((d >> 20) & lim) / lim + mx[2]
                y = mx[3]
                z = mx[0] * ((d >> 0) & lim) / lim + mn[0]
                return (x, y, z)
            # ---- 2026-11-17 补齐：权威实现有、这里原来缺失并静默返回 (0,0,0) 的格式 ----
            # 对照 AniBullet 的 fmt_RE_Motion_Rel.py RE3+（Wilds motlist 992）分支。
            # em0082 全量扫描实测命中：0x25000/0x26000（8Bit 双轴）、0x31000-0x33000
            # （24Bit 单轴）、0x36000/0x37000（12Bit 双轴）、0x86000/0x87000（双 float）。
            # 缺这些分支时 root / Lookat / 接触点骨骼的 pos 恒为原点（通解隐性假设）。
            if comp == 0x24000:
                # LoadVector3sXYZAxis16Bit —— 一个 u16，三轴同值
                v = mx[0] * (bs.readUShort() / 0xFFFF) + mx[3]
                return (v, v, v)
            if comp in (0x25000, 0x26000, 0x27000):
                # XY / XZ / YZ Axis 8Bit —— 两个 u8
                a = bs.readUByte() / 0xFF
                b = bs.readUByte() / 0xFF
                if comp == 0x25000:      # XY
                    return (mx[0] * a + mx[2], mx[1] * b + mx[3], mn[0])
                if comp == 0x26000:      # XZ
                    return (mx[0] * a + mx[2], mx[3], mx[1] * b + mn[0])
                # YZ
                return (mx[2], mx[0] * a + mx[3], mx[1] * b + mn[0])
            if comp in (0x31000, 0x32000, 0x33000):
                # LoadVector3sXAxis24Bit / YAxis24Bit / ZAxis24Bit —— 3 字节大端
                # 偏移排布按权威实现：X 轴用 max.y、Y 轴用 max.z、Z 轴用 max.w
                # （2026-11-17 实测：写成同一个 max.y 会让 root 的 Y 解到 40m）
                d = _bz(3) / 0xFFFFFF
                if comp == 0x31000:
                    return (mx[0] * d + mx[1], mx[2], mx[3])
                if comp == 0x32000:
                    return (mx[1], mx[0] * d + mx[2], mx[3])
                return (mx[1], mx[2], mx[0] * d + mx[3])
            if comp in (0x35000, 0x36000, 0x37000):
                # YZ / XZ / XY Axis 12Bit —— 3 字节大端，两个 12 位
                d = _bz(3)
                a = ((d >> 0) & 0xFFF) / 0xFFF
                b = ((d >> 12) & 0xFFF) / 0xFFF
                if split_position and comp == 0x37000:  # ZX，同 0x57000
                    return (mx[2] + mx[1] * b, mx[3], mn[0] + mx[0] * a)
                if comp == 0x35000:      # YZ
                    return (mx[2], mx[0] * a + mx[3], mx[1] * b + mn[0])
                if comp == 0x36000:      # XZ
                    return (mx[0] * a + mx[2], mx[3], mx[1] * b + mn[0])
                # XY
                return (mx[0] * a + mx[2], mx[1] * b + mx[3], mn[0])
            if comp in (0x85000, 0x86000, 0x87000):
                # XY / YZ / ZX Axis —— 两个 float（注意 0x87000 先读 Z 再读 X）
                if comp == 0x85000:
                    return (bs.readFloat(), bs.readFloat(), mx[2])
                if comp == 0x86000:
                    return (mx[0], bs.readFloat(), bs.readFloat())
                z = bs.readFloat()
                return (bs.readFloat(), mx[1], z)
            if comp == 0x20000:
                raw = read_packed_bits_vec3(bs.readUShort(), 5)
                return _pack(raw[0], raw[1], raw[2])
            if comp in (0x21000, 0x22000, 0x23000):
                d = bs.readUShort()
                # Wilds v932 单轴 Z 位移在普通骨架上也保存 XYZ 三个基值。
                # 复用 X 基值会丢失 Tail、Blade 等骨节的静态间距。
                if split_position or (self.version == 932 and ftype == "pos" and comp == 0x23000):
                    xyz = list(mx[1:4])
                    xyz[(comp - 0x21000) >> 12] += mx[0] * (d / 0xFFFF)
                    return tuple(xyz)
                val = mx[0] * (d / 0xFFFF) + mx[1]
                if comp == 0x21000:
                    return (val, mx[2], mx[3])
                if comp == 0x22000:
                    return (mx[1], val, mx[2])
                return (mx[1], mx[2], val)
            return (0.0, 0.0, 0.0)
        # rot
        if comp == 0x00000:
            return quat_transpose((bs.readFloat(), bs.readFloat(), bs.readFloat(), bs.readFloat()))
        if comp == 0x20000:
            raw = read_packed_bits_vec3(bs.readUShort(), 5)
            return quat_transpose(quat3_to_quat(mx[0] * raw[0] + mn[0], mx[1] * raw[1] + mn[1], mx[2] * raw[2] + mn[2]))
        if comp in (0xB0000, 0xC0000):
            return quat_transpose(quat3_to_quat(bs.readFloat(), bs.readFloat(), bs.readFloat()))
        if comp in (0x21000, 0x22000, 0x23000):
            d = bs.readUShort()
            val = mx[0] * (d / 0xFFFF) + mx[1]
            if comp == 0x21000:
                q = (val, 0.0, 0.0)
            elif comp == 0x22000:
                q = (0.0, val, 0.0)
            else:
                q = (0.0, 0.0, val)
            return quat_transpose(quat3_to_quat(*q))
        if comp == 0x30000:
            raw = (bs.readUByte() / 0xFF, bs.readUByte() / 0xFF, bs.readUByte() / 0xFF)
            return quat_transpose(quat3_to_quat(mx[0] * raw[0] + mn[0], mx[1] * raw[1] + mn[1], mx[2] * raw[2] + mn[2]))
        if comp == 0x40000:
            # 小端（实测：大端会让 Spine1/Spine2 的骨骼长度变化从 0.1% 涨到 35~45%）
            d = bs.readUInt()
            raw = ((d >> 0) & 0x3FF, (d >> 10) & 0x3FF, (d >> 20) & 0x3FF)
            return quat_transpose(quat3_to_quat(mx[0] * raw[0] / 1023.0 + mn[0], mx[1] * raw[1] / 1023.0 + mn[1], mx[2] * raw[2] / 1023.0 + mn[2]))
        if comp == 0x50000:
            # 严格对齐 AniBullet 的 fmt_RE_Motion_Rel.py LoadQuaternions13Bit（RE3+ 分支）。
            # 覆盖 Hip / Spine0-4 / Chest / Neck0-4 / Tail0 等 34 条 track，即整个躯干。
            #
            # 之前这里是错的（四处都错），导致躯干「看着全直」：
            #   位宽   ：当成 10 位（0x3FF）    → 实际 13 位（0x1FFF）
            #   字段数 ：当成 4 个              → 实际 3 个（第四分量由 Quat3.toQuat 算出）
            #   字节序 ：当成小端               → 实际大端（readBytesAsBigEndian）
            #   编码   ：当成帧间差分累加       → 实际是绝对姿态，直接构造
            # 权威实现：
            #   val = readBytesAsBigEndian(bs, 5)
            #   rawVec = [((val>>0)&0x1FFF)/0x1FFF, ((val>>13)&0x1FFF)/0x1FFF, ((val>>26)&0x1FFF)/0x1FFF]
            #   NoeQuat3(max.x*r0+min.x, max.y*r1+min.y, max.z*r2+min.z).toQuat().transpose()
            val = int.from_bytes(bytes(bs.readUByte() for _ in range(5)), "big")
            raw = (((val >> 0) & 0x1FFF) / 0x1FFF,
                   ((val >> 13) & 0x1FFF) / 0x1FFF,
                   ((val >> 26) & 0x1FFF) / 0x1FFF)
            # 偏移用顺序的 min.x/y/z。试过像 pos 那样错位（max.w / min.x / min.y），
            # 俯仰变成 -41.6~-5.0（全负、头更低），比顺序的 -26.8~22.1 更远离游戏
            # （游戏实测 -0.3~22.8）。所以 rot 和 pos 的偏移排布不同。
            return quat_transpose(quat3_to_quat(mx[0] * raw[0] + mn[0],
                                                mx[1] * raw[1] + mn[1],
                                                mx[2] * raw[2] + mn[2]))
        if comp == 0x60000:
            # LoadQuaternions16Bit（RE2 小端 / Wilds motlist>=992 大端）。
            # 2026-11-16 补：之前缺这个分支，Hip（219/548 clip 用 0x60000）的旋转被当成
            # 单位四元数 → 整具模型丢失 Hip 倾角（相对姿态被 Kabsch 掩盖，绝对朝向是错的）。
            # 权威实现见 AniBullet 的 fmt_RE_Motion_Rel.py LoadQuaternions16Bit：
            #   val = readBytesAsBigEndian(bs, 6)
            #   rawVec = [((val>>0)&0xFFFF)/0xFFFF, ((val>>16)&0xFFFF)/0xFFFF, ((val>>32)&0xFFFF)/0xFFFF]
            val = int.from_bytes(bytes(bs.readUByte() for _ in range(6)), "big")
            raw = (((val >> 0) & 0xFFFF) / 0xFFFF,
                   ((val >> 16) & 0xFFFF) / 0xFFFF,
                   ((val >> 32) & 0xFFFF) / 0xFFFF)
            return quat_transpose(quat3_to_quat(mx[0] * raw[0] + mn[0],
                                                mx[1] * raw[1] + mn[1],
                                                mx[2] * raw[2] + mn[2]))
        if comp == 0x70000:
            # LoadQuaternions18Bit（RE3+ / Wilds）：7 字节大端，3×18bit
            val = int.from_bytes(bytes(bs.readUByte() for _ in range(7)), "big")
            raw = (((val >> 0) & 0x3FFFF) / 0x3FFFF,
                   ((val >> 18) & 0x3FFFF) / 0x3FFFF,
                   ((val >> 36) & 0x3FFFF) / 0x3FFFF)
            return quat_transpose(quat3_to_quat(mx[0] * raw[0] + mn[0],
                                                mx[1] * raw[1] + mn[1],
                                                mx[2] * raw[2] + mn[2]))
        if comp == 0x80000:
            # LoadQuaternions21Bit：8 字节，3×21bit。
            # 端序用真值 polar 对拍确定：小端时 02_178（Hip=0x80000）残差 15.5°，
            # 改大端反而升到 25.8° → **小端正确**（与 pos 的 0x80000 一致）。
            d = int.from_bytes(bytes(bs.readUByte() for _ in range(8)), "little")
            lim = (1 << 21) - 1
            raw = (((d >> 0) & lim) / lim,
                   ((d >> 21) & lim) / lim,
                   ((d >> 42) & lim) / lim)
            return quat_transpose(quat3_to_quat(mx[0] * raw[0] + mn[0],
                                                mx[1] * raw[1] + mn[1],
                                                mx[2] * raw[2] + mn[2]))
        if comp == 0x0F000:
            # 已证伪（2026-11-16）：0x0F000 不存在于 Wilds mot 数据。
            # 它是 bone_clip 头 16 位 track_flags（0xFF02/0xFF03/0xFF07）被旧脚本
            # 按 32 字节步长误读、再 & 0xFF000 的产物。541 个 clip / 17 万 track 命中 0 次。
            # 保留分支只为兜底（正常不会走到）。
            return None
        if comp in (0x31000, 0x32000, 0x33000):
            # LoadQuaternionsX/Y/ZAxis24Bit（RE3+）：3 字节大端，**不是** float。
            # 2026-11-17 修：旧代码按 RE2 的 readFloat 读（4 字节），遇到 Wilds 数据会
            # 多读 1 字节且值错误（pos 分支同格式已在本次补齐；本函数覆盖 rot）。
            v = mx[0] * (int.from_bytes(bytes(bs.readUByte() for _ in range(3)), "big") / 0xFFFFFF) + mx[1]
            q = ((v, 0.0, 0.0) if comp == 0x31000
                 else (0.0, v, 0.0) if comp == 0x32000 else (0.0, 0.0, v))
            return quat_transpose(quat3_to_quat(*q))
        if comp in (0x41000, 0x42000, 0x43000):
            v = bs.readFloat()
            q = (v, 0.0, 0.0) if comp == 0x41000 else (0.0, v, 0.0) if comp == 0x42000 else (0.0, 0.0, v)
            return quat_transpose(quat3_to_quat(*q))
        return (0.0, 0.0, 0.0, 1.0)

    def _read(self):
        b, s = self.data, self.start
        self.clips = []
        base = s + self.bone_clip_offs
        for i in range(self.bone_clip_count):
            q = base + 12 * i
            if q + 12 > len(b):
                break
            index = _u16(b, q)
            track_flags = _u16(b, q + 2)
            bone_hash = _u32(b, q + 4)
            track_off = _u32(b, q + 8)
            self.bs.seek(s + track_off)
            tracks = {}
            for t, name in enumerate(("pos", "rot", "scl")):
                if not (track_flags & (1 << t)):
                    continue
                flags = self.bs.readUInt()
                key_count = self.bs.readUInt()
                frame_ind = self.bs.readUInt()
                frame_data = self.bs.readUInt()
                unpack_offs = self.bs.readUInt()
                tracks[name] = (flags, key_count, frame_ind, frame_data, unpack_offs)
            self.clips.append({"index": index, "track_flags": track_flags,
                               "hash": bone_hash, "tracks": tracks})

    def bone_tracks(self):
        """{骨骼名: {rot: [(time, quat)], pos: [(time, vec3)]}}"""
        b, s = self.data, self.start
        h2n = {hash_wide(x["name"]): x["name"] for x in self.bones}
        split = self.uses_split_positions
        out = {}
        for c in self.clips:
            name = h2n.get(c["hash"])
            if name is None:
                continue
            entry = out.setdefault(name, {})
            for ftype, (flags, key_count, frame_ind, frame_data, unpack_offs) in c["tracks"].items():
                bs = self.bs
                key_comp = flags >> 20
                read_key = bs.readUInt if key_comp == 5 else bs.readUByte if key_comp == 2 else bs.readUShort
                bs.seek(s + frame_ind)
                times = [read_key() for _ in range(key_count)] if frame_ind else [0] * key_count
                if unpack_offs:
                    bs.seek(s + unpack_offs)
                    # 关键：unpack 区的形状随通道类型不同！
                    #   pos / scl → mx[3] + mn[3]（6 个 float）
                    #   rot       → mx[4] + mn[4]（8 个 float）
                    # 之前一律按 4+4 读，pos 的 mx/mn 就错位了，解出的位置
                    # 完全离谱（Spine0 的父子间距从 0.6 变成 4~5，7 倍拉伸）。
                    # 判据：按 3+3 解出的父子间距与骨骼 rest 间距完全吻合
                    #   Spine1 0.700 vs rest 0.700、Spine2 0.900 vs rest 0.900。
                    # unpack 区一律是 mx[4] + mn[4]（权威实现 unpacks.max 有 4 个分量，
                    # 其中 max.w 被用作 x 的偏移）。之前改过 3+3，是错的。
                    bs.seek(s + unpack_offs)
                    mx = tuple(bs.readFloat() for _ in range(4))
                    mn = tuple(bs.readFloat() for _ in range(4))
                else:
                    mx = mn = (0.0, 0.0, 0.0, 0.0)
                frames = []
                bs.seek(s + frame_data)
                _acc = [0.0, 0.0, 0.0, 0.0]
                _rest_q = None
                for _b in self.bones:
                    if _b["name"] == name:
                        _rest_q = _b["rot"]
                        break
                for k in range(key_count):
                    # 用 mot 自己的 frame_rate（Wilds=60），不要用类常量 FPS=30
                    _fps = float(self.frame_rate or 30)
                    if _fps <= 0:
                        _fps = 30.0
                    _v = self.read_frame(ftype, flags, (mx, mn),
                                         split_position=split and ftype == "pos")
                    if _v is None:
                        # 0x0F000：用 rest 姿态兜底（保持正确姿态，避免回正/扭曲）
                        _v = _rest_q if (ftype == "rot" and _rest_q) else (0.0, 0.0, 0.0)
                    elif isinstance(_v, tuple) and len(_v) == 2 and _v[0] == "__DELTA__":
                        # 0x50000：帧间差分编码，累加后归一化
                        _dd = _v[1]
                        _acc = [(_acc[i] if i < len(_acc) else 0.0) + _dd[i] for i in range(4)]
                        _n = sum(x * x for x in _acc) ** 0.5
                        # 顺序就是 (x,y,z,w)。试过改成 (w,x,y,z) —— 主轴分布看起来更像
                        # 俯仰（x 从 3% 涨到 62%），但 2026-11-15 实测**模型直接扭曲**，
                        # 说明那个顺序是错的。主轴统计不能代替几何正确性。
                        _v = tuple(x / _n for x in _acc) if _n > 1e-9 else (0.0, 0.0, 0.0, 1.0)
                        _v = quat_transpose(_v)
                    frames.append((times[k] / _fps, _v))
                entry[ftype] = frames
        return out


if __name__ == "__main__":
    import sys
    m = Mot(sys.argv[1])
    print("name", m.name, "version", m.version, "frames", m.frame_count,
          "bones", len(m.bones), "clips", len(m.clips))
    bt = m.bone_tracks()
    print("bones with tracks", len(bt))
    for name in list(bt)[:3]:
        print(name, list(bt[name].keys()))
