#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
pakx.py —— Wilds (KPKA) pak 解包器

为什么另写一个：ree-pak-cli 依赖 MHWs.list 做哈希→路径反查，而泡狐（ch90/082）
是后续更新加入的，所有 list 版本都没有它的映射，只能输出 _Unknown。

本工具反其道而行：**从路径正算哈希**，在 TOC 里直接定位条目，完全不需要 list。

算法来源：RE-Asset-Library（NSA Cloud / Ekey）
  modules/pak/file_re_pak.py           —— pak 头 / TOC 结构
  modules/encryption/re_pak_encryption.py —— TOC 与资源解密
  modules/hashing/mmh3/pymmh3.py       —— murmur3 哈希

pak 格式（version 4）：
  header 16 字节：magic u32(1095454795) | major u8 | minor u8 | feature u16 |
                  entryCount u32 | fingerprint u32
  feature 位：bit2 = RE9 未知数据, bit3 = TOC 加密, bit4 = 未知表, bit5 = 重映射表
  entry 48 字节（<IIQQQQQ）：
      hashNameLower u32 | hashNameUpper u32 | offset u64 |
      compressedSize u64 | decompressedSize u64 | attributes u32 | checksum u32
  attributes：低 4 位 = 压缩类型（0 无 / 1 deflate / 2 zstd）
              bit16-23 = 加密类型（>0 表示 RSA 资源加密）
              bit24-31 = 是否走重映射表

路径哈希 = (murmur3(utf16le(path.lower())) << 32) | murmur3(utf16le(path.upper()))
两条哈希都不带符号位。

⚠ 两个大小字段的坑（2026-11-14 实测）：
  compressedSize   = pak 里实际存储的字节数（贴图是 GDeflate 压缩流）
  decompressedSize = 解压后的真实大小（tex 头里 mip 表声明的布局）
  对 `.tex` 而言两者能差 2~17 倍，**存储大小才是文件长度**。
  之前误以为 tex 被截断，就是因为把 decompressedSize 当成了应有长度；
  实测盘上文件与 pak 内字节 SHA 完全一致。贴图要经 Tex Chopper 解压后才能当 BC1 读。

用法：
  python pakx.py probe  <pak 或游戏目录>           打印头部与 TOC 概况
  python pakx.py find   <路径> [--game-dir]       在全部 pak 中查这个资源
  python pakx.py extract <路径> <输出目录>         提取（自动解密+解压）
  python pakx.py pull   <路径片段> <输出目录>      模糊匹配路径片段后提取
"""

import argparse
import json
import os
import re
import struct
import sys
import tempfile
import time
from pathlib import Path

try:
    import zstandard
except ImportError:
    zstandard = None

# Python 3.14+ 自带 compression.zstd，无需额外安装。
try:
    from compression import zstd as _pyzstd
except ImportError:
    _pyzstd = None


# ── 常量 ────────────────────────────────────────────────────────────────

PAK_MAGIC = 1095454795
HDR_STRUCT = struct.Struct("<IBBHII")       # 16 字节
VER2_ENTRY = struct.Struct("<QQII")         # 24 字节
VER4_ENTRY = struct.Struct("<IIQQQQQ")      # 48 字节

COMP_NONE, COMP_DEFLATE, COMP_ZSTD = 0, 1, 2

# 资源（单文件）RSA 参数
RES_MODULUS = 1568686865054570187863272147082498742496103300192247296268169267816005687059
RES_EXPONENT = 509867534609654097950522059535285117929468839027994234503264598402576925376

# pak（TOC / 密钥）RSA 参数
PAK_MODULUS = int(
    "1596988129880502189318582399430492623419233793804970496079630990603507497968415192544965"
    "5275524824732934147870737711512550176253171875978378238357080980340250653145797545795201"
    "2594520782163709189669755418441371452643663587642874518466328131049057000622627886084167"
    "490189664122550047644173530214666260708854653"
)
PAK_EXPONENT = 65537

GAME_DIR = os.environ.get("MH_STUDIO_WILDS_GAME_DIR", "")


# ── murmur3（无符号版，和 pymmh3.hashUTF16 等价） ────────────────────────

def _fmix(h):
    h ^= h >> 16
    h = (h * 0x85EBCA6B) & 0xFFFFFFFF
    h ^= h >> 13
    h = (h * 0xC2B2AE35) & 0xFFFFFFFF
    h ^= h >> 16
    return h


def murmur3_utf16(key, seed=0xFFFFFFFF):
    """murmur3_x86_32 over UTF-16LE bytes, 返回无符号 32 位。"""
    data = key.encode("utf-16-le")
    length = len(data)
    nblocks = length // 4
    h1 = seed
    c1, c2 = 0xCC9E2D51, 0x1B873593

    for off in range(0, nblocks * 4, 4):
        k1 = data[off] | (data[off + 1] << 8) | (data[off + 2] << 16) | (data[off + 3] << 24)
        k1 = (k1 * c1) & 0xFFFFFFFF
        k1 = ((k1 << 15) | (k1 >> 17)) & 0xFFFFFFFF
        k1 = (k1 * c2) & 0xFFFFFFFF
        h1 ^= k1
        h1 = ((h1 << 13) | (h1 >> 19)) & 0xFFFFFFFF
        h1 = (h1 * 5 + 0xE6546B64) & 0xFFFFFFFF

    tail = nblocks * 4
    k1 = 0
    tail_size = length & 3
    if tail_size >= 3:
        k1 ^= data[tail + 2] << 16
    if tail_size >= 2:
        k1 ^= data[tail + 1] << 8
    if tail_size >= 1:
        k1 ^= data[tail]
    if tail_size > 0:
        k1 = (k1 * c1) & 0xFFFFFFFF
        k1 = ((k1 << 15) | (k1 >> 17)) & 0xFFFFFFFF
        k1 = (k1 * c2) & 0xFFFFFFFF
        h1 ^= k1

    return _fmix(h1 ^ length) & 0xFFFFFFFF


def path_to_hash(path):
    """资源路径 → 64 位查找键。路径统一成 / 分隔。"""
    p = path.replace("\\", "/")
    return (murmur3_utf16(p.lower()) << 32) | murmur3_utf16(p.upper())


# ── 解密 ────────────────────────────────────────────────────────────────

def decrypt_toc(toc_data, encrypted_key):
    """TOC 解密：RSA 解出 32 字节密钥流，再逐字节异或。"""
    key_int = pow(int.from_bytes(encrypted_key, "little"), PAK_EXPONENT, PAK_MODULUS)
    key = bytearray(key_int.to_bytes((key_int.bit_length() + 7) // 8, "little"))
    key.append(0)

    out = bytearray(toc_data)
    n = len(out)
    for i in range(n):
        out[i] ^= ((i + key[i % 32] * key[i % 29]) % 256)
    return bytes(out)


def decrypt_resource(buffer):
    """单文件资源解密：每 128 字节块（64 键 + 64 数据）解出 8 字节。"""
    if len(buffer) < 8:
        raise ValueError("加密资源头截断")
    size = int.from_bytes(buffer[0:8], "little")
    if size <= 0 or size > 512 * 1024 * 1024:
        raise ValueError("加密资源声明长度无效")

    block_count = (len(buffer) - 8) // 128
    if block_count < (size + 7) // 8:
        raise ValueError("加密资源块截断")
    out = bytearray(size + 1)
    offset = 0
    pos = 8
    for _ in range(block_count):
        key = int.from_bytes(buffer[pos:pos + 64], "little")
        data = int.from_bytes(buffer[pos + 64:pos + 128], "little")
        pos += 128
        mod = pow(key, RES_EXPONENT, RES_MODULUS)
        if mod == 0:
            raise ValueError("加密资源块无效")
        result = data // mod
        blk = result.to_bytes((result.bit_length() + 7) // 8, "little")
        end = min(offset + len(blk), size)
        out[offset:end] = blk[:end - offset]
        offset += 8
        if offset >= size:
            break
    return bytes(out[:size])


# ── pak 读取 ────────────────────────────────────────────────────────────

class PakEntry:
    __slots__ = ("hash_lower", "hash_upper", "offset", "comp_size", "decomp_size",
                 "attributes", "checksum", "compression", "encryption", "remap")

    def __init__(self, hash_lower, hash_upper, offset, comp_size, decomp_size,
                 attributes, checksum):
        self.hash_lower = hash_lower
        self.hash_upper = hash_upper
        self.offset = offset
        self.comp_size = comp_size
        self.decomp_size = decomp_size
        self.attributes = attributes
        self.checksum = checksum
        self.compression = attributes & 0xF
        self.encryption = (attributes & 0x00FF0000) >> 16
        self.remap = (attributes >> 24) & 0xFF

    @property
    def key(self):
        return (self.hash_lower << 32) | self.hash_upper


class PakFile:
    def __init__(self, path):
        self.path = path
        self.magic = 0
        self.major = 0
        self.minor = 0
        self.feature = 0
        self.entry_count = 0
        self.fingerprint = 0
        self.toc_encrypted = False
        self.entries = []

    def read_header(self, f):
        buf = f.read(HDR_STRUCT.size)
        if len(buf) < HDR_STRUCT.size:
            raise ValueError("文件太短，不是 pak")
        self.magic, self.major, self.minor, self.feature, self.entry_count, self.fingerprint = \
            HDR_STRUCT.unpack(buf)
        if self.magic != PAK_MAGIC:
            raise ValueError(f"magic 不符：{self.magic}")
        self.toc_encrypted = bool((self.feature >> 3) & 1)

    def read_toc(self, f):
        use_unkn_table = bool((self.feature >> 4) & 1)
        use_re9 = bool((self.feature >> 2) & 1)
        use_remap = bool((self.feature >> 5) & 1)
        entry_struct = VER2_ENTRY if self.major == 2 else VER4_ENTRY
        entry_size = entry_struct.size

        toc_start = f.tell()                       # 正常是 16
        toc_size = entry_size * self.entry_count
        end = f.seek(0, os.SEEK_END)
        if toc_size > end - toc_start or toc_size > 128 * 1024**2:
            raise ValueError("pak TOC 长度超出文件或索引上限")
        f.seek(toc_start)
        raw = f.read(toc_size)
        if len(raw) != toc_size:
            raise ValueError("pak TOC 短读")

        # 重映射表：紧跟在 TOC 之后的附加段（v4.2+ / patch_014 起出现）
        remap_offsets = None
        if use_remap and (self.major >= 5 or (self.major == 4 and self.minor >= 2)):
            pos = toc_start + entry_size * self.entry_count
            if use_unkn_table:
                pos += 4
            if use_re9:
                pos += 9
            if self.toc_encrypted:
                pos += 128
            f.seek(pos)
            remap_offsets = self._read_remap_table(f)
            f.seek(toc_start + entry_size * self.entry_count)

        if self.toc_encrypted:
            if use_unkn_table:
                f.seek(4, 1)
            if use_re9:
                f.seek(9, 1)
            enc_key = f.read(128)
            raw = decrypt_toc(raw, enc_key)

        if self.major == 2:
            for off, dsz, hl, hu in entry_struct.iter_unpack(raw):
                self.entries.append(PakEntry(hl, hu, off, dsz, dsz, 0, 0))
        else:
            for hl, hu, off, csz, dsz, attr, csum in entry_struct.iter_unpack(raw):
                entry = PakEntry(hl, hu, off, csz, dsz, attr, csum)
                # 走重映射表的条目，offset 字段存的是表内下标
                if entry.remap and remap_offsets and off < len(remap_offsets):
                    entry.offset = remap_offsets[off]
                self.entries.append(entry)

    @staticmethod
    def _read_remap_table(f):
        head = f.read(8)
        if len(head) < 8:
            return None
        _unkn0, unkn1, count = struct.unpack("<HHI", head)
        if unkn1 != 8:
            return None
        start = f.tell()
        end = f.seek(0, os.SEEK_END)
        if count > (end - start) // 8 or count > 128 * 1024**2 // 8:
            raise ValueError("pak 重映射表长度超出文件或索引上限")
        f.seek(start)
        offsets = []
        for _ in range(count):
            off, _unk = struct.unpack("<II", f.read(8))
            offsets.append(off)
        return offsets

    def open_and_load(self):
        with open(self.path, "rb") as f:
            self.read_header(f)
            self.read_toc(f)
        return self

    def read_entry_data(self, entry):
        with open(self.path, "rb") as f:
            f.seek(entry.offset)
            size = entry.comp_size if entry.comp_size else entry.decomp_size
            data = f.read(size)
        if len(data) != size:
            raise ValueError(f"pak 条目短读：偏移 {entry.offset}，声明 {size}，实际 {len(data)} 字节")
        try:
            return self.decode(entry, data)
        except Exception as exc:
            raise ValueError(f"pak 条目解码失败（偏移 {entry.offset}）：{exc}") from exc

    @staticmethod
    def decode(entry, data):
        if entry.compression not in (COMP_NONE, COMP_DEFLATE, COMP_ZSTD):
            raise ValueError(f"不支持的 pak 压缩类型：{entry.compression}")
        if entry.encryption > 0:
            data = decrypt_resource(data)
        if entry.compression == COMP_DEFLATE:
            import zlib
            data = zlib.decompress(data, wbits=-zlib.MAX_WBITS)
        elif entry.compression == COMP_ZSTD:
            if zstandard is not None:
                data = zstandard.ZstdDecompressor().decompress(data)
            elif _pyzstd is not None:
                data = _pyzstd.decompress(data)
            else:
                raise RuntimeError("需要 zstandard 才能解压：pip install zstandard（或 Python 3.14+）")
        if entry.compression != COMP_NONE and len(data) != entry.decomp_size:
            # 仅压缩条目用 decomp_size 校验解压结果；无压缩 .tex 的 decomp_size
            # 是纹理布局大小（常为存储字节的 2~17 倍），文件长度以 comp_size 为准。
            raise ValueError(f"pak 解码长度不符：声明 {entry.decomp_size}，实际 {len(data)} 字节")
        return data

    def describe(self):
        return (f"{os.path.basename(self.path)}: v{self.major}.{self.minor} "
                f"feature={self.feature} entries={self.entry_count} "
                f"TOC加密={'是' if self.toc_encrypted else '否'}")


# patch 是外层，main/sub 是内层；base 的 patch 号为 0。
_PAK_RE = re.compile(
    r"^re_chunk_(\d+)\.pak(?:\.sub_(\d+)\.pak)?(?:\.patch_(\d+)\.pak)?$",
    re.I,
)


def write_resource(destination, data):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    # 目标已存在：直接视为完成（幂等）。解包目录里已解出的文件可能被系统保护
    # （只读 / ACL 异常 / 安全删除钩子），os.replace 覆盖会报 WinError 5 拒绝访问，
    # 重复解包时整批文件都「提取失败」。跳过覆盖既避开这个问题，也符合解包工具
    # 「已存在就不重复写」的惯例。
    if destination.is_file():
        return
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix=".extract-") as directory:
        staged = Path(directory) / destination.name
        with staged.open("wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        if staged.stat().st_size != len(data):
            raise OSError("暂存文件长度不符")
        try:
            os.replace(staged, destination)
        except OSError:
            # 竞态：另一线程/进程已把同名文件写出。目标存在即视为完成。
            if destination.is_file():
                return
            raise


def pak_sort_key(path):
    """base(main/sub) → patch_001(main/sub) → patch_002(main/sub)。"""
    name = os.path.basename(path)
    m = _PAK_RE.fullmatch(name)
    if m:
        main, sub, patch = m.groups()
        return (int(patch or 0), int(main), int(sub) + 1 if sub else 0, name.lower())
    # 未识别的 pak 保持排在已识别文件之后。
    return (float("inf"), 0, 0, name.lower())


def scan_paks(game_dir):
    """返回按加载顺序排列的 pak 列表（base 先，patch 后）。"""
    found = []
    for name in os.listdir(game_dir):
        if not name.lower().endswith(".pak"):
            continue
        full = os.path.join(game_dir, name)
        if not os.path.isfile(full):
            continue
        if os.path.getsize(full) == 0:
            continue
        found.append(full)
    found.sort(key=pak_sort_key)
    return found


# ── 命令行 ──────────────────────────────────────────────────────────────

def cmd_probe(args):
    targets = []
    for p in args.paths:
        if os.path.isdir(p):
            targets.extend(scan_paks(p))
        else:
            targets.append(p)
    if not targets:
        targets = scan_paks(GAME_DIR)

    for path in targets:
        size = os.path.getsize(path)
        t0 = time.time()
        try:
            pak = PakFile(path).open_and_load()
            dt = time.time() - t0
            print(f"{pak.describe()}  文件={size/2**30:.2f}GB  读取={dt:.1f}s")
            if args.show_entries:
                for e in pak.entries[: args.show_entries]:
                    print(f"  {e.key:016x} off={e.offset} c={e.comp_size} d={e.decomp_size} "
                          f"comp={e.compression} enc={e.encryption}")
        except Exception as exc:
            print(f"{os.path.basename(path)}: 读取失败 - {exc}")


def build_lookup(paks, verbose=True):
    """合并所有 pak 的 TOC，后加载的覆盖先加载的。返回 {key: (entry, pak)}。"""
    table = {}
    for path in paks:
        try:
            pak = PakFile(path).open_and_load()
        except Exception as exc:
            if verbose:
                print(f"  跳过 {os.path.basename(path)}: {exc}")
            continue
        for e in pak.entries:
            table[e.key] = (e, pak)
        if verbose:
            print(f"  载入 {os.path.basename(path)}: {len(pak.entries)} 条")
    return table


def cmd_find(args):
    paks = scan_paks(args.game_dir)
    print(f"扫描 {len(paks)} 个 pak ...")
    table = build_lookup(paks)

    paths = args.paths
    if args.fragment:
        # 模糊：直接在哈希表里找不到路径，只能靠已知路径集合
        raise SystemExit("find 需要完整路径；模糊匹配请用 pull")

    for p in paths:
        key = path_to_hash(p)
        hit = table.get(key)
        if hit:
            e, pak = hit
            print(f"[命中] {p}")
            print(f"       {os.path.basename(pak.path)}  offset={e.offset} "
                  f"compressed={e.comp_size} decompressed={e.decomp_size} "
                  f"comp={e.compression} enc={e.encryption}")
        else:
            print(f"[未找到] {p}  (hash={key:016x})")


def cmd_extract(args):
    paks = scan_paks(args.game_dir)
    table = build_lookup(paks, verbose=not args.quiet)
    os.makedirs(args.out_dir, exist_ok=True)

    ok = 0
    for p in args.paths:
        key = path_to_hash(p)
        hit = table.get(key)
        if not hit:
            print(f"[未找到] {p}")
            continue
        e, pak = hit
        try:
            data = pak.read_entry_data(e)
            parent = Path(args.out_dir).resolve()
            out_path = (parent / p.replace("\\", "/")).resolve()
            if out_path == parent or not out_path.is_relative_to(parent):
                raise ValueError("输出路径越界")
            write_resource(out_path, data)
        except (OSError, ValueError) as exc:
            print(f"[提取失败] {p}：{exc}", file=sys.stderr)
            continue
        print(f"[提取] {p}\n       来自 {os.path.basename(pak.path)}  "
              f"存储 {len(data)} 字节 / 解压后 {e.decomp_size} 字节"
              f"  comp={e.compression} enc={e.encryption} → {out_path}")
        ok += 1
    print(f"完成 {ok}/{len(args.paths)}")
    return int(ok != len(args.paths))


def cmd_dump(args):
    """把一个 pak 的 TOC 全量导出成 JSON（key + 元数据），供离线分析。"""
    pak = PakFile(args.pak).open_and_load()
    print(pak.describe())
    rows = [{
        "key": f"{e.key:016x}",
        "hashLower": e.hash_lower,
        "hashUpper": e.hash_upper,
        "offset": e.offset,
        "compressedSize": e.comp_size,
        "decompressedSize": e.decomp_size,
        "compression": e.compression,
        "encryption": e.encryption,
    } for e in pak.entries]
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(rows, f)
    print(f"已写 {args.out}（{len(rows)} 条）")


def main():
    ap = argparse.ArgumentParser(description="Wilds KPKA pak 解包器（不依赖 list）")
    ap.add_argument("--game-dir", default=GAME_DIR, help="游戏根目录")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_probe = sub.add_parser("probe", help="打印 pak 头部与 TOC 概况")
    p_probe.add_argument("paths", nargs="*")
    p_probe.add_argument("--show-entries", type=int, default=0)
    p_probe.set_defaults(func=cmd_probe)

    p_find = sub.add_parser("find", help="按完整路径查找")
    p_find.add_argument("paths", nargs="+")
    p_find.add_argument("--fragment", action="store_true")
    p_find.set_defaults(func=cmd_find)

    p_ext = sub.add_parser("extract", help="按完整路径提取")
    p_ext.add_argument("paths", nargs="+")
    p_ext.add_argument("-o", "--out-dir", required=True)
    p_ext.add_argument("-q", "--quiet", action="store_true")
    p_ext.set_defaults(func=cmd_extract)

    p_dump = sub.add_parser("dump", help="导出 TOC 为 JSON")
    p_dump.add_argument("pak")
    p_dump.add_argument("-o", "--out", required=True)
    p_dump.set_defaults(func=cmd_dump)

    args = ap.parse_args()
    if not args.game_dir and args.cmd != "dump":
        if args.cmd != "probe" or not args.paths:
            ap.error("请用 --game-dir 指定游戏目录（或设置环境变量 MH_STUDIO_WILDS_GAME_DIR）")
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
