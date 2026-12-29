#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Monster Hunter: World chunk (chunkG*.bin) 索引与按需提取。

格式参考 MHWNoChunk（JodoZT，MIT，本目录的 mhw_chunk.key 同样来自该项目）
与 WorldChunkTool（mhvuze）：

  header（8 字节）：magic=0x00504D43("CMP\0") + int32 chunkCount
  entry table：每块 8 字节
      - 3 字节压缩长度：v = (b0 >> 4) | (b1 << 8) | (b2 << 16)，
        size = (v >> 4) + (v & 0xF)
      - 5 字节偏移（小端）
  每块解压后固定 0x40000 字节；Oodle 解压由 oo2core_8_win64.dll 的
  OodleLZ_Decompress 完成；随后用 16 个密钥之一做 XOR 解密，密钥序号由
  mhw_chunk.key（来自 MHWNoChunk 的 Resources/chunk.key）按块序查表。
  第一个块（块 0）里是文件目录：
      0x0C int32 parentCount / 0x10 int32 childCount
      0x100 起是 parent 表：0x3C 名字 + 8 大小 + 8 偏移 + 4 类型 + 4 子条目数
      子条目：0xA0 全路径 + 8 大小 + 8 偏移 + 4 类型 + 4 未知
      类型 0 / 2 = 文件（2 的名字只占前 0x50 字节），1 = 目录。
      文件数据按偏移定位到「解压后块」，可以跨块拼接。

Oodle DLL 查找顺序：环境变量 MHW_OODLE_DLL、模块同目录、项目
参考用/mhw/、交付包 list/mhw/、调用方通过 set_search_dirs() 给出的目录
（数据目录 / exe 目录）、游戏目录及其 chunk 子目录。找不到时给出明确错误，
不静默失败。
"""

import ctypes
import os
import re
import struct
import threading
import time
from pathlib import Path

CHUNK_SIZE = 0x40000
CHUNK_MAGIC = 0x00504D43
_HERE = os.path.dirname(os.path.abspath(__file__))
KEYSEQ_FILE = os.path.join(_HERE, "mhw_chunk.key")
_CHUNK_RE = re.compile(r"^chunkg(\d+)\.bin$", re.I)
_EM_RE = re.compile(r"^em\d{3,4}$", re.I)

# 16 个 Iceborne chunk 密钥（来自 MHWNoChunk / WorldChunkTool 公开表）。
KEYS = [
    bytes.fromhex("ac76cb97ec7500133a81038e7a82c80a"),
    bytes.fromhex("6bb5c956e44d00bc305233cfbfaafa25"),
    bytes.fromhex("8f021dccb0f2787206fbdee2390bbb5c"),
    bytes.fromhex("da5c1e531d8359157875bd63bfaafa25"),
    bytes.fromhex("1f6d31c883dd716d7e8f598ce23f1929"),
    bytes.fromhex("4bb0de04e4e0856980ccb2942f9ce9f9"),
    bytes.fromhex("8bce54dc4c11139a7875bd63bfaafa25"),
    bytes.fromhex("ec13345966ce7312440089a2ceddcee9"),
    bytes.fromhex("e4662c709c753a039a2c0f5ae23f1929"),
    bytes.fromhex("a492fc9033949c15a033ac223735cca7"),
    bytes.fromhex("25099c1f911a26e5ce9172f07a82c80a"),
    bytes.fromhex("d1d29d7446d4fdf1a033ac223735cca7"),
    bytes.fromhex("7eb268373b5d361ed6d313e2933c4dcb"),
    bytes.fromhex("a1c7d2ea661895ac7875bd63bfaafa25"),
    bytes.fromhex("82a43b2108797c6a440089a2ceddcee9"),
    bytes.fromhex("41d055b3dd6015167e8f598ce23f1929"),
]

_LOCK = threading.RLock()
_EXTRA_DIRS = []
_OODLE = None
_OODLE_PATH = None
_KEYSEQ = None
_INDEX = None  # 最近一份索引（含打开的 ChunkFile 句柄）


class ChunkError(RuntimeError):
    pass


def set_search_dirs(dirs):
    """让工坊把数据目录 / exe 目录加入 Oodle DLL 搜索范围。"""
    global _OODLE, _OODLE_PATH
    with _LOCK:
        _EXTRA_DIRS.clear()
        for d in dirs or []:
            if d and str(d) not in _EXTRA_DIRS:
                _EXTRA_DIRS.append(str(d))
        _OODLE = None
        _OODLE_PATH = None


def _dll_candidates(game_dir=""):
    seen = []
    def add(p):
        if p and p not in seen:
            seen.append(p)

    env = os.environ.get("MHW_OODLE_DLL", "").strip()
    if env:
        add(env)
    add(os.path.join(_HERE, "oo2core_8_win64.dll"))
    roots = [os.path.dirname(os.path.dirname(_HERE))]
    roots += _EXTRA_DIRS
    if game_dir:
        roots.append(str(game_dir))
        roots.append(os.path.join(str(game_dir), "chunk"))
    for root in roots:
        add(os.path.join(root, "oo2core_8_win64.dll"))
        add(os.path.join(root, "list", "mhw", "oo2core_8_win64.dll"))
        add(os.path.join(root, "参考用", "mhw", "MHW工具包", "解包", "oo2core_8_win64.dll"))
        add(os.path.join(root, "list", "mhw", "MHW工具包", "解包", "oo2core_8_win64.dll"))
    return seen


class _Oodle:
    def __init__(self, path):
        self.path = path
        self.dll = ctypes.CDLL(path)
        fn = self.dll.OodleLZ_Decompress
        fn.restype = ctypes.c_longlong
        fn.argtypes = [
            ctypes.c_char_p, ctypes.c_longlong, ctypes.c_char_p, ctypes.c_longlong,
            ctypes.c_uint, ctypes.c_uint, ctypes.c_ulonglong, ctypes.c_uint, ctypes.c_uint,
            ctypes.c_uint, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
        ]
        self.fn = fn

    def decompress(self, data, out_size):
        buf = ctypes.create_string_buffer(out_size)
        n = self.fn(data, len(data), buf, out_size, 0, 0, 0, 0, 0, 0, 0, 0, 0, 3)
        if n <= 0:
            raise ChunkError("Oodle 解压失败（返回 %s）" % n)
        raw = buf.raw[:min(n, out_size)]
        if n < out_size:
            raw += bytes(out_size - n)
        return raw


def _oodle(game_dir=""):
    global _OODLE, _OODLE_PATH
    if _OODLE is not None:
        return _OODLE
    for cand in _dll_candidates(game_dir):
        if cand and os.path.isfile(cand):
            try:
                _OODLE = _Oodle(cand)
                _OODLE_PATH = cand
                return _OODLE
            except OSError:
                continue
    raise ChunkError(
        "找不到 oo2core_8_win64.dll：交付包请放到 list/mhw/oo2core_8_win64.dll，"
        "源码请放到 参考用/mhw/MHW工具包/解包/ 或工坊 exe 同目录"
        "（也可用环境变量 MHW_OODLE_DLL 指定）")


def _keyseq():
    global _KEYSEQ
    if _KEYSEQ is None:
        try:
            raw = Path(KEYSEQ_FILE).read_bytes()
        except OSError as exc:
            raise ChunkError("缺少 MHW chunk 密钥表：%s" % exc) from exc
        if len(raw) < 9:
            raise ChunkError("MHW chunk 密钥表损坏")
        start, end = struct.unpack_from("<ii", raw, 0)
        if end < start or 8 + (end - start + 1) > len(raw):
            raise ChunkError("MHW chunk 密钥表长度异常")
        _KEYSEQ = raw[8:8 + (end - start + 1)]
    return _KEYSEQ


class ChunkFile:
    """单个 chunkG*.bin：解析头部表，按块号懒解压（带少量缓存）。"""

    def __init__(self, path, oodle, keyseq):
        self.path = path
        self.name = os.path.basename(path)
        self.oodle = oodle
        self.keyseq = keyseq
        self.f = open(path, "rb")
        try:
            head = self.f.read(8)
            if len(head) != 8:
                raise ChunkError("chunk 文件太短：%s" % self.name)
            magic, count = struct.unpack("<II", head)
            if magic != CHUNK_MAGIC:
                raise ChunkError("不是 MHW chunk 文件（magic=%08x）：%s" % (magic, self.name))
            if count <= 0 or count > 20_000_000:
                raise ChunkError("chunk 数量异常（%d）：%s" % (count, self.name))
            self.count = count
            table = self.f.read(count * 8)
            if len(table) != count * 8:
                raise ChunkError("chunk 头部表截断：%s" % self.name)
            entries = []
            for i in range(count):
                b = table[i * 8:i * 8 + 8]
                v = (b[0] >> 4) | (b[1] << 8) | (b[2] << 16)
                size = (v >> 4) + (v & 0xF)
                off = int.from_bytes(b[3:8], "little")
                entries.append((off, size))
            self.entries = entries
            self.cache = {}
            self.decomp = 0
        except Exception:
            self.f.close()
            raise

    def close(self):
        try:
            self.f.close()
        except OSError:
            pass
        self.cache.clear()

    def chunk(self, idx):
        if idx < 0 or idx >= self.count:
            raise ChunkError("块号越界：%d/%d" % (idx, self.count))
        cached = self.cache.get(idx)
        if cached is not None:
            return cached
        off, size = self.entries[idx]
        self.f.seek(off)
        comp = self.f.read(size)
        if len(comp) != size:
            raise ChunkError("块 %d 短读：声明 %d，实际 %d" % (idx, size, len(comp)))
        if size == 0:
            raw = comp
        else:
            raw = self.oodle.decompress(comp, CHUNK_SIZE)
            self.decomp += 1
        if len(raw) < CHUNK_SIZE:
            raw += bytes(CHUNK_SIZE - len(raw))
        key = self.keyseq[idx] if idx < len(self.keyseq) else 0
        key = KEYS[key & 0xF]
        mask = int.from_bytes(key * (CHUNK_SIZE // 16), "little")
        data = (int.from_bytes(raw[:CHUNK_SIZE], "little") ^ mask).to_bytes(CHUNK_SIZE, "little")
        if len(self.cache) > 6:
            self.cache.clear()
        self.cache[idx] = data
        return data


class _Reader:
    """按顺序跨块读取（用于解析块 0 里的目录）。"""

    def __init__(self, cf, idx, ptr):
        self.cf = cf
        self.idx = idx
        self.ptr = ptr
        self.data = cf.chunk(idx)

    def take(self, n):
        out = bytearray()
        while n > 0:
            avail = CHUNK_SIZE - self.ptr
            if avail >= n:
                out += self.data[self.ptr:self.ptr + n]
                self.ptr += n
                break
            out += self.data[self.ptr:CHUNK_SIZE]
            n -= avail
            self.idx += 1
            self.ptr = 0
            if self.idx >= self.cf.count:
                raise ChunkError("目录超出块范围")
            self.data = self.cf.chunk(self.idx)
        return bytes(out)


def _parse_directory(cf):
    reader = _Reader(cf, 0, 0x0C)
    tp, tc = struct.unpack("<II", reader.take(8))
    if tp > 2_000_000 or tc > 5_000_000:
        raise ChunkError("目录计数异常：%d/%d" % (tp, tc))
    reader = _Reader(cf, 0, 0x100)
    files = []
    for _ in range(tp):
        reader.take(0x3C)
        _psize, _poff, _ptype, cnt = struct.unpack("<qqii", reader.take(24))
        if cnt < 0 or cnt > tc:
            raise ChunkError("子条目计数异常：%d" % cnt)
        for _ in range(cnt):
            raw = reader.take(0xA0)
            size, off, etype, _unk = struct.unpack("<qqii", reader.take(24))
            if etype == 1:
                continue
            name_bytes = raw[:0x50] if etype == 2 else raw
            name = name_bytes.split(b"\0", 1)[0].decode("utf-8", "replace").replace("\\", "/").lstrip("/")
            if not name or name.startswith("..") or "/../" in name:
                continue
            files.append((name, size, off))
    return files


def scan_chunk_files(game_dir):
    """返回 (chunk 目录, 按自然序排好的 chunkG*.bin 路径列表)。"""
    root = Path(str(game_dir).strip()).resolve()
    if not root.is_dir():
        raise ChunkError("游戏目录不存在：%s" % game_dir)
    chunk_dir = root / "chunk"
    if chunk_dir.is_dir():
        pool = chunk_dir
    else:
        pool = root
    found = []
    for item in pool.iterdir():
        if not item.is_file():
            continue
        m = _CHUNK_RE.match(item.name)
        if m:
            found.append((int(m.group(1)), item))
    if not found:
        raise ChunkError("没找到 chunk/chunkG*.bin（填游戏根目录，或 chunk 文件夹本身）")
    found.sort(key=lambda pair: (pair[0], pair[1].name.lower()))
    return str(pool), [p for _, p in found]


def normalize_asset_path(asset_path):
    p = (asset_path or "").strip().replace("\\", "/")
    p = re.sub(r"^/+", "", p)
    if p.lower().startswith("chunk/"):
        p = p[6:]
    parts = [part for part in p.split("/") if part and part != "."]
    if not parts or any(part == ".." for part in parts) or any(":" in part for part in parts):
        return ""
    return "/".join(parts)


def build_index(game_dir, force=False):
    """建立/复用 chunk 索引（内存缓存，按文件列表+大小+mtime 校验）。"""
    global _INDEX
    with _LOCK:
        chunk_dir, paths = scan_chunk_files(game_dir)
        root = str(Path(str(game_dir).strip()).resolve())
        sig = tuple((p.name, p.stat().st_size, p.stat().st_mtime_ns) for p in paths)
        if (_INDEX is not None and not force and _INDEX["dir"] == root
                and _INDEX["sig"] == sig):
            return _INDEX
        if _INDEX is not None:
            for cf in _INDEX["handles"].values():
                cf.close()
            _INDEX = None
        oodle = _oodle(root)
        keyseq = _keyseq()
        t0 = time.time()
        table = {}
        handled = {}
        summary = []
        for path in paths:
            cf = ChunkFile(str(path), oodle, keyseq)
            handled[path.name] = cf
            files = _parse_directory(cf)
            for name, size, off in files:
                key = name.lower()
                table[key] = {"name": name, "size": size, "offset": off, "chunk": path.name}
            summary.append({
                "name": path.name,
                "bytes": path.stat().st_size,
                "files": len(files),
                "blocks": cf.count,
            })
        info = {
            "dir": root,
            "chunkDir": chunk_dir,
            "sig": sig,
            "chunks": summary,
            "entries": len(table),
            "secs": round(time.time() - t0, 2),
            "table": table,
            "handles": handled,
            "enemies": None,
            "oodle": _OODLE_PATH,
        }
        _INDEX = info
        return info


def clear():
    global _INDEX
    with _LOCK:
        if _INDEX is not None:
            for cf in _INDEX["handles"].values():
                cf.close()
        _INDEX = None


def _read_entry(index, entry):
    cf = index["handles"][entry["chunk"]]
    idx, ptr = divmod(entry["offset"], CHUNK_SIZE)
    out = bytearray()
    remaining = entry["size"]
    if remaining < 0 or remaining > 1 << 32:
        raise ChunkError("文件大小异常：%d" % remaining)
    while remaining > 0:
        if idx >= cf.count:
            raise ChunkError("文件超出块范围：%s" % entry["name"])
        data = cf.chunk(idx)
        take = min(remaining, CHUNK_SIZE - ptr)
        out += data[ptr:ptr + take]
        remaining -= take
        ptr = 0
        idx += 1
    return bytes(out)


def _lookup(index, asset_path):
    q = normalize_asset_path(asset_path)
    if not q:
        return None, q, []
    low = q.lower()
    entry = index["table"].get(low)
    if entry is not None:
        return entry, q, []
    suffix = "/" + low
    matches = [e["name"] for k, e in index["table"].items()
               if k.endswith(suffix) or (("/" not in low) and low in k)]
    matches.sort(key=lambda s: (len(s), s))
    return None, q, matches[:8]


def find_asset(game_dir, asset_path):
    try:
        with _LOCK:
            index = build_index(game_dir)
            entry, q, matches = _lookup(index, asset_path)
            if not q:
                return {"ok": False, "error": "路径为空"}
            if entry is None:
                return {"ok": False, "error": "chunk 里没有这个路径", "path": q,
                        "suggestions": matches}
            return {"ok": True, "path": entry["name"], "chunk": entry["chunk"],
                    "offset": entry["offset"], "storedBytes": entry["size"],
                    "sizeBytes": entry["size"], "compression": 0, "encryption": 0}
    except (ChunkError, OSError, ValueError) as exc:
        return {"ok": False, "error": str(exc)}


def resolve_extract_root(out_dir):
    """解包目录：指向 .../chunk 就直接写；否则写到 <解包目录>/chunk/ 保持原布局。"""
    root = Path(str(out_dir).strip()).resolve()
    if root.name.lower() == "chunk":
        return root
    return root / "chunk"


def _write_atomic(destination, data):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temp = destination.with_name(destination.name + ".part-%d" % os.getpid())
    try:
        with temp.open("wb") as fh:
            fh.write(data)
        os.replace(temp, destination)
    finally:
        try:
            if temp.exists():
                temp.unlink()
        except OSError:
            pass


def extract_asset(game_dir, asset_path, out_dir):
    try:
        with _LOCK:
            index = build_index(game_dir)
            entry, q, matches = _lookup(index, asset_path)
            if not q:
                return {"ok": False, "path": asset_path, "error": "路径为空"}
            if entry is None:
                return {"ok": False, "path": q, "error": "chunk 里没有这个路径",
                        "suggestions": matches}
            base = resolve_extract_root(out_dir)
            dst = (base / entry["name"]).resolve()
            if not dst.is_relative_to(base.resolve()):
                raise ChunkError("输出路径越界")
            data = _read_entry(index, entry)
            _write_atomic(dst, data)
            return {"ok": True, "path": entry["name"], "out": str(dst),
                    "bytes": len(data), "storedBytes": len(data)}
    except (ChunkError, OSError, ValueError) as exc:
        return {"ok": False, "path": str(asset_path), "error": str(exc)}


# ---------------------------------------------------------------- 按怪物（em）

def kind_of(name):
    low = name.lower()
    base = low.rsplit("/", 1)[-1]
    if low.endswith((".mod3", ".mpi")):
        return "mod3"
    if low.endswith((".mrl3", ".timl")):
        return "mrl3"
    if base.endswith(".tex") or ".tex." in base:
        return "tex"
    if low.endswith(".lmt"):
        return "lmt"
    if low.endswith(".ctc"):
        return "ctc"
    return "other"


def _enemy_buckets(index):
    """按 (em, 变体子目录) 分桶：em/em001/00、em/em001/01、em/em001/02 各自一只怪。"""
    if index.get("enemies") is not None:
        return index["enemies"]
    grouped = {}
    for entry in index["table"].values():
        parts = entry["name"].split("/")
        root = parts[0].lower() if parts else ""
        if (len(parts) >= 3 and root in ("em", "ec")
                and re.fullmatch(r"(?:em|ec)\d{3,4}", parts[1].lower())):
            em = parts[1].lower()
            sub = parts[2].lower() if len(parts) >= 4 and parts[2].isdigit() else "00"
            grouped.setdefault((em, sub), []).append(entry)
    out = {}
    for (em, sub), entries in grouped.items():
        kinds = {}
        for entry in entries:
            k = kind_of(entry["name"])
            kinds[k] = kinds.get(k, 0) + 1
        out[f"{em}:{sub}"] = {
            "id": f"{em}:{sub}",
            "em": em,
            "variant": sub,
            "category": "env" if em.startswith("ec") else "monster",
            "files": len(entries),
            "kinds": dict(sorted(kinds.items(), key=lambda kv: (-kv[1], kv[0]))[:6]),
            "enemyId": em.upper() + "_" + sub + "_0",
            "species": "",
            "name": "",
            "jpName": "",
            "icon": "",
            "iconPath": "",
            "hasMeta": False,
            "entries": entries,
        }
    index["enemies"] = out
    return out


def list_enemies(game_dir):
    try:
        with _LOCK:
            index = build_index(game_dir)
            buckets = _enemy_buckets(index)
            rows = []
            for key in sorted(buckets):
                row = dict(buckets[key])
                row.pop("entries", None)
                rows.append(row)
            return {"ok": True, "gen": "mhw", "count": len(rows), "total": index["entries"],
                    "secs": index["secs"], "enemies": rows, "chunks": index["chunks"]}
    except (ChunkError, OSError, ValueError) as exc:
        return {"ok": False, "error": str(exc)}


def enemy_assets(game_dir, em, kinds=None, variant=""):
    try:
        with _LOCK:
            index = build_index(game_dir)
            buckets = _enemy_buckets(index)
            em = (em or "").lower()
            variant = str(variant or "").lower()
            if variant:
                bucket = buckets.get(f"{em}:{variant}")
                if not bucket:
                    return {"ok": False, "error": "该怪物变体在 chunk 索引里没有文件"}
            else:
                # 兼容旧调用：不指定变体时返回该 em 下所有变体文件
                bucket = {"entries": [e for b in buckets.values() if b["em"] == em
                                      for e in b["entries"]]}
                if not bucket["entries"]:
                    return {"ok": False, "error": "该怪物在 chunk 索引里没有文件"}
            wanted = {str(k).lower() for k in (kinds or []) if k}
            names = []
            for entry in bucket["entries"]:
                if wanted and kind_of(entry["name"]) not in wanted:
                    continue
                names.append(entry["name"])
            names.sort()
            return {"ok": True, "em": em, "variant": variant, "count": len(names), "files": names}
    except (ChunkError, OSError, ValueError) as exc:
        return {"ok": False, "error": str(exc)}


def pick_model(paths):
    mods = [p for p in paths if str(p).lower().endswith(".mod3")]
    if not mods:
        return ""
    def score(p):
        norm = str(p).replace("\\", "/").lower()
        return (
            0 if "/mod/" in norm else 1,
            0 if "_00.mod3" in norm else 1,
            1 if ("_tail" in norm or "_tr" in norm) else 0,
            len(norm),
        )
    mods.sort(key=score)
    return mods[0]
