#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""工坊用的 pak 服务：扫游戏目录、按路径查资产、提取到解包目录。

复用 `pakx.py` 的解析能力，只是把它包成「一次建索引、多次查询」的服务：
工坊点一次「扫描」会把所有 pak 的 TOC 读进内存（实测 32 个 pak / 35 万条目 / 约 6 秒），
之后每次按路径查都是字典命中。

路径约定（Wilds）：
  pak 里的资源路径形如  natives/STM/Art/Model/Character/ch90/082/0000/xxx.mesh.241111606
  用户在工坊里可以只填 Art/Model/... 或带 natives/STM 前缀，这里统一补全。
"""
from contextlib import suppress
import hashlib
import json
import os
import tempfile
import threading
import sys
import time
from pathlib import Path
import re
import struct

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import pakx  # noqa: E402
from wilds_layout import resolve_stm_root  # noqa: E402

_INDEX = {}
_INDEX_LOCK = threading.RLock()
_CACHE_VERSION = 3
_CACHE_DIR = os.path.join(os.environ.get("APPDATA", os.path.expanduser("~")),
                          "MH-studio", "app_data", "pak-index")
_MAX_CACHE_BYTES = 128 * 1024**2


def _signature(game_dir):
    """Order, file identity, size and timestamps from the same inputs used by the scanner."""
    root = Path(game_dir)
    try:
        items = []
        for name in pakx.scan_paks(game_dir):
            path = Path(name)
            if path.resolve().parent != root:
                continue
            st = path.stat()
            items.append((path.name, st.st_size, st.st_mtime_ns, st.st_ctime_ns, st.st_dev, st.st_ino))
        return tuple(items)
    except (OSError, ValueError, RuntimeError):
        return None


def _cache_path(game_dir):
    key = hashlib.sha256(os.path.normcase(str(game_dir)).encode("utf-8")).hexdigest()
    return Path(_CACHE_DIR) / f"pak-v{_CACHE_VERSION}-{key}.json"


def _cache_bytes(payload):
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _save_cache(game_dir, info):
    temp = None
    try:
        root = Path(_CACHE_DIR)
        root.mkdir(parents=True, exist_ok=True)
        idx_of = {pak["name"]: i for i, pak in enumerate(info["paks"])}
        rows = [[key, idx_of[os.path.basename(path)], entry.offset, entry.comp_size,
                 entry.decomp_size, entry.attributes, entry.checksum] for key, (entry, path) in info["table"].items()]
        payload = {"cacheVersion": _CACHE_VERSION, "sig": info["sig"], "paks": info["paks"],
                   "rows": rows, "dir": game_dir, "built": info["built"]}
        raw = _cache_bytes(payload)
        if len(raw) + 80 > _MAX_CACHE_BYTES:
            return
        with tempfile.NamedTemporaryFile(dir=root, prefix="pak-index-", suffix=".tmp", delete=False) as stream:
            temp = Path(stream.name)
            # Put the canonical JSON in a JSON envelope without encoding it twice.
            stream.write(b'{"sha256":"' + hashlib.sha256(raw).hexdigest().encode("ascii") + b'","payload":' + raw + b'}')
        os.replace(temp, _cache_path(game_dir))
    except (OSError, ValueError, KeyError, TypeError):
        pass   # 持久缓存写入失败不影响本次内存索引
    finally:
        if temp is not None:
            with suppress(OSError):
                temp.unlink(missing_ok=True)


def _valid_number(value, limit):
    return type(value) is int and 0 <= value <= limit


def _valid_entry(offset, comp, size, attributes, checksum, file_size):
    limit = (1 << 64) - 1
    return (all(_valid_number(n, limit) for n in (offset, comp, size, attributes, checksum))
            and offset >= pakx.HDR_STRUCT.size and offset <= file_size
            and (comp or size) <= file_size - offset)


def _parse_cache(game_dir, signature, payload):
    if (payload["cacheVersion"] != _CACHE_VERSION or payload["dir"] != game_dir
            or payload["sig"] != [list(s) for s in signature]):
        return None
    paks = payload["paks"]
    rows = payload["rows"]
    built = payload["built"]
    if type(built) not in (int, float) or not 0 < built < 1e12 or not isinstance(paks, list) or not isinstance(rows, list):
        return None
    if len(paks) != len(signature):
        return None
    total = 0
    for pak, (name, size, *_) in zip(paks, signature):
        if pak["name"] != name:
            return None
        if "error" in pak:
            if set(pak) != {"name", "error"} or not isinstance(pak["error"], str):
                return None
            continue
        if (set(pak) != {"name", "bytes", "entries", "version", "encrypted"}
                or pak["bytes"] != size or not _valid_number(pak["entries"], size // pakx.VER2_ENTRY.size)
                or not isinstance(pak["version"], str) or not re.fullmatch(r"[0-9]{1,3}\.[0-9]{1,3}", pak["version"])
                or type(pak["encrypted"]) is not bool):
            return None
        total += pak["entries"]
    if len(rows) > total:
        return None
    paths = [os.path.join(game_dir, sig[0]) for sig in signature]
    table = {}
    counts = [0] * len(paths)
    for key, pi, offset, comp, size, attr, checksum in rows:
        if (not _valid_number(key, (1 << 64) - 1) or key in table
                or not _valid_number(pi, len(paths) - 1) or "error" in paks[pi]
                or not _valid_entry(offset, comp, size, attr, checksum, signature[pi][1])):
            return None
        counts[pi] += 1
        if counts[pi] > paks[pi]["entries"]:
            return None
        table[key] = (pakx.PakEntry(key >> 32, key & 0xffffffff, offset, comp, size, attr, checksum), paths[pi])
    return {"dir": game_dir, "paks": paks, "entries": len(table), "secs": 0.0,
            "built": built, "sig": signature, "table": table, "fromCache": True,
            "cacheVersion": _CACHE_VERSION}


def _load_cache(game_dir, sig):
    try:
        with _cache_path(game_dir).open("rb") as f:
            raw = f.read(_MAX_CACHE_BYTES + 1)
        # Fixed envelope. Verify the exact payload bytes before decoding data.
        header = re.match(rb'\{"sha256":"([0-9a-f]{64})","payload":', raw)
        if len(raw) > _MAX_CACHE_BYTES or not header or not raw.endswith(b"}"):
            return None
        body = raw[header.end():-1]
        if hashlib.sha256(body).hexdigest().encode("ascii") != header[1]:
            return None
        return _parse_cache(game_dir, sig, json.loads(body))
    except (OSError, ValueError, KeyError, IndexError, TypeError, RecursionError):
        return None


def build_index(game_dir, force=False):
    """建/复用索引。磁盘版本变更时由 pak 重建。"""
    if not game_dir:
        return None, "未设置游戏目录"
    game_dir = str(Path(game_dir).resolve())
    if not os.path.isdir(game_dir):
        return None, "游戏目录不存在：%s" % game_dir
    with _INDEX_LOCK:
        sig = _signature(game_dir)
        if sig is None:
            return None, "读不了目录：%s" % game_dir
        cached = _INDEX.get(game_dir)
        if not force and cached and cached.get("cacheVersion") == _CACHE_VERSION and cached["sig"] == sig:
            return cached, None
        disk = None if force else _load_cache(game_dir, sig)
        if disk is not None:
            info = disk
        else:
            info = _scan(game_dir, sig)
            if _signature(game_dir) != sig:
                return None, "扫描期间 pak 已变化，请重试"
            _save_cache(game_dir, info)
        if game_dir not in _INDEX and len(_INDEX) >= 4:
            _INDEX.pop(next(iter(_INDEX)))
        _INDEX[game_dir] = info
        return info, None


def _scan(game_dir, sig):
    t0 = time.monotonic()
    table, paks = {}, []
    for name, size, *_ in sig:
        path = os.path.join(game_dir, name)
        try:
            pf = pakx.PakFile(path).open_and_load()
            if not all(_valid_entry(e.offset, e.comp_size, e.decomp_size, e.attributes, e.checksum, size)
                       for e in pf.entries):
                raise ValueError("pak 索引包含越界条目")
        except (OSError, ValueError, TypeError, IndexError, RuntimeError, struct.error) as exc:
            paks.append({"name": name, "error": str(exc)})
            continue
        for e in pf.entries:
            table[e.key] = (e, path)
        paks.append({"name": name, "bytes": size, "version": "%d.%d" % (pf.major, pf.minor),
                     "entries": len(pf.entries), "encrypted": pf.toc_encrypted})
    return {"dir": game_dir, "paks": paks, "entries": len(table),
            "secs": round(time.monotonic() - t0, 1), "built": time.time(), "sig": sig,
            "cacheVersion": _CACHE_VERSION, "table": table}


def normalize_path(asset_path):
    """把用户填的路径补成 pak 内的完整形式。"""
    p = (asset_path or "").strip().replace("\\", "/").lstrip("/")
    if not p:
        return ""
    low = p.lower()
    if low.startswith("natives/"):
        return p
    if low.startswith(("art/", "streaming/", "motion/", "enemy/", "player/", "sound/",
                       "camera/", "stage/", "common/", "system/", "vfx/", "npc/",
                       "otomo/", "event/", "ui/", "data/", "gui/")):
        return "natives/STM/" + p
    return p


def find_asset(game_dir, asset_path):
    """按路径查资产。返回 {ok, ...}。"""
    info, err = build_index(game_dir)
    if err:
        return {"ok": False, "error": err}
    return _find_asset(info, asset_path)


def _find_asset(info, asset_path):

    full = normalize_path(asset_path)
    if not full:
        return {"ok": False, "error": "路径为空"}

    key = pakx.path_to_hash(full)
    hit = info["table"].get(key)
    if hit is None:
        tip = ""
        if "." not in os.path.basename(full).split("/")[-1]:
            tip = "（看起来少了版本后缀，如 .mesh.241111606 / .tex.241106027）"
        return {"ok": False, "error": "pak 里没有这个路径%s" % tip,
                "path": full, "hash": "%016x" % key}

    entry, pak_path = hit
    return {
        "ok": True,
        "path": full,
        "hash": "%016x" % key,
        "pak": os.path.basename(pak_path),
        "offset": entry.offset,
        "storedBytes": entry.comp_size,
        "sizeBytes": entry.decomp_size,
        "compression": entry.compression,
        "encryption": entry.encryption,
    }


def extract_asset(game_dir, asset_path, out_dir):
    """提取单个资产到 out_dir（保留相对路径）。"""
    info, error = build_index(game_dir)
    if error:
        return {"ok": False, "path": asset_path, "error": error}
    found = _find_asset(info, asset_path)
    if not found.get("ok"):
        return found
    full = found["path"]
    try:
        stm = full.lower().startswith("natives/stm/")
        requested_root = Path(out_dir).resolve()
        base = resolve_stm_root(requested_root).resolve() if stm else requested_root
        if not base.is_relative_to(requested_root):
            raise ValueError("输出目录越界")
        rel = full.split("/", 2)[-1] if full.lower().startswith("natives/") else full
        dst = (base / rel).resolve()
        if dst == base or not dst.is_relative_to(base):
            raise ValueError("输出路径越界")
        entry, pak_path = info["table"][pakx.path_to_hash(full)]
        resolved = Path(pak_path).resolve()
        if resolved.parent != Path(info["dir"]):
            raise ValueError("pak 路径越界")
        if not _valid_entry(entry.offset, entry.comp_size, entry.decomp_size, entry.attributes,
                            entry.checksum, resolved.stat().st_size):
            raise ValueError("pak 条目边界已变化")
        data = pakx.PakFile(resolved).read_entry_data(entry)
        pakx.write_resource(dst, data)
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        return {"ok": False, "path": full, "error": str(exc)}
    return {"ok": True, "path": full, "out": str(dst), "bytes": len(data),
            "storedBytes": found["storedBytes"], "dataRoot": str(base)}


def clear(game_dir=None):
    with _INDEX_LOCK:
        if game_dir:
            _INDEX.pop(str(Path(game_dir).resolve()), None)
        else:
            _INDEX.clear()
