#!/usr/bin/env python3
"""RE Engine `.sfur`（shell fur / 壳毛）解析器。

## 证据来源（两级）

1. **实测**：MH Wilds 本体解包目录下全部 **270 个 `*.sfur.5`**（326 条 entry），
   逐字节验证布局、偏移表、字符串区，**270/270 文件长度精确收口，0 字节未解释**。
2. **字段名/语义**：对照 RE-Mesh-Editor（作者 NSA Cloud，GPL）的
   `modules/sfur/file_re_sfur.py` 与 `re_sfur_propertyGroups.py` **独立重写**，
   不复制代码。字段顺序/大小与实测布局逐项吻合，且数值域与插件属性范围吻合，
   故字段名可视为已证实。

## 文件布局（小端；已实测确认）

    +0x00  u32  magic      0x52554653 = b"SFUR"
    +0x04  u32  version    5（Wilds / DD2new / RE9）；4 = RE4
    +0x08  u32  matCount   条目数（= FurEntry 数）
    +0x0C  u32  unkn       实测恒为 0（语义未知，插件里也只叫 unkn）
    +0x10  u64  tblOffset  实测恒为 0x18（= 头部大小）
    +0x18  matCount × u64 entryOffset（绝对偏移）

    FurEntry（version>=5 定长 0x48 = 72 字节；version<5 为 80 字节，
    多一个 u64 unknOffset，尚无 v4 样本可验证）：

    +0x00  u32  shellCount              壳层数（观测 0~91，插件 soft_max=100）
    +0x04  u32  shellThinType           0=Ascending 1=Descending 2=Intermediate
    +0x08  u32  groomingTexCoordType    0=UV Primary 1=UV Secondary
    +0x0C  f32  shellHeight             壳高，观测区间 [0, 0.3]（米），插件 soft_max=0.3
    +0x10  f32  bendRate                [0,1]
    +0x14  f32  bendRootRate            [0,1]
    +0x18  f32  normalTransformRate     [0,1]
    +0x1C  f32  stiffness               [0,1]
    +0x20  f32  stiffnessDistribution   [0,1]
    +0x24  f32  springCoefficient       [0,1]
    +0x28  f32  damping                 [0,1]
    +0x2C  f32  gravityForceScale       [0,1]（实测 326/326 = 1.0）
    +0x30  f32  directWindForceScale    [0,1]（实测 326/326 = 1.0）
    +0x34  u8   isForceTwoSide
    +0x35  u8   isForceAlphaTest
    +0x36  u16  unknownFlags           插件里叫 padding / 导入为 unknownFlag；实测只取 0/1
    +0x38  u64  materialNameOffset      → UTF-16LE 材质名
    +0x40  u64  groomingTexturePathOffset → UTF-16LE grooming（毛流方向）贴图路径

## 字符串区（实测模型，270/270 精确吻合）

紧跟最后一个 entry，按 entry 顺序**逐条写出** name、再写 grooming 贴图路径；
每条字符串 UTF-16LE + 0x0000 结尾。偏移是**去重指针**：

* 非空字符串：所有相同串的偏移都指向**首次出现**位置（去重）；
* 空名字：仍写一个 0x0000 槽，偏移指向**本条自己的槽**（游戏写入器不去重空串）；
* 空贴图路径：仍写一个 0x0000 槽，但偏移字段存 **0**（不是指向该槽）。

所以文件里会出现「没人引用」的重复字符串（同一条字符串写了两遍，偏移只指第一份），
这不是尾部垃圾，而是上面这套写法的必然结果。文件**没有**额外 padding 或尾部数据。

## 已知/未知

* 已证实：上面全部结构、两个字符串的语义（name = mdf 材质名；grooming 贴图 =
  该材质 FurFlowMap / UDIM_FurFlowMap 槽的路径，见 docs 交叉验证）。
* 语义仍未知：`+0x0C unkn` 的含义；`unknownFlags` 是 1 个标志还是 2 个；
  v4（RE4）的 80 字节 entry 未实测。

## 用法

  python tools/re_rise/sfur.py inspect <file.sfur.5> [--json]
  python tools/re_rise/sfur.py dump <file.sfur.5> <out.json>
  python tools/re_rise/sfur.py scan <dir> [--json]

兼容：`parse(path)` 保留旧版工具的返回结构（bake_materials.py 在用）。
"""

from __future__ import annotations

import json
import os
import struct
import sys

MAGIC = b"SFUR"
MAGIC_U32 = 0x52554653  # b"SFUR" little-endian
HEADER_SIZE = 0x18
ENTRY_SIZE = 0x48        # version >= 5
ENTRY_SIZE_V4 = 80       # version < 5（未实测，按插件源码）
SUPPORTED_VERSIONS = (4, 5)

SHELL_THIN_TYPES = {0: "Ascending", 1: "Descending", 2: "Intermediate"}
TEX_COORD_TYPES = {0: "UV Primary", 1: "UV Secondary"}


def _u8(b, o):
    return b[o]


def _u16(b, o):
    return struct.unpack_from("<H", b, o)[0]


def _u32(b, o):
    return struct.unpack_from("<I", b, o)[0]


def _u64(b, o):
    return struct.unpack_from("<Q", b, o)[0]


def _f32(b, o):
    return struct.unpack_from("<f", b, o)[0]


def _utf16le(b, o):
    """从 o 读到 0x0000 终止的 UTF-16LE 字符串；返回 (str, 终止符偏移)。"""
    if not o or o < 0 or o + 1 >= len(b):
        return "", o
    p = o
    chars = []
    while p + 1 < len(b):
        c = struct.unpack_from("<H", b, p)[0]
        if c == 0:
            return "".join(chars), p
        chars.append(chr(c))
        p += 2
    return "".join(chars), p


class SfurEntry:
    """一条 ShellFur entry（对应 mdf2 里一个 shell fur 材质）。"""

    FIELDS = (
        "shellCount", "shellThinType", "groomingTexCoordType",
        "shellHeight", "bendRate", "bendRootRate", "normalTransformRate",
        "stiffness", "stiffnessDistribution", "springCoefficient", "damping",
        "gravityForceScale", "directWindForceScale",
    )

    def __init__(self):
        self.index = 0
        self.offset = 0
        self.unkn_offset = None
        self.material_name_offset = 0
        self.grooming_texture_path_offset = 0
        self.material_name = ""
        self.grooming_texture_path = ""
        self.unknown_flags = 0
        self._issues = []

    def to_dict(self):
        d = {"index": self.index, "offset": self.offset}
        for k in self.FIELDS:
            d[k] = getattr(self, k)
        d.update({
            "shellThinTypeName": SHELL_THIN_TYPES.get(self.shellThinType, "Unknown(%d)" % self.shellThinType),
            "groomingTexCoordTypeName": TEX_COORD_TYPES.get(self.groomingTexCoordType,
                                                            "Unknown(%d)" % self.groomingTexCoordType),
            "isForceTwoSide": self.isForceTwoSide,
            "isForceAlphaTest": self.isForceAlphaTest,
            "unknownFlags": self.unknown_flags,
            "materialNameOffset": self.material_name_offset,
            "groomingTexturePathOffset": self.grooming_texture_path_offset,
            "materialName": self.material_name,
            "groomingTexturePath": self.grooming_texture_path,
        })
        if self.unkn_offset is not None:
            d["unknOffset"] = self.unkn_offset
        if self._issues:
            d["issues"] = list(self._issues)
        return d


class Sfur:
    def __init__(self, path=None, data=None):
        if data is None:
            with open(path, "rb") as f:
                data = f.read()
        self.data = data
        self.path = path
        self.issues = []
        self.strings_exact = None  # True/False/None（None = 无法判定）
        self._parse()

    # ------------------------------------------------------------------ parse
    def _issue(self, msg):
        self.issues.append(msg)

    def _read_entry(self, off):
        b = self.data
        e = SfurEntry()
        e.offset = off
        e.shellCount = _u32(b, off + 0x00)
        e.shellThinType = _u32(b, off + 0x04)
        e.groomingTexCoordType = _u32(b, off + 0x08)
        e.shellHeight = _f32(b, off + 0x0C)
        e.bendRate = _f32(b, off + 0x10)
        e.bendRootRate = _f32(b, off + 0x14)
        e.normalTransformRate = _f32(b, off + 0x18)
        e.stiffness = _f32(b, off + 0x1C)
        e.stiffnessDistribution = _f32(b, off + 0x20)
        e.springCoefficient = _f32(b, off + 0x24)
        e.damping = _f32(b, off + 0x28)
        e.gravityForceScale = _f32(b, off + 0x2C)
        e.directWindForceScale = _f32(b, off + 0x30)
        e.isForceTwoSide = bool(_u8(b, off + 0x34))
        e.isForceAlphaTest = bool(_u8(b, off + 0x35))
        e.unknown_flags = _u16(b, off + 0x36)
        p = off + 0x38
        if self.version < 5:  # version 4（RE4）：多一个 u64，未实测
            e.unkn_offset = _u64(b, p)
            p += 8
        e.material_name_offset = _u64(b, p)
        e.grooming_texture_path_offset = _u64(b, p + 8)
        e.material_name, _ = _utf16le(b, e.material_name_offset)
        e.grooming_texture_path, _ = _utf16le(b, e.grooming_texture_path_offset)
        return e

    def _parse(self):
        b = self.data
        if len(b) < HEADER_SIZE:
            raise ValueError("文件太小（%d 字节），不是 .sfur" % len(b))
        if b[:4] != MAGIC:
            raise ValueError("不是 .sfur（magic=%r，期望 b'SFUR'）" % b[:4])

        self.version = _u32(b, 4)
        self.mat_count = _u32(b, 8)
        self.unkn = _u32(b, 0x0C)
        self.tbl_offset = _u64(b, 0x10)
        self.entry_size = ENTRY_SIZE if self.version >= 5 else ENTRY_SIZE_V4

        if self.version not in SUPPORTED_VERSIONS:
            self._issue("version=%d 未实测（支持 %r），字段布局可能不同"
                        % (self.version, SUPPORTED_VERSIONS))
        if self.unkn != 0:
            self._issue("+0x0C unkn 期望 0，实为 %#x（该字段语义未知）" % self.unkn)
        if self.tbl_offset != HEADER_SIZE:
            self._issue("+0x10 tblOffset 期望 0x%X，实为 0x%X"
                        % (HEADER_SIZE, self.tbl_offset))

        tbl_end = self.tbl_offset + 8 * self.mat_count
        if tbl_end > len(b):
            raise ValueError("偏移表越界：%d 条 × 8 + 0x%X > 文件 %d"
                             % (self.mat_count, self.tbl_offset, len(b)))
        self.entry_offsets = [_u64(b, self.tbl_offset + 8 * i)
                              for i in range(self.mat_count)]

        self.entries = []
        prev_end = None
        for i, off in enumerate(self.entry_offsets):
            if off + self.entry_size > len(b):
                self._issue("entry[%d] 越界（0x%X+0x%X > %d）"
                            % (i, off, self.entry_size, len(b)))
                break
            e = self._read_entry(off)
            e.index = i
            if prev_end is None:
                if off != tbl_end:
                    e._issues.append("首条 entry 偏移 0x%X ≠ 表尾 0x%X" % (off, tbl_end))
            elif off != prev_end:
                e._issues.append("与上一条不连续（期望 0x%X，实为 0x%X）" % (prev_end, off))
            prev_end = off + self.entry_size
            self.entries.append(e)

        self.strings_start = (self.entry_offsets[-1] + self.entry_size
                              if self.entry_offsets else tbl_end)
        self._validate_strings()

    def _validate_strings(self):
        """按实测的「逐条写出 + 偏移去重」模型重建字符串区并校验。"""
        b = self.data
        pos = self.strings_start
        first_seen = {}     # 非空字符串 -> 首次出现偏移
        first_empty_name = None
        exact = True

        def check(e, field, txt, off, own_slot):
            nonlocal exact
            if txt == "":
                if field == "name":
                    # 游戏：指向本条自己的槽；插件写入器可能去重指向首个空槽
                    ok = off == own_slot or (first_empty_name is not None and off == first_empty_name)
                else:
                    ok = (off == 0)
            else:
                want = first_seen.setdefault(txt, own_slot)
                ok = (off == want)
            if not ok:
                exact = False
                e._issues.append("%s 偏移 0x%X 不符合实测字符串模型（期望 %r）"
                                 % (field, off, (first_seen.get(txt, own_slot), 0)
                                    if txt else (own_slot, 0)))
            return ok

        for e in self.entries:
            own = pos
            check(e, "name", e.material_name, e.material_name_offset, own)
            if e.material_name == "" and first_empty_name is None:
                first_empty_name = pos
            pos += 2 * (len(e.material_name) + 1)

            own = pos
            check(e, "groomingTexturePath", e.grooming_texture_path,
                  e.grooming_texture_path_offset, own)
            pos += 2 * (len(e.grooming_texture_path) + 1)

        self.data_end = pos
        self.strings_exact = exact
        self.trailing_bytes = len(b) - pos
        if self.trailing_bytes < 0:
            self._issue("字符串区重建越过文件尾（文件短 %d 字节）" % -self.trailing_bytes)
            self.trailing_bytes = 0
        elif self.trailing_bytes:
            self._issue("文件尾有 %d 字节不符合字符串模型" % self.trailing_bytes)

    # ------------------------------------------------------------------ 输出
    def summary(self):
        return {
            "file": self.path,
            "size": len(self.data),
            "version": self.version,
            "matCount": self.mat_count,
            "unkn": self.unkn,
            "tblOffset": self.tbl_offset,
            "entrySize": self.entry_size,
            "stringsStart": self.strings_start,
            "dataEnd": self.data_end,
            "trailingBytes": self.trailing_bytes,
            "stringsExact": self.strings_exact,
            "issues": list(self.issues),
            "entries": [e.to_dict() for e in self.entries],
        }

    def entries_simple(self):
        return [{"index": e.index, "name": e.material_name,
                 "tex": e.grooming_texture_path,
                 "shellCount": e.shellCount} for e in self.entries]


# ------------------------------------------------------------- 旧 API 兼容层
def parse(path):
    """兼容旧版工具的返回结构（bake_materials.py 的 `_load_sfur` 在用）。

    旧键名映射：count→matCount、resource→groomingTexturePath、
    field_count→shellCount、param→shellHeight（旧脚本猜的两个字段恰好是这两个）。
    """
    s = Sfur(path)
    return {
        "version": s.version,
        "count": s.mat_count,
        "entries": [{
            "index": e.index,
            "offset": e.offset,
            "field_count": e.shellCount,
            "param": e.shellHeight,
            "name": e.material_name,
            "resource": e.grooming_texture_path,
        } for e in s.entries],
    }


# ---------------------------------------------------------------- scan / 统计
def iter_sfur_files(root):
    for dirpath, _dirnames, filenames in os.walk(root):
        for fn in filenames:
            if ".sfur." in fn:
                yield os.path.join(dirpath, fn)


def scan(root, verbose=True):
    files = sorted(iter_sfur_files(root))
    total = 0
    ok = 0
    fail = []
    versions = {}
    mat_counts = {}
    field_values = {k: {} for k in SfurEntry.FIELDS}
    flags = {True: 0, False: 0}
    alpha_flags = {True: 0, False: 0}
    unknown_flags_hist = {}
    empty_names = 0
    empty_tex = 0
    parts_break = 0
    strings_exact = 0
    issues = {}
    trailing = {}
    for p in files:
        total += 1
        try:
            s = Sfur(p)
        except Exception as ex:  # noqa: BLE001
            fail.append((p, str(ex)))
            continue
        ok += 1
        versions[s.version] = versions.get(s.version, 0) + 1
        mat_counts[s.mat_count] = mat_counts.get(s.mat_count, 0) + 1
        if s.strings_exact:
            strings_exact += 1
        trailing[s.trailing_bytes] = trailing.get(s.trailing_bytes, 0) + 1
        for e in s.entries:
            for k in SfurEntry.FIELDS:
                v = getattr(e, k)
                if isinstance(v, float):
                    v = round(v, 6)
                field_values[k][v] = field_values[k].get(v, 0) + 1
            flags[e.isForceTwoSide] = flags.get(e.isForceTwoSide, 0) + 1
            alpha_flags[e.isForceAlphaTest] = alpha_flags.get(e.isForceAlphaTest, 0) + 1
            unknown_flags_hist[e.unknown_flags] = unknown_flags_hist.get(e.unknown_flags, 0) + 1
            if not e.material_name:
                empty_names += 1
            if not e.grooming_texture_path:
                empty_tex += 1
            elif "PartsBreak" in e.grooming_texture_path:
                parts_break += 1
        for msg in s.issues:
            issues[msg] = issues.get(msg, 0) + 1
    res = {
        "root": root,
        "files": total,
        "parsed": ok,
        "failed": fail,
        "versions": versions,
        "matCounts": dict(sorted(mat_counts.items())),
        "entryCount": sum(field_values["shellCount"].values()),
        "fieldValueHistograms": {k: dict(sorted(v.items())) for k, v in field_values.items()},
        "isForceTwoSide": {str(k): v for k, v in flags.items()},
        "isForceAlphaTest": {str(k): v for k, v in alpha_flags.items()},
        "unknownFlagsHistogram": dict(sorted(unknown_flags_hist.items())),
        "emptyMaterialNames": empty_names,
        "emptyGroomingPaths": empty_tex,
        "partsBreakGroomingPaths": parts_break,
        "stringsExactFiles": strings_exact,
        "trailingBytesHistogram": dict(sorted(trailing.items())),
        "issues": issues,
    }
    if verbose:
        print("scan %s" % root)
        print("  files=%d parsed=%d failed=%d" % (total, ok, len(fail)))
        print("  versions=%s  matCounts=%s" % (versions, res["matCounts"]))
        print("  entries=%d  stringsExactFiles=%d/%d  trailing=%s"
              % (res["entryCount"], strings_exact, ok, res["trailingBytesHistogram"]))
        print("  emptyMaterialNames=%d emptyGroomingPaths=%d partsBreak=%d"
              % (empty_names, empty_tex, parts_break))
        print("  isForceTwoSide=%s isForceAlphaTest=%s unknownFlags=%s"
              % (res["isForceTwoSide"], res["isForceAlphaTest"],
                 res["unknownFlagsHistogram"]))
        for k in SfurEntry.FIELDS:
            hist = res["fieldValueHistograms"][k]
            top = sorted(hist.items(), key=lambda kv: -kv[1])[:5]
            print("  %-24s distinct=%-3d top=%s" % (k, len(hist), top))
        for msg, n in sorted(issues.items(), key=lambda kv: -kv[1])[:10]:
            print("  ! %d× %s" % (n, msg))
        for p, err in fail[:10]:
            print("  FAIL %s: %s" % (p, err))
    return res


def main(argv=None):
    try:  # Windows 控制台默认 GBK
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        pass
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        print(__doc__)
        return 1
    cmd = argv[0]
    if cmd == "inspect":
        if len(argv) < 2:
            print(__doc__)
            return 1
        s = Sfur(argv[1])
        if "--json" in argv:
            print(json.dumps(s.summary(), ensure_ascii=False, indent=1))
            return 0
        sm = s.summary()
        print("file      : %s" % sm["file"])
        print("size      : %d   version=%d   matCount=%d"
              % (sm["size"], sm["version"], sm["matCount"]))
        print("layout    : header=0x%X tbl=0x%X entrySize=0x%X strings=0x%X end=0x%X trailing=%d"
              % (HEADER_SIZE, sm["tblOffset"], ENTRY_SIZE,
                 sm["stringsStart"], sm["dataEnd"], sm["trailingBytes"]))
        if sm["issues"]:
            for msg in sm["issues"]:
                print("  ! %s" % msg)
        else:
            print("  [OK] 布局与 270 个实测样本完全一致，无未解释字节")
        if sm["stringsExact"] is False:
            print("  ! 字符串区不符合实测模型（可能是其它写入器，见下方逐条)")
        for e in sm["entries"]:
            print("  [%d] @0x%04X shellCount=%-3d thinType=%d(%s) texCoord=%d(%s)"
                  % (e["index"], e["offset"], e["shellCount"], e["shellThinType"],
                     e["shellThinTypeName"], e["groomingTexCoordType"],
                     e["groomingTexCoordTypeName"]))
            print("      shellHeight=%.5g bendRate=%.5g bendRootRate=%.5g normalXform=%.5g"
                  % (e["shellHeight"], e["bendRate"], e["bendRootRate"],
                     e["normalTransformRate"]))
            print("      stiffness=%.5g stiffDist=%.5g spring=%.5g damping=%.5g"
                  % (e["stiffness"], e["stiffnessDistribution"],
                     e["springCoefficient"], e["damping"]))
            print("      gravityScale=%.5g windScale=%.5g twoSide=%s alphaTest=%s unkFlags=%d"
                  % (e["gravityForceScale"], e["directWindForceScale"],
                     e["isForceTwoSide"], e["isForceAlphaTest"], e["unknownFlags"]))
            print("      materialName : %s" % (e["materialName"] or "(空)"))
            print("      groomingTex  : %s" % (e["groomingTexturePath"] or "(无)"))
            for msg in e.get("issues", []):
                print("      ! %s" % msg)
        return 0
    if cmd == "dump":
        if len(argv) < 3:
            print(__doc__)
            return 1
        s = Sfur(argv[1])
        with open(argv[2], "w", encoding="utf-8") as f:
            json.dump(s.summary(), f, ensure_ascii=False, indent=1)
        print("WROTE %s | matCount=%d" % (argv[2], s.mat_count))
        return 0
    if cmd == "scan":
        if len(argv) < 2:
            print(__doc__)
            return 1
        res = scan(argv[1], verbose="--json" not in argv)
        if "--json" in argv:
            print(json.dumps(res, ensure_ascii=False, indent=1, default=str))
        return 0
    print(__doc__)
    return 1


if __name__ == "__main__":
    sys.exit(main())
