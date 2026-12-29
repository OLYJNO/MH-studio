#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""RE Engine `.mdf2` → bake_materials.py 需要的 mdf JSON（纯 Python，零外部依赖）。

支持 Rise（v13~v30）与 Wilds（v31~v50，实测 v45）：材质名 / mmtr / 贴图槽 / 属性块。
字段布局按 RE-Mesh-Editor 的 file_re_mdf.py 核对（只当格式参考，不复制代码）：
  - 头部 16 字节：magic(u32=4605005) version(u16) materialCount(u16) flags(u64)
  - 材质表项：v<19 64B / v>=19 80B / v>=31 100B / v>=51 108B
  - 贴图绑定：v>=13 32B（typeOff u64, 两个 hash u32, pathOff u64, 8B 未知）
  - 属性项：24B（nameOff u64, 两个 hash u32, dataOff i32, paramCount u16, flag u16）

用法：
  python tools/re_rise/mdf2json.py <mdf2> <out.json>     导出 bake_materials JSON
  python tools/re_rise/mdf2json.py <mdf2> --inspect       打印摘要
"""

import json
import re
import struct
import sys

MDF_MAGIC = 4605005


def is_volume_emit(row):
    template = (row.get("mmtr") or "").replace("\\", "/").rsplit("/", 1)[-1]
    return template.lower() == "simple_volumeblend_emit_viewoffset.mmtr"


def is_hair_card(row):
    """Use dedicated Hair templates only with an enabled overlay, never skin names alone."""
    name = row.get("materialName") or row.get("name") or ""
    if re.search(r"(?:^|_)(?:hair|feather[0-9]*)(?:_|$)", name, re.I):
        return True
    # Keep shell fur on its separate binary coverage path.
    return ("fur" not in name.lower()
            and (row.get("props") or {}).get("UseHairOverMap") == 1
            and (row.get("mmtr") or "").lower().endswith("base_atos_fx_vfx_hair.mmtr"))


def hair_over_color(row, path):
    """Shared UV and tint gate for non-placeholder HairOverMap colour textures."""
    return (is_hair_card(row) and (row.get("props") or {}).get("UseHairOverMap") == 1
            and bool(re.search(r"_alb[ad]?\.(?:tex|png)$", path or "", re.I)))

_FLAG_BITS = (
    "BaseTwoSideEnable", "BaseAlphaTestEnable", "ShadowCastDisable", "VertexShaderUsed",
    "EmissiveUsed", "TessellationEnable", "EnableIgnoreDepth", "AlphaMaskUsed",
    "ForcedTwoSideEnable", "TwoSideEnable", "TransparentZPostPassEnable",
)


def _u16(b, o):
    return struct.unpack_from("<H", b, o)[0]


def _u32(b, o):
    return struct.unpack_from("<I", b, o)[0]


def _i32(b, o):
    return struct.unpack_from("<i", b, o)[0]


def _u64(b, o):
    return struct.unpack_from("<Q", b, o)[0]


def _utf16(b, off):
    if not off or off + 2 > len(b):
        return ""
    end = off
    while end + 1 < len(b) and b[end:end + 2] != b"\x00\x00":
        end += 2
    return b[off:end].decode("utf-16le", errors="replace")


def decode_flags(value):
    """把 MDFFlags 位域解成 bake_materials 认的布尔字典（1/0）。"""
    flags = {}
    for bit, name in enumerate(_FLAG_BITS):
        flags[name] = (value >> bit) & 1
    # bits 11..15 TessFactor, 16..23 PhongFactor —— 数值项，bake 不用
    flags["RoughTransparentEnable"] = (value >> 24) & 1
    flags["ForcedAlphaTestEnable"] = (value >> 25) & 1
    flags["AlphaTestEnable"] = (value >> 26) & 1
    return flags


def _material_entry_size(version):
    if version >= 51:
        return 108
    if version >= 31:
        return 100
    if version >= 19:
        return 80
    return 64


def _version_of(path):
    """mdf2 的格式版本在文件名后缀里（`.mdf2.45` → 45），头部 u16 不是版本。

    实测 Wilds 的 mdf2.45 头部 version 字段是 1（Rise 的 .mdf2.23 可能是 23）。
    后缀解析不到时回落到头部字段。
    """
    tail = str(path).rsplit(".", 1)[-1]
    if tail.isdigit():
        return int(tail, 10)
    try:
        with open(path, "rb") as f:
            head = f.read(8)
        return _u16(head, 4)
    except OSError:
        return 45


def read_mdf2(path):
    """解析 mdf2 → [{name, mmtr, tex:[{type,path}], flags:{...}, props:{...}}]。"""
    with open(path, "rb") as f:
        b = f.read()
    if len(b) < 16 or _u32(b, 0) != MDF_MAGIC:
        raise ValueError("不是 mdf2 文件（magic=%#x）：%s" % (_u32(b, 0), path))
    version = _version_of(path)
    count = _u16(b, 6)
    size = _material_entry_size(version)
    out = []
    for i in range(count):
        off = 16 + i * size
        if off + size > len(b):
            break
        name_off = _u64(b, off)
        prop_block = _i32(b, off + 12)
        prop_count = _i32(b, off + 16)
        tex_count = _i32(b, off + 20)
        p = off + 24
        if version >= 19:
            p += 8                     # GPBFBufferNameCount / PathCount
        if version >= 31:
            p += 4                     # bakeTextureArraySize
        shader_type = _i32(b, p)
        flags_raw = _i32(b, p + 4)
        p += 8
        if version >= 31:
            p += 8                     # flagsB / shaderLODNum
        if version >= 51:
            p += 8                     # ver51 unknown offset
        prop_headers = _u64(b, p)
        tex_headers = _u64(b, p + 8)
        p += 16
        if version >= 19:
            p += 8                     # GPUBufferOffset
        prop_data = _u64(b, p)
        mmtr_off = _u64(b, p + 8)
        item = {
            "name": _utf16(b, name_off),
            "mmtr": _utf16(b, mmtr_off),
            "tex": [],
            "flags": {},
            "props": {},
        }
        # 贴图槽
        tex_size = 32 if version >= 13 else 24
        for t in range(max(0, tex_count)):
            t_off = tex_headers + t * tex_size
            if t_off + tex_size > len(b):
                break
            type_off = _u64(b, t_off)
            path_off = _u64(b, t_off + 16)
            item["tex"].append({"type": _utf16(b, type_off), "path": _utf16(b, path_off)})
        # 属性块（值都是 float32 数组）
        for k in range(max(0, prop_count)):
            h_off = prop_headers + k * 24
            if h_off + 24 > len(b):
                break
            pname = _utf16(b, _u64(b, h_off))
            if version in (23, 45):
                # 名称指针后有两个哈希。+12 是第二个哈希，并非值偏移。
                poff, pcount = struct.unpack_from("<IH", b, h_off + 16)
                if not (0 < pcount <= 16 and poff + 4 * pcount <= prop_block):
                    continue
            else:
                poff = _i32(b, h_off + 12)
                pcount = _u16(b, h_off + 16)
            if not pname or poff < 0:
                continue
            voff = prop_data + poff
            if voff + pcount * 4 > len(b):
                continue
            vals = list(struct.unpack_from("<%df" % pcount, b, voff)) if pcount else []
            if pcount == 1:
                item["props"][pname] = vals[0]
            elif pcount > 1:
                item["props"][pname] = [round(v, 6) for v in vals]
        # flags：与参考导出器保持一致（bake_materials 主要按材质名判定 alpha），
        # 只写 set 的位，避免空字典被误当作「全部关闭」以外的语义变化。
        if flags_raw:
            item["flags"] = decode_flags(flags_raw)
        item["shaderType"] = shader_type
        item["propBlockSize"] = prop_block
        if is_volume_emit(item):
            # Preserve exact float bits as well as the readable, rounded vectors.
            item["flagsRaw"] = flags_raw
            if 0 <= prop_block <= len(b) - prop_data:
                item["parameterBlockHex"] = b[prop_data:prop_data + prop_block].hex()
        out.append(item)
    return out


def bake_json(rows):
    """裁剪成 bake_materials 的消费结构。

    这里有意不输出 mdf 的 flags：Wilds 的位域解码尚未跨模型验证，082 会把
    Body/Fin/PB 等多根材质从 OPAQUE 误判成 MASK（ATOS/BaseAlpha 缺失时整块
    消失）。历史 `.tmp/mdf_*_v66.json` 也是不带 flags 的，bake_materials 会
    退回按材质名判断。保留 read_mdf2 的 flags 供诊断，但不让它进入自动准备。
    """
    return [{"name": row["name"], "mmtr": row["mmtr"], "tex": row["tex"],
             **({"mhwsVolumeEmission": row} if is_volume_emit(row) else {}),
             # 直接采用新解析出的 MetalParam 会改变眼睛等无关材质。
             # 自动烘焙保留原有材质参数表，完整属性仍可通过 read_mdf2 读取。
             "flags": {}, "props": {k: v for k, v in row["props"].items()
                                     if k != "MetalParam"}} for row in rows]


def main(argv):
    if len(argv) < 2:
        print(__doc__)
        return 1
    rows = read_mdf2(argv[1])
    if "--inspect" in argv or len(argv) < 3:
        print("materials:", len(rows))
        for row in rows:
            print("  %-48s tex=%d props=%d" % (row["name"], len(row["tex"]), len(row["props"])))
        return 0
    with open(argv[2], "w", encoding="utf-8") as f:
        json.dump(bake_json(rows), f, ensure_ascii=False, indent=1)
    print("WROTE", argv[2], "| materials:", len(rows))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
