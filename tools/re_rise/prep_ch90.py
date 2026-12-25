#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""为 ch90 转换自动准备中间输入（材质 JSON + 贴图 PNG 目录）。

转换器（convert_batch.py / bake_materials.py）要求两份预生成输入：
  1. `.tmp/mdf_<cid>[_<subdir>]_v66.json` —— 材质名 / 贴图槽 / flags
  2. `texcache/wilds/ch90_<cid>[_<subdir>]_textures/` —— 按槽路径匹配的 PNG

以前这两样靠 Blender 脚本 + 手工批量转换准备，只覆盖了少数模型；这里直接从
解包目录（`Art/.../mdf2.45` + `streaming/.../textures/*.tex`）现场生成，
每个模型只做一次（结果落盘缓存，下次转换直接命中）。

用法：
  python tools/re_rise/prep_ch90.py <cid> <stm_root> [--workspace DIR] [--subdir 0000]
"""
import argparse
import json
import os
import shutil
import sys
from pathlib import Path

_TOOLS = Path(__file__).resolve().parent
if str(_TOOLS) not in sys.path:
    sys.path.insert(0, str(_TOOLS))

from wilds_layout import TEXTURE_CACHE_DIR, ch90_inputs, ch90_source_dirs, find_mdf2  # noqa: E402
import mdf2json  # noqa: E402
import convert_textures  # noqa: E402


def _atomic_write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=1)
    os.replace(tmp, path)


def _resolve_tex(stm_root, rel):
    """mdf 里的贴图路径 → 实际 .tex.xxx 文件（没有返回 None）。"""
    rel = str(rel or "").replace("\\", "/").lstrip("/")
    if not rel:
        return None
    base = Path(stm_root) / rel
    if base.is_file():
        return base
    direct = base.parent / (base.name + ".241106027")
    if direct.is_file():
        return direct
    if base.parent.is_dir() and base.name:
        hits = sorted(base.parent.glob(base.name + ".*"))
        for hit in hits:
            if hit.is_file():
                return hit
    return None


def _copy_shared_pngs(tex_out, stems, workspace):
    """共享贴图（MasterMaterial / 全局噪声等）从已有贴图目录里找同名 png 补进来。"""
    missing = [s for s in stems if not (tex_out / (s + ".png")).is_file()]
    if not missing:
        return []
    # 新目录优先；旧版 模型/wilds 只读兼容（已有旧缓存可直接复用共享图）
    roots = [Path(workspace) / TEXTURE_CACHE_DIR / "wilds", Path(workspace) / "模型" / "wilds"]
    copied = []
    index = {}
    for root in roots:
        if not root.is_dir():
            continue
        for png in root.glob("*_textures/**/*.png"):
            if png.parent.parent == tex_out or png.parent == tex_out:
                continue
            index.setdefault(png.name.lower(), png)
    if not index:
        return copied
    for stem in missing:
        hit = index.get((stem + ".png").lower())
        if hit:
            shutil.copy2(hit, tex_out / (stem + ".png"))
            copied.append(stem)
    return copied


def prepare(cid, stm_root, workspace, subdir="0000", log=print, char_cls="ch90"):
    """确保材质 JSON 与贴图目录存在；返回 {ok, generated, warnings}。"""
    cid = str(cid).strip()
    subdir = str(subdir or "0000")
    workspace = Path(workspace)
    stm_root = Path(stm_root)
    inputs = ch90_inputs(cid, stm_root, workspace, subdir, char_cls)
    report = {"ok": True, "generated": [], "warnings": []}
    rows = None

    # ---- 1) 材质 JSON ----
    # 早先自动生成器写出的 flags 会把 082/046 的 OPAQUE 误判成 MASK。若缓存里
    # 有非空 flags，视为旧版坏缓存并重新生成；历史正常缓存 flags 为空。
    stale_mdf = False
    if inputs["mdf"].is_file():
        try:
            rows = json.loads(Path(inputs["mdf"]).read_text(encoding="utf-8"))
            stale_mdf = any(isinstance(row, dict) and bool(row.get("flags")) for row in rows)
        except (OSError, ValueError):
            rows = None
            stale_mdf = True
    if not inputs["mdf"].is_file() or stale_mdf:
        mdf2 = find_mdf2(stm_root, cid, subdir, char_cls)
        if mdf2 is None:
            report["ok"] = False
            report["warnings"].append("找不到 mdf2（%s）" % (
                ch90_source_dirs(cid, stm_root, subdir, char_cls)["art_dir"]))
            return report
        try:
            rows = mdf2json.read_mdf2(str(mdf2))
        except (OSError, ValueError, IndexError) as exc:
            report["ok"] = False
            hint = ("（该文件无读取权限；请换一个新的解包目录重新解包，"
                    "或在 Windows 中修复文件权限）" if isinstance(exc, PermissionError) else "")
            report["warnings"].append("材质解析失败：%s%s" % (exc, hint))
            return report
        _atomic_write_json(inputs["mdf"], mdf2json.bake_json(rows))
        report["generated"].append("mdf")
        log("[prep] 已生成材质 JSON：%s（%d 个材质）" % (inputs["mdf"], len(rows)))

    # ---- 2) 贴图目录 ----
    tex_out = Path(inputs["textures"])
    have_png = tex_out.is_dir() and any(tex_out.glob("*.png"))
    # 旧版把贴图缓存放在 模型/wilds/ 下：存在旧缓存时复制到新目录复用（不再写入旧目录）
    legacy_tex = Path(workspace) / "模型" / "wilds" / tex_out.name
    if not have_png and legacy_tex.is_dir() and any(legacy_tex.glob("*.png")):
        try:
            tex_out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(legacy_tex, tex_out, dirs_exist_ok=True)
            report["generated"].append("textures-from-legacy")
            log("[prep] 复用旧版贴图缓存：%s → %s" % (legacy_tex, tex_out))
            have_png = tex_out.is_dir() and any(tex_out.glob("*.png"))
        except OSError as exc:
            report["warnings"].append("复用旧版贴图缓存失败：%s" % exc)
    if not have_png:
        dirs = ch90_source_dirs(cid, stm_root, subdir, char_cls)
        extra = []
        if rows:
            for row in rows:
                for slot in row.get("tex") or ():
                    hit = _resolve_tex(stm_root, slot.get("path"))
                    if hit is not None:
                        extra.append(str(hit))
        sources = [str(dirs["stream_tex"]), str(dirs["art_tex"])]
        if not any(os.path.isdir(d) for d in sources) and not extra:
            report["ok"] = False
            report["warnings"].append("找不到原始贴图（解包时需勾选「贴图」）")
            return report
        log("[prep] 转换贴图（首次较慢）→ %s" % tex_out)
        stats = convert_textures.convert_dirs(sources, str(tex_out), extra_files=extra)
        report["generated"].append("textures")
        report["textureStats"] = stats
        if not stats.get("ok"):
            report["ok"] = False
            report["warnings"].append(stats.get("error") or "贴图转换失败")
            return report
    # 共享贴图兜底（MasterMaterial 等不在模型目录里，解包可能没带）
    if rows:
        stems = []
        for row in rows:
            for slot in row.get("tex") or ():
                name = os.path.basename(str(slot.get("path") or ""))
                if name.lower().endswith(".tex"):
                    name = name[:-4]
                if name:
                    stems.append(name)
        copied = _copy_shared_pngs(tex_out, sorted(set(stems)), workspace)
        if copied:
            report["generated"].append("shared-textures")
            log("[prep] 复用已有共享贴图 %d 张：%s" % (len(copied), ", ".join(copied[:4])))
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cid")
    parser.add_argument("stm_root")
    parser.add_argument("--workspace", default=str(_TOOLS.parents[1]))
    parser.add_argument("--subdir", default="0000")
    parser.add_argument("--char", default="ch90", help="角色模型分类，如 ch90 / ch91 / ch07")
    args = parser.parse_args(argv)
    rep = prepare(args.cid, args.stm_root, args.workspace, args.subdir, char_cls=args.char)
    print(json.dumps(rep, ensure_ascii=False))
    return 0 if rep.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())
