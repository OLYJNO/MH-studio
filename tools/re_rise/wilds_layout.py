"""Resolve Wilds character inputs shared by pak extraction and model conversion.

The original converter only handled large monsters under ``ch90``.  Other
character families use the same layout with a different top directory
(``ch91`` for small monsters, ``ch07`` for the normal Seikret).  ``char_cls``
defaults to ``ch90`` so existing callers and caches keep working.
"""

from pathlib import Path
import re

# MHWS 导出 GLB 时把游戏贴图转成 PNG 缓存到 <workspace>/texcache/wilds/ 下；
# 旧版 <workspace>/模型/wilds/ 只用于一次性迁移复用，不再写入。
TEXTURE_CACHE_DIR = "texcache"


def resolve_stm_root(directory):
    if not directory or not str(directory).strip():
        raise ValueError("请先保存解包目录")
    flat = Path(directory).resolve()
    nested = flat / "natives" / "STM"

    def has_content(path):
        return any((path / part).is_dir() for part in ("Art", "streaming", "motion"))

    flat_content, nested_content = has_content(flat), has_content(nested)
    if flat_content and nested_content:
        raise ValueError(f"同时发现平铺与 natives/STM 布局：{flat} 与 {nested}。请选择明确的 STM 内容目录")
    return nested if nested_content or (not flat_content and nested.is_dir()) else flat


def normalize_char_class(char_cls="ch90"):
    cls = str(char_cls or "ch90").strip().lower()
    if not re.fullmatch(r"ch\d{2,3}", cls):
        raise ValueError(f"无效角色模型分类：{char_cls!r}")
    return cls


def _stem(cid, subdir, char_cls="ch90"):
    base = f"{normalize_char_class(char_cls)}_{cid}"
    return base if subdir == "0000" else f"{base}_{subdir}"


def ch90_inputs(cid, stm_root, workspace, subdir="0000", char_cls="ch90"):
    subdir = str(subdir or "0000")
    cls = normalize_char_class(char_cls)
    directory = Path("Art", "Model", "Character", cls, cid, subdir)
    base = f"{cls}_{cid}_{subdir}"
    workspace = Path(workspace)
    # 变体（0000 / 5000）各自一份材质 JSON 与贴图目录；0000 沿用历史文件名，
    # 已有 001/005/008/082/150/156 的缓存不受影响。
    suffix = "" if subdir == "0000" else f"_{subdir}"
    if cls == "ch90":
        mdf_name = f"mdf_{cid}{suffix}_v66.json"
        texture_name = f"ch90_{cid}{suffix}_textures"
        params_name = f"params_{cid}{suffix}_from_user3.json"
    else:
        # Non-ch90 caches must not collide with a ch90 model sharing the same
        # numeric id (for example ch90/150 and ch91/150).
        mdf_name = f"mdf_{cls}_{cid}_{subdir}_v66.json"
        texture_name = f"{cls}_{cid}_{subdir}_textures"
        params_name = f"params_{cls}_{cid}_{subdir}_from_user3.json"
    return {
        "art": Path(stm_root) / directory / f"{base}.mesh.241111606",
        "stream": Path(stm_root) / "streaming" / directory / f"{base}.mesh.241111606",
        "mdf": workspace / ".tmp" / mdf_name,
        "textures": workspace / TEXTURE_CACHE_DIR / "wilds" / texture_name,
        "params": workspace / ".tmp" / params_name,
        "chain": Path(stm_root) / directory / f"{base}.chain2.14",
    }


def missing_ch90_inputs(inputs):
    names = {"art": "Art 侧 mesh", "stream": "streaming 侧 mesh", "mdf": "材质 JSON"}
    missing = [label for key, label in names.items() if not inputs[key].is_file()]
    if not inputs["textures"].is_dir():
        missing.append("贴图目录")
    return missing


def ch90_source_dirs(cid, stm_root, subdir="0000", char_cls="ch90"):
    """原始解包里的模型目录（Art 侧 / streaming 侧），供自动准备材质与贴图。"""
    subdir = str(subdir or "0000")
    cls = normalize_char_class(char_cls)
    directory = Path("Model", "Character", cls, cid, subdir)
    root = Path(stm_root)
    return {
        "art_dir": root / "Art" / directory,
        "stream_dir": root / "streaming" / "Art" / directory,
        "art_tex": root / "Art" / directory / "textures",
        "stream_tex": root / "streaming" / "Art" / directory / "textures",
    }


def find_mdf2(stm_root, cid, subdir="0000", char_cls="ch90"):
    """找模型主 mdf2（<char_cls>_<cid>_<subdir>.mdf2.*）。"""
    cls = normalize_char_class(char_cls)
    dirs = ch90_source_dirs(cid, stm_root, subdir, cls)
    base = f"{cls}_{cid}_{subdir}"
    for folder in (dirs["art_dir"], dirs["stream_dir"]):
        if not folder.is_dir():
            continue
        hits = sorted(folder.glob(f"{base}.mdf2.*"))
        if hits:
            return hits[0]
        hits = sorted(folder.glob("*.mdf2.*"))
        if hits:
            return hits[0]
    return None
