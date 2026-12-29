#!/usr/bin/env python3
"""Rise `.mesh` → glTF/glb（P1 最小可用版）。

只做几何 + 骨骼 + 蒙皮 + 材质名（贴图/材质参数在 P1 后续步骤接入）。

用法：
  python tools/re_rise/glb.py export <mesh> <out.glb> [--lod 0]
"""

from __future__ import annotations

import json
import os
import struct
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from mesh import Mesh, VERSION_RE8  # noqa: E402
from mdf import Mdf  # noqa: E402
from tex import Tex  # noqa: E402


def _pad4(n):
    return (4 - (n % 4)) % 4


class BufferBuilder:
    def __init__(self):
        self.data = bytearray()
        self.views = []

    def add(self, arr: bytes, target: int | None = None) -> int:
        self.data.extend(b"\x00" * _pad4(len(self.data)))
        offset = len(self.data)
        self.data.extend(arr)
        view = {"buffer": 0, "byteOffset": offset, "byteLength": len(arr)}
        if target:
            view["target"] = target
        self.views.append(view)
        return len(self.views) - 1


def _accessor(view, comp_type, count, type_, minmax=None):
    acc = {
        "bufferView": view,
        "componentType": comp_type,
        "count": count,
        "type": type_,
    }
    if minmax:
        acc["min"], acc["max"] = minmax
    return acc


def _find_tex(tex_root: str, rel_path: str) -> str | None:
    """mdf 里的路径（enemy/em124/00/mod/x.tex）→ 解包目录里的实体文件。

    RE 引擎的贴图有 streaming 高清版（`natives/stm/streaming/...`，可达 4K）
    和普通 fallback 版（`natives/stm/...`，1K 左右）。游戏实际用 streaming 版，
    所以这里优先找 streaming，找不到再回退普通版。
    """
    import glob
    rel_path = rel_path.lstrip("@")  # mdf 路径可能带 @ 前缀（@enemy/...）
    rel = rel_path.replace("\\", "/").split("/")
    for prefix in (("natives", "stm", "streaming"), ("natives", "stm")):
        base = os.path.join(tex_root, *prefix, *rel)
        hits = glob.glob(base + ".*")
        if hits:
            return hits[0]
    # 兜底：mdf 里可能只有文件名（没有目录），递归搜
    if len(rel) == 1:
        for prefix in (("natives", "stm", "streaming"), ("natives", "stm")):
            base = os.path.join(tex_root, *prefix)
            hits = glob.glob(os.path.join(base, "**", rel[0] + ".*"), recursive=True)
            if hits:
                return hits[0]
    return None


def _decode_tex(tex_path: str) -> tuple[int, int, np.ndarray] | None:
    try:
        t = Tex(tex_path)
        res = t.decode(0)
        if not res:
            return None
        w, h, raw = res
        arr = np.frombuffer(raw, np.uint8).reshape(h, w, 4).copy()
        return w, h, arr
    except (OSError, ValueError) as exc:
        print(f"  ! 纹理解码失败：{tex_path}（{exc}）")
        return None


def _encode_png(arr: np.ndarray, mode: str = "RGBA") -> bytes:
    import io
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(arr, mode).save(buf, "PNG", compress_level=3)
    return buf.getvalue()


def _encode_jpeg(arr: np.ndarray, quality: int = 90) -> bytes:
    import io
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(arr[:, :, :3], "RGB").save(buf, "JPEG", quality=quality, subsampling=0)
    return buf.getvalue()


def _resize_rgba(arr: np.ndarray, size: int, *, packed=False) -> np.ndarray:
    from PIL import Image
    h, w = arr.shape[:2]
    if size <= 0 or max(w, h) <= size:
        return arr
    scale = size / max(w, h)
    nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
    if packed:
        # Pillow premultiplies RGBA. Dielectric and normal X are independent
        # data, not coverage, even where the fourth channel is zero.
        return np.stack([np.asarray(Image.fromarray(channel).resize(
            (nw, nh), Image.Resampling.LANCZOS)) for channel in np.moveaxis(arr, -1, 0)], axis=-1)
    return np.array(Image.fromarray(arr, "RGBA").resize((nw, nh), Image.LANCZOS))


def _fur_shell_inputs(arr, noise, flow, tile, strength, tex_size, comb=False, shell_size=1024):
    """将细毛密度与原始轮廓合并到一张共享图，逐层提高裁切阈值。"""
    from PIL import Image
    if not (np.isscalar(tile) and np.isscalar(strength)
            and 0 < tile <= 16 and 0 <= strength <= 1):
        return None
    # Fibre placement uses its existing grain grid, independent of shell quality.
    limit = 1024 if comb else shell_size
    size = min(limit, tex_size) if tex_size > 0 else limit
    h, w = arr.shape[:2]
    dims = (max(1, round(w * size / max(h, w))), max(1, round(h * size / max(h, w))))

    def coords(count, width, repeat=1):
        return (((np.arange(count) + .5) * repeat / count % 1) * width).astype(int)

    grain = noise[np.ix_(coords(dims[1], noise.shape[0], tile),
                         coords(dims[0], noise.shape[1], tile))][..., 0]
    if comb:
        return {"grain": grain, "flow": flow, "strength": strength, "comb": True}
    rgba = np.array(Image.fromarray(arr).resize(dims, Image.Resampling.BILINEAR))
    # 蓝通道在部分素材中近乎常量，不能代替 FurTex 的毛尖分布。
    mask = np.asarray(Image.fromarray(flow[..., 2]).resize(dims, Image.Resampling.BILINEAR))
    rgba[..., 3] = np.rint(rgba[..., 3].astype(np.float32) * grain * mask / (255 * 255))
    return {"png": _encode_png(rgba), "flow": flow, "strength": strength, "comb": comb}


def _fur_offset(uv, normals, tangents, shell, scale):
    """静态近似，原始切线空间中的梳理方向随蒙皮一起变形。"""
    flow = shell["flow"]
    x, y = ((uv % 1) * flow.shape[1::-1]).astype(int).T
    f = flow[y, x, :3].astype(np.float32) / 255
    lean = (f[:, :2] * 2 - 1) * shell["strength"]
    side = np.cross(normals, tangents[:, :3]) * np.sign(tangents[:, 3:])
    direction = normals + tangents[:, :3] * lean[:, :1] + side * lean[:, 1:]
    return direction * f[:, 2:] * (.065 * scale)


def _material_scale(props, *keys):
    for key in keys:
        value = props.get(key)
        if isinstance(value, (int, float, np.number)) and np.isfinite(value):
            return float(value)
    return 1.0


def _packed_layout(slots):
    # A shared Rise slot can point to either layout. Do not infer it
    # from a monster name, or apply the rule to Wilds NRRO / unknown maps.
    # Lowercase NRMR_NRRTmap belongs to a different (fur) shader path.
    path = (slots.get("NRMR_NRRTMap") or "").lower()
    for layout in ("nrrt", "nrmr"):
        if path.endswith("_" + layout + ".tex"):
            return layout
    return None


def _scale_channel(channel, factor):
    if factor == 1:
        return channel
    return np.clip(np.rint(channel.astype(np.float32) * factor), 0, 255).astype(np.uint8)


def _encode_surface(nr, metal, layout, tex_size, flip_g, rough_scale, metal_scale):
    nr = _resize_rgba(nr, tex_size, packed=True)
    x = nr[:, :, 0 if layout == "nrmr" else 3].astype(np.float32) / 255.0 * 2.0 - 1.0
    y = nr[:, :, 1].astype(np.float32) / 255.0 * 2.0 - 1.0
    if layout == "nrrt":
        # NRRT: signed square of G and inverted A, then +45° about Z.
        a, b = y * np.abs(y), -x * np.abs(x)
        x, y = (a - b) * np.float32(2**-.5), (a + b) * np.float32(2**-.5)
        del a, b
        if not flip_g:
            y = -y
    elif layout == "nrmr":
        # RGB stores the tangent normal directly, A is roughness.
        if not flip_g:
            y = -y
    elif flip_g:
        y = -y  # RE 法线是 DX 约定（G 朝下）→ glTF/OpenGL（G 朝上）
    # Packed source values and filter overshoot can both put XY
    # outside the unit disk. Only project out-of-range normals.
    if layout == "nrmr":
        z = nr[..., 2].astype(np.float32) / 127.5 - 1
        length = np.sqrt(x*x + y*y + z*z)
        np.maximum(length, 1e-6, out=length)
        x /= length
        y /= length
        z /= length
    else:
        xy2 = x*x + y*y
        z = np.sqrt(np.maximum(0, 1 - xy2))
        np.maximum(xy2, 1, out=xy2)
        np.sqrt(xy2, out=xy2)
        x /= xy2
        y /= xy2
    normal = np.stack([(x + 1.0) * 0.5, (y + 1.0) * 0.5, (z + 1.0) * 0.5], axis=-1)
    normal_png = _encode_png((np.clip(normal, 0, 1) * 255).astype(np.uint8), "RGB")
    # glTF G = roughness, B = metallic. Clamp after multiplying.
    mr = np.zeros((nr.shape[0], nr.shape[1], 4), np.uint8)
    rough = nr[..., 3 if layout == "nrmr" else 0]
    mr[..., 1] = _scale_channel(rough, rough_scale) if layout else rough
    if metal is not None:
        if metal.shape != nr.shape[:2]:
            from PIL import Image
            metal = np.asarray(Image.fromarray(metal).resize(
                (nr.shape[1], nr.shape[0]), Image.Resampling.LANCZOS))
        mr[..., 2] = _scale_channel(metal, metal_scale)
    mr[:, :, 3] = 255
    return normal_png, _encode_png(mr)


def _build_material_textures(mdf_path: str, tex_root: str, tex_size: int = 0, jpeg: bool = True,
                             flip_g: bool = False, fur_shells: bool = False, use_alt_uv=False,
                             shell_size: int = 1024):
    """返回 {材质名: {"baseColor": png|None, "alpha": bool, "alphaTest": bool,
    "normal": png|None, "rough": png|None}}。

    - baseColor：无 alpha 且 jpeg=True 用 JPEG(q90)，否则 PNG；
    - 法线/粗糙度：**始终 PNG 无损**（JPEG 会破坏通道精度）；
    - tex_size 限制源贴图长边，0 保留原尺寸。程序生成的壳层另受 shell_size 限制。
    """
    out = {}
    surface_cache = {}
    decoded_textures = {}

    def decode(path):
        if path and path not in decoded_textures:
            if result := _decode_tex(path):
                decoded_textures[path] = result
        return decoded_textures.get(path)

    mdf = Mdf(mdf_path)
    for mat in mdf.materials:
        slots = {t: p for t, p in mat.textures}
        nl = mat.name.lower()
        # 按 mdf flags + 名字判断 alpha 模式：
        # - AlphaTestEnable（bit1）→ MASK（冰晶遮罩）
        # - 名字带 alpha（Alpha_TS / damage_alpha）→ BLEND
        # - 其余（body/damage/eye）→ OPAQUE，即使有 AlphaMap 也不合并
        # Fur 是软边毛丝：MASK(cutoff=.5) 会把 alpha 梯度硬切成大片纸片。
        # 用 BLEND 才能保留 ALPmap 的毛丝透明度（MHR 的 Fur 由 FVM 壳层驱动，
        # 静态 glTF 至少应保留正确的透明毛丝外观）。
        if "fur" in nl:
            alpha_mode = "BLEND"
        elif mat.flags & 0b10:
            alpha_mode = "MASK"
        elif "alpha" in nl:
            alpha_mode = "BLEND"
        else:
            alpha_mode = None
        info = {"baseColor": None, "alpha": False, "alphaTest": alpha_mode == "MASK",
                "alphaMode": alpha_mode, "normal": None, "rough": None}
        # Disp_EC 的全景图用于反射，不能作为 UV 底色。glTF 只近似静态底色和自发光。
        color = mat.props.get("Basecolor")
        emission = mat.props.get("Emissive_intensity", 0)
        if (mat.mmtr.lower().endswith("/disp_ec.mmtr") and slots.get("panoramamap")
                and slots.get("DisplacementMap") and not slots.get("BaseDielectricMap")
                and isinstance(color, tuple) and len(color) == 4 and np.isscalar(emission)
                and np.isfinite(color).all() and np.isfinite(emission)):
            rgb = np.clip(color[:3], 0, 1)
            linear = np.where(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055) ** 2.4)
            info["factor"] = [*linear.tolist(), 1.0]
            info["emission"] = np.clip(linear * emission, 0, 1).tolist()
            out[mat.name] = info
            continue
        # MHR 的 Fur 材质用小写 *map 槽名（ALBDmap / ALPmap / NRMR_NRRTmap），
        # 普通材质用 PascalCase；只认前者会让 fur 材质三种贴图全空、渲染成白毛。
        alb = (slots.get("BaseDielectricMap") or slots.get("AlbedoMap")
               or slots.get("ALBDmap") or slots.get("panoramamap"))
        alp = slots.get("AlphaMap") or slots.get("ALPmap")
        nrrt = (slots.get("NRMR_NRRTMap") or slots.get("NRMR_NRRTmap")
                or slots.get("NormalRoughnessTranslucentMap"))

        layout = _packed_layout(slots)
        wing = (nl == "em071_wing" and mat.mmtr.lower().endswith("/em_071.mmtr")
                and layout == "nrrt" and slots.get("BaseDielectricMap") and not use_alt_uv)
        rough_scale = _material_scale(mat.props, "Roughness", "Roughness_Param", "RoughnessParam")
        metal_scale = _material_scale(mat.props, "Metallic", "Metallic_Param", "MetalParam")
        metal = None
        if alb:
            tex_path = _find_tex(tex_root, alb)
            decoded = decode(tex_path)
            if decoded:
                w, h, arr = decoded
                packed = bool(slots.get("BaseDielectricMap") or alb == slots.get("ALBDmap")
                              or (alp and alpha_mode) or not alpha_mode)
                arr = _resize_rgba(arr, tex_size, packed=packed)
                if layout and slots.get("BaseDielectricMap"):
                    metal = 255 - arr[..., 3]  # preserve dielectric before ALP
                arr = arr.copy()
                if alp and alpha_mode:
                    ap = _find_tex(tex_root, alp)
                    ad = decode(ap)
                    if ad:
                        aw, ah, aarr = ad
                        alpha = aarr[:, :, 0]
                        th, tw = arr.shape[:2]
                        if (aw, ah) != (tw, th):
                            from PIL import Image
                            alpha = np.array(Image.fromarray(alpha, "L").resize((tw, th), Image.LANCZOS))
                        arr[:, :, 3] = alpha
                        info["alpha"] = True
                undercoat = (not use_alt_uv and nl in ("em071_body", "em071_wing", "em071_damage")
                             and mat.mmtr.lower().endswith("/em_071.mmtr"))
                if (fur_shells and (undercoat or ("fur" in nl and info["alpha"])) and slots.get("FurTex")
                        and slots.get("FurVelocityMap") and "Fur_Tile" in mat.props):
                    grain = decode(_find_tex(tex_root, slots["FurTex"]))
                    flow = decode(_find_tex(tex_root, slots["FurVelocityMap"]))
                    if grain and flow:
                        shell_color = arr
                        if undercoat:
                            # BaseDielectric alpha is not hair density. Use the
                            # support's own FVM, never the long-card atlas.
                            shell_color = _resize_rgba(arr, shell_size, packed=True).copy()
                            # Blend toward the lit long-coat midtone while
                            # preserving local albedo variation on the wing.
                            if not wing:
                                shell_color[..., :3] = shell_color[..., :3]*.48 + 69*.52
                            # A decoded ALP clips the supporting membrane. Keep
                            # that coverage when multiplying grain and FVM;
                            # only discard the non-coverage dielectric channel.
                            if not info["alpha"]:
                                shell_color[..., 3] = 255
                        info["shell"] = _fur_shell_inputs(
                            shell_color, grain[2], flow[2], mat.props["Fur_Tile"],
                            mat.props.get("Fur_velocity_intensity", 0), tex_size,
                            comb=not use_alt_uv and nl in ("em071_fur01", "em071_fur02"),
                            shell_size=shell_size)
                        if undercoat and info["shell"]:
                            info["shell"]["undercoat"] = True
                info["baseColor"] = (_encode_png(arr) if info["alpha"] or not jpeg
                                     else _encode_jpeg(arr))

        if nrrt:
            tex_path = _find_tex(tex_root, nrrt)
            decoded = decode(tex_path)
            if decoded:
                if layout:
                    info["risePackedNormal"] = layout
                if wing:
                    info["riseWingNormal"] = True
                key = (tex_path, layout, alb if metal is not None else None, metal_scale, rough_scale)
                if key not in surface_cache:
                    surface_cache[key] = _encode_surface(decoded[2], metal, layout, tex_size,
                                                         flip_g, rough_scale, metal_scale)
                info["normal"], info["rough"] = surface_cache[key]
        out[mat.name] = info
    return out


def _triangle_indices(indices, start, count, vertices, group, part):
    label = f"Rise 组 {group} 子网格 {part}"
    if start < 0 or count <= 0 or count % 3 or start + count > len(indices):
        raise ValueError(f"{label} 三角面索引范围无效（起点 {start}，数量 {count}）")
    segment = indices[start:start + count]
    maximum = int(segment.max())
    if maximum >= vertices:
        raise ValueError(f"{label} 索引 {maximum} 越界（顶点数 {vertices}）")
    return segment


def export(mesh_path: str, out_path: str, lod: int = 0, static: bool = False, scale: float = 1.0,
           mdf_path: str | None = None, tex_root: str | None = None,
           tex_size: int = 0, jpeg: bool = True, uv_flip: bool = False,
           use_uv1: bool = False, flip_g: bool = True, fur_shells: bool = False,
           shell_size: int = 1024) -> dict:
    if shell_size not in (512, 1024, 2048):
        raise ValueError("底绒贴图上限应为 512、1024 或 2048")
    m = Mesh(mesh_path)
    m.read_names()
    m.read_lod()
    m.read_skeleton()
    m.read_remaps()
    b = m.data
    off = m.offsets["meshOffset"]
    elem_off = struct.unpack_from("<Q", b, off)[0]
    vb = struct.unpack_from("<Q", b, off + 8)[0]
    fb = struct.unpack_from("<Q", b, off + 16)[0]
    vb_size = struct.unpack_from("<I", b, off + 32)[0]
    fb_size = struct.unpack_from("<I", b, off + 36)[0]
    main_elem_count = struct.unpack_from("<H", b, off + 40)[0]
    elem_count = struct.unpack_from("<H", b, off + 42)[0]
    elems = {}
    # 头里 mainVertexElementCount 才是主顶点布局（Position/Normal/UV/Weight/Color）。
    # ec001 有两套布局：第一套主布局 2395 顶点；后面还跟了一套 321 顶点布局。
    # 旧代码把后出现元素覆盖进同一个 dict，结果读成了 321 顶点却按 LOD0 的 1107
    # 顶点索引使用，所有越界索引裁到同一顶点 → 模型炸成放射状碎片。只读主布局。
    if not 0 < main_elem_count <= elem_count:
        main_elem_count = elem_count
    for i in range(main_elem_count):
        t, s, o = struct.unpack_from("<HHI", b, elem_off + i * 8)
        elems[t] = (s, o)

    # position 元素的大小 = 下一元素偏移 - position 偏移
    if not {0, 1, 2}.issubset(elems):
        raise ValueError(f"缺少必要顶点元素: {sorted(elems)}")
    n_verts_total = (elems[1][1] - elems[0][1]) // elems[0][0]

    pos = np.frombuffer(b, dtype="<f4", count=n_verts_total * 3, offset=vb + elems[0][1]).reshape(-1, 3)
    # type1 每顶点 8 字节 = normal(int8×4) + tangent(int8×4)，删掉第 4 个分量再 /127
    nrt = np.frombuffer(b, dtype="i1", count=n_verts_total * 8, offset=vb + elems[1][1]).reshape(-1, 4)
    nrm = nrt[::2, :3].astype(np.float32) / 127.0
    tng = nrt[1::2].astype(np.float32) / 127.0
    uv = np.frombuffer(b, dtype="<f2", count=n_verts_total * 2, offset=vb + elems[2][1]).reshape(-1, 2)
    uv1 = (np.frombuffer(b, dtype="<f2", count=n_verts_total * 2, offset=vb + elems[3][1]).reshape(-1, 2)
           if 3 in elems else None)
    wgt = (np.frombuffer(b, dtype="u1", count=n_verts_total * 16, offset=vb + elems[4][1]).reshape(-1, 16)
           if 4 in elems else None)
    if m.has32_index:
        raise ValueError("Rise 导出暂不支持 32 位面索引")
    if fb_size % 2 or fb + fb_size > len(b):
        raise ValueError("Rise 面索引缓冲区长度无效")
    idx = np.frombuffer(b, dtype="<u2", count=fb_size // 2, offset=fb)

    # 骨骼
    skel_off = m.offsets["skeletonOffset"]
    local_off = struct.unpack_from("<Q", b, skel_off + 24)[0] if skel_off else 0
    inverse_off = struct.unpack_from("<Q", b, skel_off + 40)[0] if skel_off else 0
    bone_count = m.bone_count
    local_mats = np.frombuffer(b, dtype="<f4", count=bone_count * 16, offset=local_off).reshape(-1, 4, 4).copy()
    inv = np.frombuffer(b, dtype="<f4", count=bone_count * 16, offset=inverse_off).reshape(-1, 4, 4).copy()
    if scale != 1.0:
        pos = pos * scale
        # R 是列主序矩阵的转置：平移在 R 的第 4 行 [3, :3]，不是第 4 列
        local_mats[:, 3, :3] *= scale
        # world' = S @ world → inv' = world'^-1，平移同样 ×s
        inv[:, 3, :3] *= scale
        inv[:, :3, 3] /= scale

    # 骨骼重映射：权重索引 -> boneRemapList -> 骨骼
    # Rigid accessories may omit the weights stream or have a completely
    # empty one. Zero-weight slots can also contain out-of-range padding.
    if wgt is None or not wgt[:, 8:].any():
        static = True
    if not static:
        remap = np.frombuffer(b, dtype="<u2", count=m.remap_count, offset=skel_off + 48)
        weights = wgt[:, 8:].astype(np.float32) / 255.0
        used = weights > 0
        slots = wgt[:, :8][used]
        if np.any(slots >= len(remap)) or np.any(remap[slots] >= bone_count):
            raise ValueError("有效蒙皮权重对应的骨骼索引越界")
        joints = np.zeros_like(weights, dtype=np.uint16)
        joints[used] = remap[slots]
        weights[~used.any(axis=1), 0] = 1.0

    # 每个 submesh 的顶点区间
    subs = []
    for g in m.lod_groups[lod]["meshGroups"]:
        for s in g["subMeshes"]:
            subs.append((g, s))

    buf = BufferBuilder()
    accessors = []
    views = buf.views

    group_prims: dict[int, list] = {}
    materials = []
    mat_index = {}
    mat_tex = (_build_material_textures(mdf_path, tex_root, tex_size, jpeg, flip_g, fur_shells, use_uv1 or uv_flip, shell_size)
               if mdf_path and tex_root else {})
    images = []
    textures = []
    shell_layers = {}
    for name in m.material_names:
        mat_index[name] = len(materials)
        mi = mat_tex.get(name, {})
        entry = {
            "name": name,
            "doubleSided": True,
            "pbrMetallicRoughness": {"baseColorFactor": [1, 1, 1, 1]},
        }
        if "factor" in mi:
            entry["pbrMetallicRoughness"].update(baseColorFactor=mi["factor"], metallicFactor=0)
            entry["emissiveFactor"] = mi["emission"]
        if mi.get("baseColor"):
            view = buf.add(mi["baseColor"])
            mime = "image/jpeg" if mi["baseColor"].startswith(b"\xff\xd8") else "image/png"
            images.append({"bufferView": view, "mimeType": mime})
            tex_idx = len(textures)
            textures.append({"source": len(images) - 1, "sampler": 0})
            entry["pbrMetallicRoughness"]["baseColorTexture"] = {"index": tex_idx}
        if mi.get("alphaMode"):
            entry["alphaMode"] = mi["alphaMode"]
            if mi["alphaMode"] == "MASK":
                entry["alphaCutoff"] = 0.5
        if mi.get("risePackedNormal"):
            entry["extras"] = {"risePackedNormal": mi["risePackedNormal"]}
            if mi.get("riseWingNormal"):
                entry["extras"]["riseWingNormal"] = True
        if mi.get("normal"):
            view = buf.add(mi["normal"])
            images.append({"bufferView": view, "mimeType": "image/png"})
            tex_idx = len(textures)
            textures.append({"source": len(images) - 1, "sampler": 0})
            entry["normalTexture"] = {"index": tex_idx}
        if mi.get("rough"):
            view = buf.add(mi["rough"])
            images.append({"bufferView": view, "mimeType": "image/png"})
            tex_idx = len(textures)
            textures.append({"source": len(images) - 1, "sampler": 0})
            entry["pbrMetallicRoughness"]["metallicRoughnessTexture"] = {"index": tex_idx}
        materials.append(entry)

    # 保留原材质索引。只为具备完整毛发输入的材质追加共享贴图的壳层。
    fibre_texture = None
    support = None
    for name, mi in mat_tex.items():
        if name not in mat_index or not mi.get("shell"):
            continue
        if mi["shell"]["comb"]:
            from fur_cards import Support, strands, fibre_atlas
            if support is None:
                support = Support(subs, m.material_names, idx, pos, None if static else joints,
                                  None if static else weights, scale)
            base = materials[mat_index[name]]
            mi["coat_material"] = len(materials)
            materials.append({**base, "name": name + "_coat",
                              "extras": {"riseFurCarrier": True, "riseFurCoat": True, "riseFurFade": True}})
            mi["fallback_material"] = len(materials)
            pbr = base["pbrMetallicRoughness"]
            materials.append({**base, "extras": {"riseFringeFallback": True},
                              "pbrMetallicRoughness": {**pbr,
                                  "baseColorFactor": [*pbr["baseColorFactor"][:3], 0]}})
            if fibre_texture is None:
                images.append({"bufferView": buf.add(_encode_png(fibre_atlas())), "mimeType": "image/png"})
                fibre_texture = len(textures)
                textures.append({"source": len(images)-1, "sampler": 0})
            mi["strand_material"] = len(materials)
            materials.append({
                "name": name + "_locks", "doubleSided": True,
                "extras": {"riseFurShell": 1, "riseFurComb": True},
                "alphaMode": "BLEND",
                "pbrMetallicRoughness": {"metallicFactor": 0, "roughnessFactor": 1,
                    "baseColorFactor": [.125, .123, .13, 1],
                    "baseColorTexture": {"index": fibre_texture}},
            })
            continue
        images.append({"bufferView": buf.add(mi["shell"]["png"]), "mimeType": "image/png"})
        textures.append({"source": len(images) - 1, "sampler": 0})
        layers = shell_layers[name] = []
        undercoat = mi["shell"].get("undercoat", False)
        count = 3 if undercoat else 6
        for layer in range(1, count + 1):
            height = layer / count
            layers.append((height, len(materials)))
            materials.append({
                "name": f"{name}_shell_{layer}", "doubleSided": True,
                "extras": {"riseFurShell": layer},
                "alphaMode": "MASK", "alphaCutoff": .03 + .51 * height if undercoat else .25 + .67 * height,
                "pbrMetallicRoughness": {"metallicFactor": 0, "roughnessFactor": 1,
                                         "baseColorTexture": {"index": len(textures) - 1}},
            })

            if mi.get("riseWingNormal"):
                # Density varies by layer, the underlying flow and reflection
                # must stay continuous across cutouts. Reuse both texture IDs.
                base = materials[mat_index[name]]
                shell = materials[-1]
                shell["extras"]["riseWingNormal"] = True
                shell["normalTexture"] = base["normalTexture"]
                shell["pbrMetallicRoughness"].update(
                    metallicFactor=1,
                    metallicRoughnessTexture=base["pbrMetallicRoughness"]["metallicRoughnessTexture"])

    # 按 vStart 排序，nVerts = 下一个 vStart - 当前
    for i, (g, s) in enumerate(subs):
        v_start = s["vertexStartIndex"]
        if i + 1 < len(subs):
            v_end = subs[i + 1][1]["vertexStartIndex"]
        else:
            v_end = v_start + g["vertexCount"] - (v_start - g["subMeshes"][0]["vertexStartIndex"])
        # Rise indices are local to this subdivision. Clipping would silently
        # attach invalid triangles to its last vertex.
        if not s["numIndices"]:
            continue
        v_end = min(v_end, g["subMeshes"][0]["vertexStartIndex"] + g["vertexCount"])
        seg = _triangle_indices(idx, s["indexStart"], s["numIndices"],
                                v_end - v_start, g["visconGroupId"], i)
        if v_end > n_verts_total:
            raise ValueError(f"Rise 子网格 {i} 顶点范围超出缓冲区")

        p = pos[v_start:v_end]
        nn = nrm[v_start:v_end].astype(np.float32)
        lens = np.linalg.norm(nn, axis=1, keepdims=True)
        nn = nn / np.where(lens > 1e-6, lens, 1.0)
        uu = (uv1 if (use_uv1 and uv1 is not None) else uv)[v_start:v_end].astype(np.float32)
        if uv_flip:
            uu[:, 1] = 1.0 - uu[:, 1]  # 实测 RE 的 UV 直接可用，不要 1-v（给了开关备查）

        if not static:
            w = weights[v_start:v_end]
            j = joints[v_start:v_end]
            order = np.argsort(-w, axis=1)[:, :4]
            j4 = np.take_along_axis(j, order, axis=1).astype(np.uint16)
            w4 = np.take_along_axis(w, order, axis=1)
            w4 = w4 / np.maximum(w4.sum(axis=1, keepdims=True), 1e-6)

        pv = buf.add(p.astype("<f4").tobytes(), 34962)
        nv = buf.add(nn.astype("<f4").tobytes(), 34962)
        uv_v = buf.add(uu.astype("<f4").tobytes(), 34962)
        if not static:
            jv = buf.add(j4.astype("<u2").tobytes(), 34962)
            wv = buf.add(w4.astype("<f4").tobytes(), 34962)
        iv = buf.add(seg.astype("<u2").tobytes(), 34963)

        accs = []
        accs.append(len(accessors))
        accessors.append(_accessor(pv, 5126, len(p), "VEC3", [p.min(axis=0).tolist(), p.max(axis=0).tolist()]))
        accs.append(len(accessors))
        accessors.append(_accessor(nv, 5126, len(p), "VEC3"))
        accs.append(len(accessors))
        accessors.append(_accessor(uv_v, 5126, len(p), "VEC2"))
        accs.append(len(accessors))
        if not static:
            accessors.append(_accessor(jv, 5123, len(p), "VEC4"))
        accs.append(len(accessors))
        if not static:
            accessors.append(_accessor(wv, 5126, len(p), "VEC4"))
        accs.append(len(accessors))
        accessors.append(_accessor(iv, 5123, len(seg), "SCALAR"))

        mat = m.material_names[s["materialIndex"]] if s["materialIndex"] < len(m.material_names) else ""
        group_prims.setdefault(g["visconGroupId"], []).append({
            "attributes": ({"POSITION": accs[0], "NORMAL": accs[1], "TEXCOORD_0": accs[2]}
                           if static else
                           {"POSITION": accs[0], "NORMAL": accs[1], "TEXCOORD_0": accs[2],
                            "JOINTS_0": accs[3], "WEIGHTS_0": accs[4]}),
            "indices": accs[5],
            "material": mat_index.get(mat, 0),
        })
        if "strand_material" in mat_tex.get(mat, {}):
            gid = g["visconGroupId"]
            locks = strands(support, gid, v_start, p, uu, nn, seg, mat_tex[mat]["shell"])
            if locks is not None:
                arrays, faces, cards, carrier = locks
                def attributes(data):
                    attrs = {}
                    for key, values in data.items():
                        joint = key == "JOINTS_0"
                        view = buf.add(values.astype("<u2" if joint else "<f4").tobytes(), 34962)
                        bounds = [values.min(0).tolist(), values.max(0).tolist()] if key == "POSITION" else None
                        attrs[key] = len(accessors)
                        accessors.append(_accessor(view, 5123 if joint else 5126, len(values),
                                                  "VEC" + str(values.shape[1]), bounds))
                    return attrs
                original = group_prims[gid][-1]
                original["material"] = mat_tex[mat]["fallback_material"]
                group_prims[gid].append({"attributes": {**original["attributes"], **attributes(carrier)},
                    "indices": original["indices"], "material": mat_tex[mat]["coat_material"],
                    "extras": {"furCoat": True}})
                attrs = attributes(arrays)
                wide = len(arrays["POSITION"]) >= 65535
                view = buf.add(faces.astype("<u4" if wide else "<u2").tobytes(), 34963)
                accessors.append(_accessor(view, 5125 if wide else 5123, len(faces), "SCALAR"))
                group_prims[gid].append({"attributes": attrs, "indices": len(accessors)-1,
                    "material": mat_tex[mat]["strand_material"],
                    "extras": {"furShell": 1, "cards": len(cards),
                               "anchored": sum(a is not None for _, a, *_ in cards)}})
        elif mat in shell_layers:
            group = group_prims[g["visconGroupId"]]
            base = group[-1]
            offset = _fur_offset(uu, nn, tng[v_start:v_end], mat_tex[mat]["shell"], scale)
            shell_indices = base["indices"]
            if mat_tex[mat]["shell"].get("undercoat"):
                # Avoid coplanar shells on scales, claws and exposed damage.
                triangles = seg.reshape(-1, 3)
                active = triangles[np.any(offset[triangles], axis=(1, 2))]
                if not len(active):
                    continue
                view = buf.add(active.astype("<u2").tobytes(), 34963)
                shell_indices = len(accessors)
                accessors.append(_accessor(view, 5123, active.size, "SCALAR"))
                # On the thin wing the outer shell otherwise cuts through
                # the long coat. Keep the body loft and depth writes intact.
                offset *= .08 if mat.lower() == "em071_wing" else .40
            for height, material in shell_layers[mat]:
                points = (p + offset * height).astype("<f4")
                pv = buf.add(points.tobytes(), 34962)
                attrs = dict(base["attributes"], POSITION=len(accessors))
                accessors.append(_accessor(pv, 5126, len(points), "VEC3",
                                          [points.min(0).tolist(), points.max(0).tolist()]))
                group.append({"attributes": attrs, "indices": shell_indices,
                              "material": material, "extras": {"furShell": height}})

    # 骨骼节点
    nodes = []
    for i, bone in enumerate(m.bones):
        node = {"name": bone.get("name", f"bone_{i}")}
        # 文件列主序存储；行主序读到的 R 的 C 顺序展开，正好是 glTF 的列主序数组
        # 文件是列主序存储；行主序读到的 R 直接 flatten（不要转置）才是 glTF 的 matrix 数组
        node["matrix"] = local_mats[i].flatten().astype(float).tolist()
        nodes.append(node)
    for i, bone in enumerate(m.bones):
        parent = bone["parent"]
        if parent >= 0:
            nodes[parent].setdefault("children", []).append(i)
    # 每个 Group 一个 mesh 节点，extras.visibleCondition 供工坊部件面板使用
    group_ids = sorted(group_prims)
    meshes = [{"name": f"group_{gid}", "primitives": group_prims[gid]} for gid in group_ids]
    roots = [i for i, bone in enumerate(m.bones) if bone["parent"] < 0]
    for gi, gid in enumerate(group_ids):
        node = {"name": f"group_{gid}", "mesh": gi, "extras": {"visibleCondition": gid}}
        if 200 <= gid < 250 and gid - 100 in group_prims:
            node["extras"]["intactGroup"] = gid - 100
        if not static:
            node["skin"] = 0
        nodes.append(node)
        node_idx = len(nodes) - 1
        if static:
            roots.append(node_idx)
        else:
            nodes[roots[0]].setdefault("children", []).append(node_idx)

    if static:
        skins = []
    else:
        inv_off_view = buf.add(inv.flatten().astype("<f4").tobytes())
        inv_acc = _accessor(inv_off_view, 5126, bone_count, "MAT4")
        accessors.append(inv_acc)
        skins = [{
            "joints": list(range(bone_count)),
            "inverseBindMatrices": len(accessors) - 1,
            "skeleton": roots[0] if roots else 0,
        }]

    gltf = {
        "asset": {"version": "2.0", "generator": "rise_pak/re_rise"},
        "scene": 0,
        "scenes": [{"nodes": roots}],
        "nodes": nodes,
        "meshes": meshes,
        "materials": materials,
        "accessors": accessors,
        "bufferViews": buf.views,
        "buffers": [{"byteLength": len(buf.data)}],
    }
    if skins:
        gltf["skins"] = skins
    if textures:
        gltf["images"] = images
        gltf["textures"] = textures
        gltf["samplers"] = [{"magFilter": 9729, "minFilter": 9987,
                             "wrapS": 10497, "wrapT": 10497}]
    bin_data = bytes(buf.data) + b"\x00" * _pad4(len(buf.data))
    gltf["buffers"][0]["byteLength"] = len(bin_data)

    js = json.dumps(gltf, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    js += b" " * _pad4(len(js))
    total = 12 + 8 + len(js) + 8 + len(bin_data)
    with open(out_path, "wb") as f:
        f.write(struct.pack("<III", 0x46546C67, 2, total))
        f.write(struct.pack("<II", len(js), 0x4E4F534A))
        f.write(js)
        f.write(struct.pack("<II", len(bin_data), 0x004E4942))
        f.write(bin_data)

    all_prims = [p for prims in group_prims.values() for p in prims]
    return {
        "out": out_path,
        "vertices": sum(accessors[a["attributes"]["POSITION"]]["count"] for a in all_prims),
        "primitives": len(all_prims),
        "materials": len(materials),
        "bones": bone_count,
        "bytes": total,
        "bbox": [min(p["attributes"]["POSITION"] for p in all_prims)],
    }


def main():
    if len(sys.argv) < 4 or sys.argv[1] != "export":
        print(__doc__)
        return 1
    mesh_path, out_path = sys.argv[2], sys.argv[3]
    lod = int(sys.argv[sys.argv.index("--lod") + 1]) if "--lod" in sys.argv else 0
    scale = float(sys.argv[sys.argv.index("--scale") + 1]) if "--scale" in sys.argv else 1.0
    mdf_path = sys.argv[sys.argv.index("--mdf") + 1] if "--mdf" in sys.argv else None
    tex_root = sys.argv[sys.argv.index("--tex-root") + 1] if "--tex-root" in sys.argv else None
    tex_size = int(sys.argv[sys.argv.index("--tex-size") + 1]) if "--tex-size" in sys.argv else 0
    info = export(mesh_path, out_path, lod, static="--static" in sys.argv, scale=scale,
                  mdf_path=mdf_path, tex_root=tex_root, tex_size=tex_size,
                  jpeg="--no-jpeg" not in sys.argv, uv_flip="--uv-flip" in sys.argv,
                  use_uv1="--uv1" in sys.argv, flip_g="--no-flip-g" not in sys.argv,
                  fur_shells="--fur-shells" in sys.argv,
                  shell_size=int(sys.argv[sys.argv.index("--shell-size") + 1]) if "--shell-size" in sys.argv else 1024)
    print(f"wrote {info['out']}")
    print(f"  primitives {info['primitives']}  materials {info['materials']}  bones {info['bones']}")
    print(f"  bytes {info['bytes']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
