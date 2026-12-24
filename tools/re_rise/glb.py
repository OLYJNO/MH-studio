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


def _resize_rgba(arr: np.ndarray, size: int) -> np.ndarray:
    from PIL import Image
    h, w = arr.shape[:2]
    if size <= 0 or max(w, h) <= size:
        return arr
    scale = size / max(w, h)
    nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
    return np.array(Image.fromarray(arr, "RGBA").resize((nw, nh), Image.LANCZOS))


def _build_material_textures(mdf_path: str, tex_root: str, tex_size: int = 0, jpeg: bool = True,
                             flip_g: bool = False):
    """返回 {材质名: {"baseColor": png|None, "alpha": bool, "alphaTest": bool,
    "normal": png|None, "rough": png|None}}。

    - baseColor：无 alpha 且 jpeg=True 用 JPEG(q90)，否则 PNG；
    - 法线/粗糙度：**始终 PNG 无损**（JPEG 会破坏通道精度）；
    - tex_size>0 时所有贴图等比缩到长边 ≤ tex_size。
    """
    out = {}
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
        # MHR 的 Fur 材质用小写 *map 槽名（ALBDmap / ALPmap / NRMR_NRRTmap），
        # 普通材质用 PascalCase；只认前者会让 fur 材质三种贴图全空、渲染成白毛。
        alb = (slots.get("BaseDielectricMap") or slots.get("AlbedoMap")
               or slots.get("ALBDmap") or slots.get("panoramamap"))
        alp = slots.get("AlphaMap") or slots.get("ALPmap")
        nrrt = (slots.get("NRMR_NRRTMap") or slots.get("NRMR_NRRTmap")
                or slots.get("NormalRoughnessTranslucentMap"))

        if alb:
            tex_path = _find_tex(tex_root, alb)
            decoded = decode(tex_path)
            if decoded:
                w, h, arr = decoded
                arr = _resize_rgba(arr, tex_size)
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
                info["baseColor"] = (_encode_png(arr) if info["alpha"] or not jpeg
                                     else _encode_jpeg(arr))

        if nrrt:
            tex_path = _find_tex(tex_root, nrrt)
            decoded = decode(tex_path)
            if decoded:
                _, _, nr = decoded
                nr = _resize_rgba(nr, tex_size)
                x = nr[:, :, 3].astype(np.float32) / 255.0 * 2.0 - 1.0
                y = nr[:, :, 1].astype(np.float32) / 255.0 * 2.0 - 1.0
                if flip_g:
                    y = -y  # RE 法线是 DX 约定（G 朝下）→ glTF/OpenGL（G 朝上）
                z = np.sqrt(np.clip(1.0 - x * x - y * y, 0.0, 1.0))
                normal = np.stack([(x + 1.0) * 0.5, (y + 1.0) * 0.5, (z + 1.0) * 0.5], axis=-1)
                info["normal"] = _encode_png((np.clip(normal, 0, 1) * 255).astype(np.uint8), "RGB")
                # metallicRoughness: R=金属度(0)，G=粗糙度(NRRT.R)，B=0，A=1
                mr = np.zeros((nr.shape[0], nr.shape[1], 4), np.uint8)
                mr[:, :, 1] = nr[:, :, 0]
                mr[:, :, 3] = 255
                info["rough"] = _encode_png(mr)
        out[mat.name] = info
    return out


def export(mesh_path: str, out_path: str, lod: int = 0, static: bool = False, scale: float = 1.0,
           mdf_path: str | None = None, tex_root: str | None = None,
           tex_size: int = 0, jpeg: bool = True, uv_flip: bool = False,
           use_uv1: bool = False, flip_g: bool = True) -> dict:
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
    n_verts_total = (elems[1][1] - elems[0][1]) // elems[0][0]
    if 0 not in elems or 1 not in elems or 2 not in elems or 4 not in elems:
        raise ValueError(f"缺少必要顶点元素: {sorted(elems)}")

    pos = np.frombuffer(b, dtype="<f4", count=n_verts_total * 3, offset=vb + elems[0][1]).reshape(-1, 3)
    # type1 每顶点 8 字节 = normal(int8×4) + tangent(int8×4)，删掉第 4 个分量再 /127
    nrt = np.frombuffer(b, dtype="i1", count=n_verts_total * 8, offset=vb + elems[1][1]).reshape(-1, 4)
    nrm = nrt[::2, :3].astype(np.float32) / 127.0
    tng = nrt[1::2, :3].astype(np.float32) / 127.0
    uv = np.frombuffer(b, dtype="<f2", count=n_verts_total * 2, offset=vb + elems[2][1]).reshape(-1, 2)
    uv1 = (np.frombuffer(b, dtype="<f2", count=n_verts_total * 2, offset=vb + elems[3][1]).reshape(-1, 2)
           if 3 in elems else None)
    wgt = np.frombuffer(b, dtype="u1", count=n_verts_total * 16, offset=vb + elems[4][1]).reshape(-1, 16)
    idx = np.frombuffer(b, dtype="<u2", count=fb_size // 2, offset=fb)

    # 骨骼
    skel_off = m.offsets["skeletonOffset"]
    local_off = struct.unpack_from("<Q", b, skel_off + 24)[0]
    inverse_off = struct.unpack_from("<Q", b, skel_off + 40)[0]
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
    remap = np.frombuffer(b, dtype="<u2", count=m.remap_count, offset=skel_off + 48)
    joints = remap[wgt[:, :8].astype(np.uint16)]  # 越界会在下面被裁掉
    weights = wgt[:, 8:].astype(np.float32) / 255.0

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
    mat_tex = _build_material_textures(mdf_path, tex_root, tex_size, jpeg, flip_g) if (mdf_path and tex_root) else {}
    images = []
    textures = []
    for name in m.material_names:
        mat_index[name] = len(materials)
        mi = mat_tex.get(name, {})
        entry = {
            "name": name,
            "doubleSided": True,
            "pbrMetallicRoughness": {"baseColorFactor": [1, 1, 1, 1]},
        }
        if mi.get("baseColor"):
            view = buf.add(mi["baseColor"])
            images.append({"bufferView": view, "mimeType": "image/png"})
            tex_idx = len(textures)
            textures.append({"source": len(images) - 1, "sampler": 0})
            entry["pbrMetallicRoughness"]["baseColorTexture"] = {"index": tex_idx}
        if mi.get("alphaMode"):
            entry["alphaMode"] = mi["alphaMode"]
            if mi["alphaMode"] == "MASK":
                entry["alphaCutoff"] = 0.5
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

    # 按 vStart 排序，nVerts = 下一个 vStart - 当前
    for i, (g, s) in enumerate(subs):
        v_start = s["vertexStartIndex"]
        if i + 1 < len(subs):
            v_end = subs[i + 1][1]["vertexStartIndex"]
        else:
            v_end = v_start + g["vertexCount"] - (v_start - g["subMeshes"][0]["vertexStartIndex"])
        n = max(1, v_end - v_start)
        v_start = min(v_start, n_verts_total - 1)
        v_end = min(v_start + n, n_verts_total)

        p = pos[v_start:v_end]
        nn = nrm[v_start:v_end].astype(np.float32)
        lens = np.linalg.norm(nn, axis=1, keepdims=True)
        nn = nn / np.where(lens > 1e-6, lens, 1.0)
        uu = (uv1 if (use_uv1 and uv1 is not None) else uv)[v_start:v_end].astype(np.float32)
        if uv_flip:
            uu[:, 1] = 1.0 - uu[:, 1]  # 实测 RE 的 UV 直接可用，不要 1-v（给了开关备查）

        w = weights[v_start:v_end]
        j = joints[v_start:v_end]
        # 取权重最大的 4 个
        order = np.argsort(-w, axis=1)[:, :4]
        j4 = np.take_along_axis(j, order, axis=1).astype(np.uint16)
        w4 = np.take_along_axis(w, order, axis=1)
        w4 = np.clip(w4, 0, None)
        w4 = w4 / np.maximum(w4.sum(axis=1, keepdims=True), 1e-6)

        seg = idx[s["indexStart"]:s["indexStart"] + s["numIndices"]]
        if len(seg) == 0:
            continue
        # 索引本身已经是相对 submesh 的本地索引（0..nVerts-1）
        seg = np.clip(seg, 0, len(p) - 1)

        pv = buf.add(p.astype("<f4").tobytes(), 34962)
        nv = buf.add(nn.astype("<f4").tobytes(), 34962)
        uv_v = buf.add(uu.astype("<f4").tobytes(), 34962)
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
        accessors.append(_accessor(jv, 5123, len(p), "VEC4"))
        accs.append(len(accessors))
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
        if not static:
            node["skin"] = 0
        nodes.append(node)
        node_idx = len(nodes) - 1
        for r in roots:
            nodes[r].setdefault("children", []).append(node_idx)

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
        "vertices": int(sum(len(accessors[a["attributes"]["POSITION"]]["min"]) for a in all_prims)),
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
                  use_uv1="--uv1" in sys.argv, flip_g="--no-flip-g" not in sys.argv)
    print(f"wrote {info['out']}")
    print(f"  primitives {info['primitives']}  materials {info['materials']}  bones {info['bones']}")
    print(f"  bytes {info['bytes']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
