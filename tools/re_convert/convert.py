#!/usr/bin/env python3
"""Convert Monster Hunter World `.mod3` models into self-contained GLB files.

Pipeline:
  .mod3  --(Mod3-MHW-Importer parsers)--> verts / normals / tangents / uvs / weights / faces
  .mrl3  --(hash matched to mod3 materials)--> albedo / normal / RMT texture paths
  .tex.png (pre-converted textures) --> embedded at **original resolution**

Design rules (do not regress):
  * one glTF mesh + node per mesh part - parts are never merged
  * one texture per material - no cross-material texture sharing/atlas
  * textures are never downscaled unless --tex-size/--normal-size/--rmt-size > 0

Output targets the MH-studio project loader: single self-contained .glb,
Y-up, metres, skinned mesh with JOINTS_0/WEIGHTS_0 and a bone hierarchy.

Usage:
  python convert.py <mod3 path> <out glb> [--lod 1] [--tex-size 0] [--no-textures]
"""

import sys
import os
import io
import json
import struct
import argparse
import contextlib
import hashlib
import tempfile
import subprocess
import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)  # mathutils shim
HERE = os.path.join(BASE, "Mod3-MHW-Importer-master")
for sub in ("mod3", "common", "mrl3"):
    sys.path.insert(0, os.path.join(HERE, sub))

import FileLike as FL  # noqa: E402
from Mod3 import Mod3  # noqa: E402

import lmt as lmtlib  # noqa: E402
from artifact_output import file_lock, read_complete_glb, same_output, staging_dir
from mhw_variants import damage_pairs, emission_profile
from preview_inputs import manifest_for, manifest_matches, matching_names, record_file, skip_cache, trace_inputs
from texture_decode import (DXGI_KINDS, TEX_DLL, dds_header as _dds_header, decode_rgba,
                            decoder_identity, mip_bytes, png_cache)

try:
    from PIL import Image
except ImportError:  # pragma: no cover
    Image = None

GLB_MAGIC = 0x46546C67
CHUNK_JSON = 0x4E4F534A
CHUNK_BIN = 0x004E4942

# glTF component types
FLOAT = 5126
UNSIGNED_BYTE = 5121
UNSIGNED_SHORT = 5123
UNSIGNED_INT = 5125
ARRAY_BUFFER = 34962
ELEMENT_ARRAY_BUFFER = 34963


# --------------------------------------------------------------------------- #
# parsing
# --------------------------------------------------------------------------- #
def load_mod3(path):
    """加载 mod3：默认走 numpy 批量解析（mod3_fast），失败回退参考实现。

    参考实现的 `Mod3Vertex.marshall()` 逐顶点 struct.unpack，em124（121k 顶点）
    仅解析就要 18~21 秒；mod3_fast 用 numpy 整块读，顶点/面/权重与参考逐项对拍一致
    （已逐项对拍验证）。
    """
    try:
        from mod3_fast import load_mod3_fast
        return load_mod3_fast(path)
    except Exception as exc:  # noqa: BLE001 - 任何异常都回退，不让预览挂掉
        print(f"  ! fast mod3 loader failed ({exc}); fallback to reference")
    model = Mod3()
    with open(path, "rb") as f:
        model.marshall(FL.FileLike(f.read()))
    return model


def load_material_textures(mrl3_path, mod3_material_names):
    """Return {mod3 material name: {"albedo": ..., "normal": ..., "rmt": ...}}.

    Material name hashes in the mrl3 match the jamcrc of the mod3 material name.
    Texture indices in resource bindings are 1-based.
    """
    if not mrl3_path or not os.path.isfile(mrl3_path):
        return {}
    try:
        from Mrl3 import MRL3, generalhash
    except Exception as exc:  # pragma: no cover
        print(f"  ! mrl3 parser unavailable ({exc})")
        return {}

    mrl3 = MRL3()
    with open(mrl3_path, "rb") as f:
        mrl3.marshall(FL.FileLike(f.read()))

    tex_by_hash = {}
    for mat in mrl3.Materials:
        entry = {}
        for binding in mat.resourceBindings:
            if binding.resourceTypeName != "texture":
                continue
            name = binding.mapTypeName.lower()
            idx = binding.texIdx - 1
            if not (0 <= idx < len(mrl3.Textures)):
                continue
            tex_path = mrl3.Textures[idx].path.rstrip("\x00").replace("\\", "/")
            base = os.path.splitext(os.path.basename(tex_path))[0]
            if "albedo" in name and "blend" not in name:
                entry.setdefault("albedo", base)
            elif "albedoblend" in name or ("albedo" in name and "blend" in name):
                # MHW's second albedo layer: a translucent ice/snow coating that
                # the shader blends over the base albedo. Ignoring it is why the
                # body looked flat and "only the ice parts were transparent".
                entry.setdefault("albedo_blend", base)
            elif "normal" in name and "blend" not in name and "add" not in name:
                entry.setdefault("normal", base)
            elif "normalblend" in name:
                entry.setdefault("normal_blend", base)
            elif "rmt" in name:
                entry.setdefault("rmt", base)
            elif "emissive" in name:
                entry.setdefault("emissive", base)
        tex_by_hash[mat.Header.materialNameHash & 0xFFFFFFFF] = entry

    result = {}
    for name in mod3_material_names:
        h = generalhash(name) & 0xFFFFFFFF
        if h in tex_by_hash:
            # NoImage_* 是占位贴图，留着会让「有 blend 层」的判断误判
            result[name] = {
                k: v for k, v in tex_by_hash[h].items()
                if not v.lower().startswith("noimage")
            }
    return result


try:  # mod3 材质名与 mrl3 里的名字用同一个 jamcrc 关联
    from Mrl3 import generalhash as material_hash
except Exception:  # pragma: no cover
    def material_hash(_s):
        return 0


def mrl3_material_info(mrl3_path):
    """读每个材质头里的 alpha 系数与着色器类型。

    布局以 Feuleur 的 mrl3/mrl3_parser.py 为准（每材质头 56 字节）：
      hash@+4  data_size@+24  alpha_coef@+28  alpha_flag_1@+30  data_offset@+52
    我们原来把这一段整个当 `unkn` 跳过，于是「这个材质为什么半透明」只能靠
    贴图像素统计去猜；现在把作者实际写的值读出来。

    alpha_coef 是 0~255 的整体不透明度（em124 的冰壳是 4 = 1.6%，
    其余材质 128）；shader 取第一个 cbuffer 绑定的名字。
    """
    if not mrl3_path or not os.path.isfile(mrl3_path):
        return {}
    try:
        from maptype import maptypeTranslation
        with open(mrl3_path, "rb") as f:
            data = f.read()
        magic, _, _, _, mat_count, _tex_count = struct.unpack_from("<6I", data, 0)
        if magic != 5001805:
            return {}
        mat_off = struct.unpack_from("<Q", data, 32)[0]
    except Exception:
        return {}

    out = {}
    off = mat_off
    for _ in range(mat_count):
        try:
            f = struct.unpack_from("<5I H 10B Q Q I I", data, off)
        except struct.error:
            break
        mhash = f[1]
        dsize = f[6]
        acoef = f[8]
        af1 = f[10]
        af2 = f[11]
        doff = f[18]
        # 一个材质会绑多个 cbuffer：真正代表着色器的是 CBMhMaterial*，
        # CBMaterialCommon / CBROPTest 这类是通用块，不能当类型名用
        shader = ""
        fallback = ""
        p = doff
        for _i in range(dsize // 2):
            if p + 8 > len(data):
                break
            if data[p] & 0xF == 0:      # cbuffer
                name = maptypeTranslation.get(
                    struct.unpack_from("<I", data, p + 4)[0] >> 12, "")
                if name:
                    if name.startswith("CBMhMaterial") and not shader:
                        shader = name
                    elif not fallback:
                        fallback = name
            p += 16
        shader = shader or fallback
        out[mhash & 0xFFFFFFFF] = {
            "alpha": round(acoef / 255.0, 3),
            "alphaCoef": acoef,
            "alphaFlag": [af1, af2],
            "shader": shader.replace("__disclosure", ""),
        }
        off += 56
    return out


def bone_world_matrices(model):
    """Accumulate mod3 local matrices into world matrices (column-major source)."""
    skel = model.Skeleton
    bones = list(skel.Skeleton)
    locals_ = skel.Matrices.LMatrices
    count = len(bones)

    # matrix[col][row]
    local = np.zeros((count, 4, 4), dtype=np.float64)
    for i in range(count):
        cols = locals_[i].columnRepresentation()
        for c in range(4):
            for r in range(4):
                local[i, r, c] = cols[c][r]

    world = np.zeros((count, 4, 4), dtype=np.float64)
    parent = [b.parentId if b.parentId != 255 else -1 for b in bones]

    resolved = [False] * count

    def resolve(i, depth=0):
        if resolved[i]:
            return world[i]
        if depth > count + 4:
            world[i] = local[i]
            resolved[i] = True
            return world[i]
        p = parent[i]
        if p < 0 or p >= count or p == i:
            world[i] = local[i]
        else:
            world[i] = resolve(p, depth + 1) @ local[i]
        resolved[i] = True
        return world[i]

    for i in range(count):
        resolve(i)
    return bones, parent, world


def coincident_bone_reps(bones, parent, world, max_dist):
    """共位骨分组：父子或同父兄弟、且 rest 世界位置重合（≤ max_dist）→ 同一代表骨。

    为什么要做：MHW 的 8 权重顶点（IASkin8wt*）常同时绑在 3~6 根「共位小骨」上
    （em050 的 B004/B026/B133 互相只差 0.1m 左右，像同一段颈骨上的辅助骨）。
    glTF / three 的 GLTFLoader 只支持 4 个影响（JOINTS_0），逐顶点「按权重大小取前 4」
    会让相邻顶点留下的骨不同（一个留 B005、邻居留 B002）→ 播放动作时被相距很远的
    骨拉扯成「撕裂」。先把共位骨的权重累加到同一个代表骨，多数 8wt 顶点自然降到
    ≤4 个影响，且相邻顶点结果一致。

    max_dist 用 mod3 世界单位（cm，调用方按 0.15m/scale 换算）。
    parent<0 的独立根级辅助骨（em050 的 B178..B184，动画里带 4~6m 位移）不参与合并，
    避免把它们卷进 root。
    """
    n = len(bones)
    if n == 0:
        return []
    pos = np.array([np.asarray(world[i])[:3, 3] for i in range(n)], dtype=np.float64)
    par = [int(p) for p in parent]
    depth = [0] * n
    for i in range(n):
        d, p = 0, par[i]
        while 0 <= p < n and d < n:
            d += 1
            p = par[p]
        depth[i] = d
    uf = list(range(n))

    def find(x):
        while uf[x] != x:
            uf[x] = uf[uf[x]]
            x = uf[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            uf[rb] = ra

    limit = float(max_dist)
    for i in range(n):
        p = par[i]
        if p < 0 or p >= n:
            continue
        if float(np.linalg.norm(pos[i] - pos[p])) <= limit:
            union(i, p)
        for j in range(i + 1, n):
            if par[j] != p:
                continue
            if float(np.linalg.norm(pos[i] - pos[j])) <= limit:
                union(i, j)
    groups = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    reps = list(range(n))
    for grp in groups.values():
        root = min(grp, key=lambda x: (depth[x], x))
        for x in grp:
            reps[x] = root
    return reps


# --------------------------------------------------------------------------- #
# geometry gathering
# --------------------------------------------------------------------------- #
def gather_primitives(model, lod, scale, skip_materials=(), max_weights=4,
                      span_limits=None, uv_flip=True, bone_reps=None, bone_pos=None):
    """Collect mesh parts of the requested LOD, **one entry per mesh part**.

    这里刻意不做任何合并。早期版本按 materialIdx 把部件拼成一个大的
    primitive，省了 draw call，但代价不可逆：
      * 部件失去自己的名字/边界，程序里没法单独隐藏、替换或做命中判定；
      * 顶点缓冲一旦拼在一起就拆不回去（法线/切线/权重都按拼接后的顺序）；
      * 某个部件出问题时（破面、错贴图）也无法定位到具体是哪一块。
    所以现在每个 meshPart 单独一份数据，由 convert() 各自建 primitive 和节点。

    span_limits: {material name substring: max allowed bounding box span}.
    Mesh parts of that material wider than the limit are dropped, which filters
    out the huge effect planes (ice fog / aura sheets) baked into the model.
    """
    prims = []
    stats = {"parts": 0, "verts": 0, "tris": 0, "skipped": 0, "skipped_material": 0,
             "skipped_span": 0}
    span_limits = span_limits or {}

    mat_names_all = []
    for i in range(model.Materials.Count()):
        name = model.Materials[i]
        mat_names_all.append(name.rstrip("\x00") if isinstance(name, str) else "")
    skip_ids = {i for i, n in enumerate(mat_names_all)
                if any(s.lower() in n.lower() for s in skip_materials)}

    def span_limit_for(name):
        # "*" 是通配（对所有材质生效）：MHW 把冰雾/光环做成单个超大 mesh part，
        # 靠尺寸剔掉比按材质名匹配可靠得多，也不会只对某个模型成立。
        for key, limit in span_limits.items():
            if key == "*" or key.lower() in name.lower():
                return limit
        return None

    for source_part, mp in enumerate(model.MeshParts):
        try:
            if mp.Header.lod not in (lod, 0xffff):
                continue
            if mp.Header.materialIdx in skip_ids:
                stats["skipped_material"] += 1
                continue
            if not len(mp.Vertices) or not len(mp.Faces):
                stats["skipped"] += 1
                continue
            data = mp.traditionalMeshStructure(0)
        except Exception as exc:
            print(f"  ! part skipped ({exc.__class__.__name__}: {exc})")
            stats["skipped"] += 1
            continue

        mat_idx = mp.Header.materialIdx
        mat_name = mat_names_all[mat_idx] if mat_idx < len(mat_names_all) else ""

        limit = span_limit_for(mat_name)
        if limit is not None:
            v = np.asarray(data["vertices"], dtype=np.float32)
            if len(v):
                ext = (v.max(0) - v.min(0)) * scale
                span = float(ext.max())
                flat = float(ext.min() / span) if span > 0 else 1.0
                # 只有「又大又薄」的才算特效平面：冰雾/光环是单层布片，厚度比
                # 跨度小两三个数量级；怪物的身体/翅膀再长也是厚实的，不能误删。
                # ⚠️ 早先按「材质名含 ice 且跨度 > 12m」删，看似能用，但一旦把
                # 规则套到所有材质上，26m 长的身体会连人一起消失（只剩冰晶刺）。
                if span > limit and flat < 0.05:
                    stats["skipped_span"] += 1
                    continue

        verts = np.asarray(data["vertices"], dtype=np.float32) * scale
        norms = np.asarray(data["normals"], dtype=np.float32)
        uvs = data["uvs"][0] if data["uvs"] else None

        count = len(verts)
        if uvs is None:
            uv_arr = np.zeros((count, 2), dtype=np.float32)
        else:
            uv_arr = np.asarray(uvs, dtype=np.float32).copy()
            if uv_flip:
                # ⚠️ Mod3Mesh.decomposeVertices 为了 Blender（V 向上）把 V 存成了 1-uvY。
                # glTF / three 的 UV 原点在左上、V 向下，和 MT Framework 原始数据一致，
                # 所以这里必须翻回来；否则整张贴图上下镜像 —— 表现就是「UV 与贴图对不上」。
                # 同时 tangent.w 的手性是按原始 UV 算的，翻回来后 TBN 才正确。
                uv_arr[:, 1] = 1.0 - uv_arr[:, 1]

        # normalise normals
        lens = np.linalg.norm(norms, axis=1, keepdims=True)
        lens[lens == 0] = 1.0
        norms = norms / lens

        tan = data["tangents"]
        tan_arr = (np.asarray(tan, dtype=np.float32) if tan is not None
                   else np.zeros((count, 4), dtype=np.float32))

        joints = np.zeros((count, 4), dtype=np.uint8)
        weights = np.zeros((count, 4), dtype=np.float32)
        per_vert = {}
        for bone_id, entries in data["weightGroups"].items():
            for vidx, w in entries:
                if vidx >= count or w <= 0:
                    continue
                vm = per_vert.get(vidx)
                if vm is None:
                    per_vert[vidx] = {bone_id: w}
                else:
                    vm[bone_id] = vm.get(bone_id, 0.0) + w
        # 只丢少量尾权重时，不要把主骨也替换为绑定时碰巧共位的另一根骨。
        # 按部件决定是否尝试合并，再检查该顶点是否真的存在可合并的影响。
        # 仅当裁掉的总量超过 K+1 根等权骨之一时，才尝试共位合并。
        needs_merge = any(
            len(vm) > max_weights
            and sum(sorted(vm.values())[:-max_weights]) * (max_weights + 1) > sum(vm.values())
            for vm in per_vert.values()
        )
        for vidx, wmap in per_vert.items():
            if needs_merge and len(wmap) > max_weights:
                # >4 个影响（MHW 8wt 顶点）：先把共位骨权重并入同一代表骨。
                # 直接按权重大小取前 4 会让相邻顶点留下的骨不同（一个留颈骨、
                # 邻居留躯干骨）→ 播放动作时被相距很远的骨拉扯成「撕裂」。
                keep_original = False
                if bone_reps is not None:
                    merged = {}
                    for b, w in wmap.items():
                        rb = bone_reps[b] if 0 <= b < len(bone_reps) else b
                        merged[rb] = merged.get(rb, 0.0) + w
                    # 只超出一个影响时，若共位映射没有减少骨数且会换掉两根
                    # 主骨，直接裁掉最弱项，避免折翼时的翼膜尖刺。
                    # 其他位置沿用部件策略，以保持相邻顶点的权重连续性。
                    keep_original = (len(merged) == len(wmap) == max_weights + 1 and
                                     all(b not in merged for b in sorted(wmap, key=wmap.get, reverse=True)[:2]))
                    if not keep_original:
                        wmap = merged
                if len(wmap) > max_weights and not keep_original:
                    # 合并后仍超限：保留前 4 大，其余小权重并入 rest 距离最近的保留骨
                    items = sorted(wmap.items(), key=lambda kv: -kv[1])
                    keep = dict(items[:max_weights])
                    if bone_pos is not None:
                        for b, w in items[max_weights:]:
                            pb = bone_pos[b]
                            nb = min(keep, key=lambda kb: float(
                                np.sum((pb - bone_pos[kb]) ** 2)))
                            keep[nb] += w
                    wmap = keep
            items = sorted(wmap.items(), key=lambda kv: -kv[1])[:max_weights]
            for slot, (b, w) in enumerate(items):
                joints[vidx][slot] = b if b <= 255 else 255
                weights[vidx][slot] = w
        wsum = weights.sum(axis=1, keepdims=True)
        wsum[wsum == 0] = 1.0
        weights /= wsum


        # Face indices in a single mesh part are absolute in the shared vertex
        # buffer; Mod3MeshCollection.traditionalMeshStructure would subtract
        # vertexSub for us, but we call the single part directly.
        faces = (np.asarray(data["faces"], dtype=np.int64).reshape(-1, 3)
                 - mp.Header.vertexSub)

        prims.append({
            "part": stats["parts"],
            "sourcePart": source_part,
            "material": mat_idx,
            "material_name": mat_name,
            "lod": int(mp.Header.lod),
            # 游戏自己的「这个部件什么时候显示」条件（0 = 始终显示）。
            # 非 0 的部件在游戏里按部位状态/动作切换，详见 convert() 里的 lid 判定。
            "vis": int(mp.Header.visibleCondition),
            "shadow": int(mp.Header.shadowCast),
            "pos": verts,
            "nrm": norms,
            "tan": tan_arr,
            "uv": uv_arr,
            "joints": joints,
            "weights": weights,
            "idx": faces.astype(np.uint32),
        })

        stats["parts"] += 1
        stats["verts"] += count
        stats["tris"] += len(faces)

    return prims, stats


# --------------------------------------------------------------------------- #
# GLB writer
# --------------------------------------------------------------------------- #
class GLBWriter:
    def __init__(self):
        self.bin = bytearray()
        self.buffer_views = []
        self.accessors = []

    def _align(self):
        while len(self.bin) % 4:
            self.bin.append(0)

    def add_view(self, arr, target=None):
        self._align()
        offset = len(self.bin)
        raw = arr.tobytes()
        self.bin.extend(raw)
        view = {"buffer": 0, "byteOffset": offset, "byteLength": len(raw)}
        if target is not None:
            view["target"] = target
        self.buffer_views.append(view)
        return len(self.buffer_views) - 1

    def add_accessor(self, arr, component_type, type_str, target=None,
                     minmax=False, normalized=False):
        view = self.add_view(arr, target)
        acc = {
            "bufferView": view,
            "componentType": component_type,
            "count": int(arr.shape[0]),
            "type": type_str,
        }
        if normalized:
            acc["normalized"] = True
        if minmax:
            acc["min"] = [float(x) for x in np.atleast_1d(np.min(arr, axis=0))]
            acc["max"] = [float(x) for x in np.atleast_1d(np.max(arr, axis=0))]
        self.accessors.append(acc)
        return len(self.accessors) - 1


def guess_search_dirs(mod_dir, model_root):
    dirs = [mod_dir]
    for _ in range(3):
        parent = os.path.dirname(model_root.rstrip("/\\"))
        if parent and parent not in dirs:
            dirs.append(parent)
        break
    return dirs


def find_texture(base_name, search_dirs):
    candidates = [base_name + ".tex.png", base_name + ".png", base_name + ".tex.PNG"]
    for d in search_dirs:
        for cand in candidates:
            p = os.path.join(d, cand)
            if record_file(p):
                return p
    for d in search_dirs:
        try:
            for f in matching_names(d, prefix=base_name, suffix=".png"):
                path = os.path.join(d, f)
                if record_file(path):
                    return path
        except OSError:
            skip_cache()
            pass
    return None


# --------------------------------------------------------------------------- #
# MHW .tex → png（原模型只给了 .tex 时兜底，否则模型出来是纯色）
# --------------------------------------------------------------------------- #
# 格式依据 Feuleur/blender-mhworld-tools-suite 的 tex/tex_parser.py：
#   0x00 "TEX\0"(0x584554)  0x04 version  0x14 mip 级数
#   0x18 width  0x1c height  0x24 格式码  0xB8 起是 mipCount 个 UInt64 偏移
#
# ⚠️ 两个曾经踩过的坑（导致「贴图转换错误」）：
#   1. 格式码不是「BC1 / BC7」两档：**26/27 是 BC5**（法线双通道，16 字节/块），
#      按 BC7 勉强能解出来但整体错位；BC4（24/25）同理。
#   2. 像素起点不是固定 0x100！它随 mip 数变化（256 贴图 0x100、4096 贴图 0x120）。
#      固定 0x100 时小图恰好对、大图整片偏移。这里用「文件长度 − 整条 mip 链」
#      反推，实测 em101 四个文件尾部余量正好 0。
TEX_MAGIC = 0x584554          # "TEX\0" 小端

# 格式码 -> (类型, DDS 用的真实 DXGI 码)
# 统一用**非 sRGB** 变体：TexConv 把原始字节直接写进 PNG，颜色空间交给 glTF
# 材质侧声明（baseColor 用 SRGBColorSpace），避免 gamma 被拧两次。
TEX_FORMATS = {
    7: ("RGBA8", 28),
    9: ("RGBA8", 28),         # 原 sRGB 变体，只影响用途标记
    22: ("BC1", 71),
    23: ("BC1", 71),
    24: ("BC4", 80),
    25: ("BC4", 80),
    26: ("BC5", 83),          # ← 法线贴图，以前被当 BC7 解
    27: ("BC5", 83),
    28: ("BC6H", 95),         # 天空盒，TexConv 支持有限
    29: ("BC6H", 95),
    30: ("BC7", 98),
    31: ("BC7", 98),
}
def decode_with_dll(data, w, h, kind):
    """Retain the diagnostic entry point for RGBA output from the shared decoder."""
    try:
        pixels = decode_rgba(data, w, h, kind, dll_path=TEX_DLL)
    except (ValueError, KeyError, OSError):
        return None
    return np.frombuffer(pixels, np.uint8).reshape(h, w, 4) if pixels is not None else None

TEXCONV = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "Mod3-MHW-Importer-master", "mrl3", "TexConv.exe")
TEX_CACHE_ROOT = os.path.join(tempfile.gettempdir(), "MH-studio-texcache")


def mip_chain_bytes(w, h, mips, dxgi):
    return sum(mip_bytes(max(1, w >> i), max(1, h >> i), DXGI_KINDS[dxgi]) for i in range(max(1, mips)))


def tex_info(data):
    """解析 .tex 头，返回 {w,h,mips,fmt,kind,dxgi,start,size}；不认识的格式返回 None。"""
    if len(data) < 0x40 or struct.unpack_from("<I", data, 0)[0] != TEX_MAGIC:
        return None
    mips = struct.unpack_from("<I", data, 0x14)[0] or 1
    w, h = struct.unpack_from("<II", data, 0x18)
    fmt = struct.unpack_from("<I", data, 0x24)[0]
    if not (0 < w <= 16384 and 0 < h <= 16384 and 1 <= mips <= 32):
        return None
    kind, dxgi = TEX_FORMATS.get(fmt, (None, None))
    if kind is None:
        return None
    need = mip_chain_bytes(w, h, mips, dxgi)
    # 0xB8 起是 mipOffsets[]（uint64 × mipCount），mip0 的 offset 就是像素起点 ——
    # 这也是参考实现（blender-mhworld-tools-suite 的 tex_parser）的做法，最可靠。
    start = 0
    try:
        cand = struct.unpack_from("<Q", data, 0xB8)[0]
    except struct.error:
        cand = 0
    table_end = 0xB8 + 8 * mips
    if cand >= table_end:
        # A declared mip with a truncated payload is corrupt, not a reason to seek elsewhere.
        if cand + mip_bytes(w, h, kind) > len(data):
            return None
        start = cand
    else:
        # 头里没有可用 offset（被裁过 mip / 带额外块）→ 用文件长度反推
        start = len(data) - need
        if not (table_end <= start < len(data)):
            return None
    return {"w": w, "h": h, "mips": mips, "fmt": fmt, "kind": kind,
            "dxgi": dxgi, "start": start, "size": len(data)}


def _bc4_decode(blk):
    """BC4 / BC3-alpha 块：(n,8) uint8 -> (n,16) uint8，块内行优先展开。"""
    n = blk.shape[0]
    r0 = blk[:, 0].astype(np.int32)
    r1 = blk[:, 1].astype(np.int32)
    p8 = np.empty((n, 8), np.int32)
    p8[:, 0], p8[:, 1] = r0, r1
    for k in range(2, 8):
        p8[:, k] = ((8 - k) * r0 + (k - 1) * r1) // 7
    p6 = np.empty((n, 8), np.int32)
    p6[:, 0], p6[:, 1] = r0, r1
    for k in range(2, 6):
        p6[:, k] = ((6 - k) * r0 + (k - 1) * r1) // 5
    p6[:, 6], p6[:, 7] = 0, 255
    pal = np.where((r0 > r1)[:, None], p8, p6).astype(np.uint8)
    b = blk[:, 2:8].astype(np.uint64)
    idx = b[:, 0].copy()
    for k in range(1, 6):
        idx |= b[:, k] << np.uint64(8 * k)
    shifts = np.arange(16, dtype=np.uint64) * np.uint64(3)
    sel = ((idx[:, None] >> shifts[None, :]) & np.uint64(7)).astype(np.int64)
    return np.take_along_axis(pal, sel, axis=1).astype(np.uint8)


def _bc4_plane(blk, bw, bh):
    px = _bc4_decode(blk).reshape(bh, bw, 4, 4)
    return px.transpose(0, 2, 1, 3).reshape(bh * 4, bw * 4)


def decode_bc45(data, w, h, kind, flip_green=True):
    """BC4 → 灰度；BC5 → R/G 双通道 + 重建 Z 的法线。

    MHW 贴图是 D3D 约定（G 向下），glTF/three 用 OpenGL（G 向上），
    所以 G 要翻一次，否则凹凸方向是反的（亮的地方看起来是凹的）。
    """
    bw, bh = max(1, (w + 3) // 4), max(1, (h + 3) // 4)
    nb = bw * bh
    stride = 8 if kind == "BC4" else 16
    raw = np.frombuffer(data[: nb * stride], np.uint8)
    if raw.size < nb * stride:
        return None
    blk = raw.reshape(nb, stride)
    r = _bc4_plane(blk[:, :8], bw, bh)[:h, :w]
    if kind == "BC4":
        return np.stack([r, r, r], axis=-1)
    g = _bc4_plane(blk[:, 8:16], bw, bh)[:h, :w]
    # 与 _tex_pixels 保持一致：原样输出 R/G，B 留 0（Z 由材质阶段重建）
    b = np.zeros_like(r)
    return np.stack([r, g, b], axis=-1)


def _tex_pixels(rgba, kind):
    """把解码库输出的 RGBA 转成要写 PNG 的 RGB。

    ⚠️ 这里**不做**法线语义变换，只把两通道原样摊开成 RGB(B=0)。
    Z 重建与 G 翻转属于「材质阶段」的职责，由 embed_normal_map 统一处理。

    为什么：em124 的 `*.tex.png` 是社区工具生成的，B 通道恒为 0（实测 100%），
    下游 embed_normal_map 会从 R/G 重建 Z 并翻 G。如果解码时先翻一次，
    下游再翻一次 = 抵消，法线凹凸整体反向；而 B 也会被写成重建值再被覆盖，
    两条路径（自带 png / 现场解 tex）行为就不一致了。
    """
    if kind == "BC5":
        out = np.empty_like(rgba[..., :3])
        out[..., 0] = rgba[..., 0]
        out[..., 1] = rgba[..., 1]
        out[..., 2] = 0
        return out
    if kind == "BC4":
        # 单通道 → 灰度（库会把值放在 R）
        g = rgba[..., 0]
        return np.stack([g, g, g], axis=-1)
    return rgba if kind in ("RGBA8", "BC1", "BC3", "BC7") else rgba[..., :3]


def tex_cache_dir(mod_dir):
    """每个 mod 目录一个缓存子目录：贴图同名冲突只可能发生在不同模型之间。"""
    key = hashlib.sha1(os.path.abspath(mod_dir).encode("utf-8")).hexdigest()[:12]
    d = os.path.join(TEX_CACHE_ROOT, key)
    os.makedirs(d, exist_ok=True)
    return d


def tex_to_png(tex_path, out_dir, verbose=False, *, force=False):
    """Decode the observed source bytes and publish a verified, versioned PNG."""
    try:
        if not record_file(tex_path):
            return None
        with open(tex_path, "rb") as f:
            data = f.read()
        if not (info := tex_info(data)):
            raise ValueError("TEX 头或格式无效")
        w, h, kind = info["w"], info["h"], info["kind"]
        mip = data[info["start"]:info["start"] + mip_bytes(w, h, kind)]
        record_file(TEX_DLL)
        record_file(TEXCONV)

        def render(candidate):
            if kind == "BC6H":
                raise ValueError("暂不支持 BC6H")
            rgba = decode_with_dll(mip, w, h, kind)
            pixels = _tex_pixels(rgba, kind) if rgba is not None else None
            if pixels is None and kind in ("BC4", "BC5"):
                pixels = decode_bc45(mip, w, h, kind)
            if pixels is not None:
                Image.fromarray(pixels).save(candidate, format="PNG")
                return
            if not os.path.isfile(TEXCONV):
                raise ValueError(f"没有可用的 {kind} 解码器")
            with staging_dir(candidate.parent) as work:
                dds = work / "texture.dds"
                dds.write_bytes(_dds_header(w, h, 1, info["dxgi"]) + mip)
                subprocess.run([TEXCONV, dds, "-ft", "png", "-o", work], check=True,
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=180,
                               creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                converted = next((p for p in work.iterdir() if p.name.casefold() == "texture.png"), None)
                if converted is None:
                    raise ValueError("TexConv 未生成 PNG")
                os.replace(converted, candidate)

        out = png_cache(tex_path, data, out_dir, render, identity=decoder_identity(TEXCONV), force=force)
        if verbose:
            print(f"      {tex_path} {w}×{h} {kind} -> {out}")
        return out
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
        skip_cache()
        print(f"      ! {tex_path} 解码失败：{exc}")
        return None


def decode_missing_textures(mod_dir, mat_textures, search_dirs, verbose=True):
    """Return the exact PNG paths derived for this conversion's TEX files."""
    need = {}
    for m in mat_textures.values():
        for slot in ("albedo", "normal", "rmt", "emissive", "albedo_blend", "normal_blend"):
            b = m.get(slot)
            if not b or b in need or find_texture(b, search_dirs):
                continue
            for suffix in (".tex", ".TEX"):
                path = os.path.join(mod_dir, b + suffix)
                if record_file(path):
                    need[b] = path
                    break
    decoded = {}
    if need:
        out_dir = tex_cache_dir(mod_dir)
        for name, source in sorted(need.items()):
            if png := tex_to_png(source, out_dir, verbose=verbose):
                decoded[name] = png
        print(f"  decoded {len(decoded)}/{len(need)} textures")
    return decoded


def _safe_node_name(name, limit=40):
    """把材质名压成 glTF 节点名能用的形式（保留字母数字与 -_.@）。"""
    out = "".join(c if (c.isalnum() or c in "-_.@") else "_" for c in str(name))
    return (out.strip("_") or "part")[:limit]


def _resize_image(img, max_size):
    """按长边上限缩放。max_size <= 0 表示**保持原尺寸**（当前默认）。

    宁可产物大，也不要把 4096² 的图压到 1024²：MHW 的贴图里细节（鳞片、
    冰裂纹、眼睛高光）本来就是按全分辨率画的，缩一次就再也找不回来。
    """
    if not max_size or max_size <= 0:
        return img
    w, h = img.size
    if max(w, h) > max_size:
        ratio = max_size / float(max(w, h))
        return img.resize((max(1, int(w * ratio)), max(1, int(h * ratio))), Image.LANCZOS)
    return img


TEX_FAST = False


def _save_img(img, buf, fmt, quality=88):
    """按全局 TEX_FAST 选择编码参数（预览用 fast，正式转换用高质量）。"""
    if fmt == "jpeg":
        if TEX_FAST:
            img.save(buf, format="JPEG", quality=max(60, quality - 20))
        else:
            img.save(buf, format="JPEG", quality=quality, optimize=True, progressive=True)
    else:
        if TEX_FAST:
            img.save(buf, format="PNG", compress_level=1)
        else:
            img.save(buf, format="PNG", compress_level=6)


def embed_rmt_map(writer, path, max_size):
    """RMT (Roughness/Metallic/Translucency) → glTF metallicRoughness 贴图。

    Blender WorldShader 的 Combiner 节点直接使用非颜色数据 R、G，
    分别乘以材质的粗糙度和金属度。0.2 起始的色带属于 Mask 的 Alpha 路径。
      * glTF metallicRoughnessTexture 期望 G=粗糙、B=金属 → 通道重排
    alpha（半透皮层权重）glTF 用不上，丢掉，避免低 alpha 像素在缩放时
    把 RGB 拉黑（PIL 的 alpha 加权缩放坑）。
    """
    if Image is None:
        return None
    try:
        img = Image.open(path).convert("RGB")
    except Exception as exc:
        print(f"  ! rmt failed {path}: {exc}")
        return None
    img = _resize_image(img, max_size)
    res = Image.merge("RGB", (Image.new("L", img.size), img.getchannel("R"), img.getchannel("G")))
    buf = io.BytesIO()
    _save_img(res, buf, "png")
    data = np.frombuffer(buf.getvalue(), dtype=np.uint8)
    view = writer.add_view(data)
    return {"bufferView": view, "mimeType": "image/png"}


def embed_normal_map(writer, path, max_size, flip_y=True):
    """Rebuild a three channel normal map from MT Framework's two channel one.

    MHW stores normals in RG only and leaves B at zero, so Z has to be
    reconstructed as sqrt(1 - x^2 - y^2). The source is authored for DirectX
    (green points down), glTF/three expect OpenGL (green points up), hence the
    optional flip.
    """
    if Image is None:
        return None
    try:
        img = Image.open(path).convert("RGB")
    except Exception as exc:
        print(f"  ! normal map failed {path}: {exc}")
        return None
    img = _resize_image(img, max_size)
    a = np.asarray(img, dtype=np.float32) / 255.0
    x = a[:, :, 0] * 2.0 - 1.0
    y = a[:, :, 1] * 2.0 - 1.0
    if flip_y:
        y = -y
    z = np.sqrt(np.clip(1.0 - x * x - y * y, 0.0, 1.0))
    rgb = np.stack([x, y, z], axis=-1) * 0.5 + 0.5
    out = Image.fromarray((np.clip(rgb, 0, 1) * 255).astype(np.uint8))
    buf = io.BytesIO()
    _save_img(out, buf, "png")
    data = np.frombuffer(buf.getvalue(), dtype=np.uint8)
    view = writer.add_view(data)
    return {"bufferView": view, "mimeType": "image/png"}


def bone_local_trs(world, parent, scale):
    """Split each bone's local matrix into glTF translation/rotation/scale.

    Emitting TRS instead of a `matrix` keeps the nodes animatable: glTF ignores
    TRS when a matrix is present, and three only decomposes the matrix as a
    fallback.
    """
    out = []
    for i in range(len(world)):
        local = world[i].copy()
        local[:3, 3] *= scale
        if parent[i] >= 0:
            pm = world[parent[i]].copy()
            pm[:3, 3] *= scale
            try:
                local = np.linalg.inv(pm) @ local
            except np.linalg.LinAlgError:
                pass
        trans = local[:3, 3].copy()
        m3 = local[:3, :3].copy()
        # orthogonalise + pull out scale
        scale3 = np.linalg.norm(m3, axis=0)
        scale3[scale3 == 0] = 1.0
        rot3 = m3 / scale3
        out.append((trans, quat_from_mat3(rot3), scale3))
    return out


def quat_from_mat3(m):
    """3x3 rotation matrix -> unit quaternion (x, y, z, w)."""
    t = float(m[0, 0] + m[1, 1] + m[2, 2])
    if t > 0.0:
        s = np.sqrt(t + 1.0) * 2.0
        w = 0.25 * s
        x = (m[2, 1] - m[1, 2]) / s
        y = (m[0, 2] - m[2, 0]) / s
        z = (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        w = (m[2, 1] - m[1, 2]) / s
        x = 0.25 * s
        y = (m[0, 1] + m[1, 0]) / s
        z = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        w = (m[0, 2] - m[2, 0]) / s
        x = (m[0, 1] + m[1, 0]) / s
        y = 0.25 * s
        z = (m[1, 2] + m[2, 1]) / s
    else:
        s = np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
        w = (m[1, 0] - m[0, 1]) / s
        x = (m[0, 2] + m[2, 0]) / s
        y = (m[1, 2] + m[2, 1]) / s
        z = 0.25 * s
    q = np.array([x, y, z, w], dtype=np.float64)
    n = np.linalg.norm(q)
    return q / n if n else np.array([0.0, 0.0, 0.0, 1.0])


def bone_fn_to_node(bones):
    """boneFunction -> glTF node index. -1 is the root (first bone)."""
    mapping = {}
    for i, b in enumerate(bones):
        mapping.setdefault(b.boneFunction, i)
    mapping[-1] = 0
    return mapping


# Keyframe encodings (BonePath.buffer_type). Quaternion encodings carry four
# components, the vector ones only three, so the encoding decides the channel
# type - `usage` alone is ambiguous (usage 2/5 are scale-ish tracks that this
# exporter does not use).
QUAT_ENCODINGS = {6, 7, 11, 12, 13, 14, 15}
VEC_ENCODINGS = {1, 2, 3, 4, 5, 9}


def channel_of(path):
    """'rotation' / 'translation' / 'scale' / None for a BonePath."""
    if not path.buffer:
        # Static channel: the value lives in reference_frame, which is already
        # typed, so the encoding byte stays at 2 for quaternions too.
        if len(path.reference_frame) >= 4 and path.usage in lmtlib.USAGE_ROTATION:
            return "rotation"
        if path.usage in lmtlib.USAGE_TRANSLATION:
            return "translation"
        if path.usage in lmtlib.USAGE_SCALE:
            return "scale"
        return None
    if path.buffer_type in QUAT_ENCODINGS and path.usage in lmtlib.USAGE_ROTATION:
        return "rotation"
    if path.buffer_type in VEC_ENCODINGS and path.usage in lmtlib.USAGE_TRANSLATION:
        return "translation"
    if path.buffer_type in VEC_ENCODINGS and path.usage in lmtlib.USAGE_SCALE:
        return "scale"
    return None


def smooth_track(times, values, is_rotation, fps, max_gap_frames=2.0, passes=1):
    """3-tap 加权平均，抑制 8bit 量化关键帧的逐帧高频抖动（卡顿感来源之一）。

    LMT 关键帧是量化值（旋转 8bit/分量），解码后每帧带 ~0.5° 级别的噪声；
    密集关键帧 + 线性插值会把这个噪声原样画出来。只平滑「与两侧关键帧
    间隔都 <= max_gap_frames 帧」的内部关键帧：稀疏关键帧之间隔得远，
    混合会真把快速动作抹平，所以那些帧保持原样。端点永远保留。
    """
    n = len(times)
    if n < 5 or passes <= 0:
        return times, values
    arr = np.array(values, dtype=np.float64, copy=True)
    max_gap = max_gap_frames / fps
    for _ in range(passes):
        src = arr.copy()
        for i in range(1, n - 1):
            gl = times[i] - times[i - 1]
            gr = times[i + 1] - times[i]
            if gl <= max_gap and gr <= max_gap:
                arr[i] = 0.25 * src[i - 1] + 0.5 * src[i] + 0.25 * src[i + 1]
    if is_rotation:
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        arr /= norms
    return times, arr


def _hermite_tangents(x, y, loop=False, monotonic=True, clamp_extrema=True):
    """非均匀 Catmull-Rom 切线 + Blender「auto clamped」式过冲保护。

    LMT 的关键帧是**稀疏**的（em124 待机中位数 12 个关键帧 / 165 帧，
    即平均 11 帧一个），游戏用样条把它们连成曲线；而 glTF 的 LINEAR
    只是折线 —— 这是「动作一顿一顿」的根因。烘焙前先算出每个关键帧的
    切线，才能还原游戏的曲线形状。

    - 内部点：按相邻段斜率做**时间加权平均**（Blender auto 的近似）
    - 局部极值（两侧斜率异号）：切线置 0（auto clamped，杜绝过冲）
    - Fritsch–Carlson 单调性限制：切线不超过 3 倍较小斜率
    - 端点：循环动画用**环绕差分**，否则用单侧差分（避免循环边界速度突变）
    """
    n = len(x)
    m = np.zeros_like(y)
    if n < 2:
        return m
    d = np.diff(y, axis=0) / np.diff(x)[:, None]  # 每段斜率
    if n == 2:
        m[:] = d[0]
        return m
    for i in range(1, n - 1):
        h0 = x[i] - x[i - 1]
        h1 = x[i + 1] - x[i]
        mi = (d[i - 1] * h1 + d[i] * h0) / (h0 + h1)
        if clamp_extrema:
            # 局部极值处切线归零（Blender auto-clamped 的核心）。
            # ⚠️ 导出 glTF 曲线时必须关掉：LMT 的稀疏关键帧几乎全 K 在极值上
            # （idle 有 26% 的切线被归零），归零等于「每到关键帧就刹停」——
            # 播放起来就是用户说的「每个关键帧都顿一下」。
            # 关掉后是标准非均匀 Catmull-Rom，|m| ≤ max(|d[i-1]|,|d[i]|) 本身
            # 不会放大斜率，过冲温和。
            mi = np.where(d[i - 1] * d[i] <= 0, 0.0, mi)
        if monotonic:
            # Fritsch–Carlson 限制只适合烘焙（防止采样点之间过冲）。
            # ⚠️ 用在 CUBICSPLINE 上会把曲线压成「分段缓入缓出」= 一顿一顿，
            # 所以导出曲线时必须关掉。
            lim = 3.0 * np.minimum(np.abs(d[i - 1]), np.abs(d[i]))
            mi = np.clip(mi, -lim, lim)
        m[i] = mi
    if loop and np.allclose(y[0], y[-1], atol=1e-6):
        h0 = x[1] - x[0]
        h1 = x[-1] - x[-2]
        edge = (y[1] - y[-2]) / (h0 + h1)
        m[0] = m[-1] = np.clip(edge,
                               -3.0 * min(abs(d[0]).max(), abs(d[-1]).max()),
                               3.0 * min(abs(d[0]).max(), abs(d[-1]).max()))
    else:
        m[0] = d[0]
        m[-1] = d[-1]
    return m


def smooth_grid(arr, sigma, loop=False, is_rotation=False):
    """对等距采样轨道做高斯低通（sigma 以「采样点」为单位）。

    为什么需要：LMT 的关键帧是 8bit 量化值（约 0.7°/单位），三次样条的切线
    由相邻差商算出，会把这点噪声放大 2~3 倍 —— 表现就是「尾巴走到关键帧附近
    慢半拍、随后猛冲」。3-tap 平均只压得住 1 帧波长，实测要 sigma≈5 点
    （60fps 下 ≈ 83ms）才和手工 K 帧的参考曲线对得上。

    loop=True 走**环绕**卷积：末帧与首帧同姿，把末帧去掉参与环绕，
    接缝两侧才连续；否则端点夹取会把末尾几帧的速度压到 0，循环时停一下。
    """
    n = int(arr.shape[0])
    if sigma <= 0 or n < 4:
        return arr
    rad = min(max(1, int(round(sigma * 3))), max(1, n // 4))
    k = np.exp(-0.5 * (np.arange(-rad, rad + 1, dtype=np.float64) / sigma) ** 2)
    k /= k.sum()
    out = np.empty((n, arr.shape[1]), dtype=np.float64)
    if loop and n >= 5:
        body = np.asarray(arr[:-1], dtype=np.float64)   # 末帧 = 首帧，先摘掉
        m = body.shape[0]
        ext = body[np.arange(-rad, m + rad) % m]
        for c in range(arr.shape[1]):
            out[:-1, c] = np.convolve(ext[:, c], k, mode="valid")
        out[-1] = out[0]
    else:
        body = np.asarray(arr, dtype=np.float64)
        pad = np.vstack([np.repeat(body[:1], rad, axis=0), body,
                         np.repeat(body[-1:], rad, axis=0)])
        for c in range(arr.shape[1]):
            out[:, c] = np.convolve(pad[:, c], k, mode="valid")
    if is_rotation:
        lens = np.linalg.norm(out, axis=1, keepdims=True)
        lens[lens == 0] = 1.0
        out /= lens
    return out


def ease_loop_tail(tracks, duration, min_tail=0.08):
    """把循环动作末尾的「静止段」改成缓慢回到首帧姿势。

    LMT 的 idle 类动作最后 100~300ms 是**完全静止**的（最后几个关键帧值相同），
    按 LoopRepeat 播放时每次回到开头都会「停一下」。这里的做法（和实测最好的
    已验证过的做法）:
      1. 每条轨道找最后一个仍在变化的采样点，取中位数得 t_motion
      2. [0, t_motion] 原样保留 —— 节奏一点不改
      3. (t_motion, duration] 从收尾姿势线性（四元数按半球对齐后 nlerp）回到首帧
    末帧严格等于首帧，接缝闭合，同时尾段还在"动"而不是冻结。

    返回被处理的轨道数；0 表示这条动作本来就没有静止尾段。
    """
    if duration <= 0:
        return 0
    lasts = []
    for slot in tracks.values():
        for chan, (t, v) in slot.items():
            if len(t) < 3:
                continue
            d = np.abs(np.diff(np.asarray(v, dtype=np.float64), axis=0)).max(axis=1)
            nz = np.nonzero(d > 1e-6)[0]
            lasts.append(float(t[nz[-1] + 1]) if len(nz) else 0.0)
    if not lasts:
        return 0
    T = float(np.median(lasts))
    if duration - T < min_tail:
        return 0
    touched = 0
    for slot in tracks.values():
        for chan, (t, v) in slot.items():
            t = np.asarray(t, dtype=np.float64)
            v = np.asarray(v, dtype=np.float64)
            if len(t) < 3:
                continue
            tail = t > T + 1e-9
            if not tail.any():
                continue
            head = v[0].copy()
            if chan == "rotation" and float(np.dot(v[-1], head)) < 0.0:
                head = -head
            # 收尾姿势：T 时刻的值（采样网格上直接取最近点再线性插值）
            j = int(np.clip(np.searchsorted(t, T), 0, len(t) - 1))
            if j + 1 < len(t) and t[j + 1] > t[j]:
                a = (T - t[j]) / (t[j + 1] - t[j])
                v0 = v[j] * (1 - a) + v[j + 1] * a
            else:
                v0 = v[j]
            if chan == "rotation":
                n0 = np.linalg.norm(v0) or 1.0
                v0 = v0 / n0
                if float(np.dot(v0, head)) < 0.0:
                    head = -head
            w = ((t[tail] - T) / (duration - T))[:, None]
            nv = v0[None, :] * (1.0 - w) + head[None, :] * w
            if chan == "rotation":
                lens = np.linalg.norm(nv, axis=1, keepdims=True)
                lens[lens == 0] = 1.0
                nv /= lens
            v[tail] = nv
            slot[chan] = (t, v)
            touched += 1
    return touched


def bake_track(times, values, duration, fps, is_rotation=False, loop=False,
               keep_static=True, lowpass=0, smooth_ms=0.0):
    """按固定 fps 逐帧重采样一条轨道（三次 Hermite），返回 (times, values)。

    为什么必须烘焙：glTF 只有 STEP / LINEAR / CUBICSPLINE 三种插值。
    LMT 关键帧稀疏（待机 0.37 秒才一个），LINEAR 会画出折线，CUBICSPLINE
    的四元数分量插值不保范数。逐帧烘焙到 30fps 后 LINEAR 的两点间隔只有
    1/30 秒，等价于游戏逐帧求值 —— 这也是 **Blender 导出 glTF 的默认行为**
    （Always Sample Animations → 每帧一个关键帧 + LINEAR）。
    """
    x = np.asarray(times, dtype=np.float64)
    y = np.asarray(values, dtype=np.float64)
    if len(x) < 2:
        return np.asarray(times, dtype=np.float32), y.astype(np.float32)

    # 同一时间的重复关键帧只保留最后一个（sorted + 去重）
    order = np.argsort(x, kind="stable")
    x, y = x[order], y[order]
    keep = np.ones(len(x), dtype=bool)
    keep[:-1] = x[1:] != x[:-1]
    x, y = x[keep], y[keep]
    if len(x) < 2:
        return x.astype(np.float32), y.astype(np.float32)

    # 常量通道（整段不变）只需一个关键帧，别浪费体积
    if keep_static and np.allclose(y, y[0], atol=1e-6):
        if duration > 0:
            # 静态动作仍有 frame_count/fps 的持续时间。只留 t=0 会让 glTF
            # 动画时长变成 0（例如 MHW em001_05#212、em001_06#30）。
            return (np.asarray([0.0, duration], dtype=np.float32),
                    np.vstack([y[:1], y[:1]]).astype(np.float32))
        return (np.asarray([0.0], dtype=np.float32),
                y[:1].astype(np.float32))

    n_out = max(2, int(round(duration * fps)) + 1)
    grid = np.arange(n_out, dtype=np.float64) / fps
    # ⚠️ 这里是「动作一顿一顿」最容易复发的地方：_hermite_tangents 的两个默认
    # 保护（极值归零 / Fritsch-Carlson 3 倍限制）是为**手绘动画曲线**设计的，
    # 用在 LMT 上等于「每到一个关键帧就刹停」——LMT 的稀疏关键帧几乎全 K 在
    # 极值上（idle 有 26% 的切线会被归零）。必须和 CUBICSPLINE 分支用同一套
    # 切线，两条路径的解码结果才一致，只有采样密度不同。
    m = _hermite_tangents(x, y, loop=loop, monotonic=False, clamp_extrema=False)

    out = np.empty((n_out, y.shape[1]), dtype=np.float64)
    below = grid < x[0] - 1e-9
    above = grid > x[-1] + 1e-9
    out[below] = y[0]
    out[above] = y[-1]
    mid = ~(below | above)
    if mid.any():
        g = grid[mid]
        idx = np.clip(np.searchsorted(x, g, side="right") - 1, 0, len(x) - 2)
        h = x[idx + 1] - x[idx]
        s = (g - x[idx]) / h
        s2, s3 = s * s, s * s * s
        out[mid] = (
            (2 * s3 - 3 * s2 + 1)[:, None] * y[idx]
            + (s3 - 2 * s2 + s)[:, None] * h[:, None] * m[idx]
            + (-2 * s3 + 3 * s2)[:, None] * y[idx + 1]
            + (s3 - s2)[:, None] * h[:, None] * m[idx + 1]
        )

    if is_rotation:
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        out /= norms

    # 3-tap 低通（在均匀网格上做，只抹掉 1~2 帧波长的高频）：
    # LMT 关键帧是 8bit 量化值（~0.7° 噪声），三次样条的切线由相邻差商算出，
    # 会把这点噪声放大 2~3 倍 —— 表现就是「动作在抖」。
    # 线性插值不放大噪声（段内速度恒定）却留下折角，两者要同时解决。
    for _ in range(max(0, lowpass)):
        src = out.copy()
        out[1:-1] = 0.25 * src[:-2] + 0.5 * src[1:-1] + 0.25 * src[2:]
        if is_rotation:
            norms = np.linalg.norm(out, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            out /= norms
    # 高斯低通（σ 按毫秒折算成采样点）：3-tap 只压得住 1 帧波长，而 8bit 噪声
    # 被样条放大后是 2~4 帧的包，必须用更宽的核。σ=80ms@60fps 是实测「既压平
    # 尖峰又不糊掉动作」的折中。
    if smooth_ms > 0:
        out = smooth_grid(out, smooth_ms * 1e-3 * fps, loop=loop,
                          is_rotation=is_rotation)
    return grid.astype(np.float32), out.astype(np.float32)


def collect_motion_channels(motion, fn_to_node, scale, fps, strip_root=True,
                            smooth=1.0, scale_damp=1.0, root_rest_translation=None,
                            loop_root_reset=True):
    """Turn one LMT motion into per-node keyframe tracks.

    Returns {node_index: {"rotation": (times, quats), "translation": (times, vecs)}}
    plus stats. Keys are stored as frame *deltas*, so the running total is the
    only source of timing information.

    strip_root=True（历史参数名）不再丢弃 bone -1 的整条 translation：
    - 先减去首帧，把模型初始位置归中；
    - 再以相对位移叠加到 skeleton root（bone0）自己的本地平移上，
      保留后面的位移；
    - motion_to_animation 的 loop closure 会在 duration 处补回首帧值，
      循环动作因此按“循环末回零”收尾。loop_root_reset=False 时不做这个归零。
    strip_root=False 仍沿用旧行为：把 bone -1 的原始绝对值直接当轨道输出。
    """
    tracks = {}
    stats = {"paths": 0, "channels": 0, "unmapped": 0, "keys": 0, "bad": 0,
             "skipped": 0, "root_stripped": 0, "root_rebased": 0}
    dt = 1.0 / fps
    root_node = fn_to_node.get(-1)
    root_track = None

    for path in motion.paths:
        stats["paths"] += 1
        node = fn_to_node.get(path.bone_id)
        if node is None:
            stats["unmapped"] += 1
            continue
        chan = channel_of(path)
        if chan is None:
            stats["skipped"] += 1
            continue
        want = 4 if chan == "rotation" else 3
        try:
            keys = lmtlib.decode_keys(path)
        except Exception as exc:
            stats["bad"] += 1
            print(f"  ! motion {motion.index} bone {path.bone_id}: {exc}")
            continue
        if any(len(k.value) != want for k in keys):
            stats["bad"] += 1
            print(f"  ! motion {motion.index} bone {path.bone_id}: "
                  f"{chan} with wrong component count")
            continue

        times, values = [], []
        frame = 0
        # ⚠️ 关键帧里存的是「距上一个关键帧过了多少帧」，第一个关键帧就在第 0 帧，
        # 所以先记录再累加（旧代码先累加，整段动画被推迟了一个间隔，循环时首尾错位）
        for i, k in enumerate(keys):
            if i:
                frame += k.frame
            # duplicate timestamps break interpolators, keep the last value
            if times and abs(times[-1] - frame * dt) < 1e-9:
                values[-1] = k.value
                continue
            times.append(frame * dt)
            values.append(k.value)

        if not times:
            continue

        is_root_rebase = strip_root and path.bone_id == -1 and chan == "translation"
        slot = tracks.setdefault(node, {})
        if not is_root_rebase and chan in slot:
            # a node can hold several paths for one channel (layered tracks);
            # the longest one wins, which matches what the game ends up showing
            if len(slot[chan][0]) >= len(times):
                continue
        if chan == "rotation":
            arr = np.asarray(values, dtype=np.float64)
            norms = np.linalg.norm(arr, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            arr = arr / norms
            # keep quaternions on the same hemisphere so slerp takes the short arc
            for i in range(1, len(arr)):
                if float(np.dot(arr[i], arr[i - 1])) < 0.0:
                    arr[i] = -arr[i]
            if smooth > 0:
                _, arr = smooth_track(times, arr, True, fps,
                                      passes=max(1, round(smooth)))
        elif chan == "scale":
            if scale_damp <= 0.0:
                # 缩放通道整条丢掉。MHW 的 usage=2 会把骨骼局部缩放压到 0.49
                # ~1.46（em124 颈骨 Y 轴），glTF 的 node.scale 会**传给子骨骼**，
                # 于是整段脖子被压扁 —— 观感就是「模型扭曲」。Blender 的 lmt
                # 导入器不写缩放曲线，所以那边看不出这个问题。
                stats["scale_dropped"] = stats.get("scale_dropped", 0) + 1
                continue
            arr = np.asarray(values, dtype=np.float64)  # 缩放不能乘单位换算
            if scale_damp != 1.0:
                # 1 + (v-1)*damp：保留一点呼吸感，又不会把脖子压扁
                arr = 1.0 + (arr - 1.0) * scale_damp
            if smooth > 0:
                _, arr = smooth_track(times, arr, False, fps,
                                      passes=max(1, round(smooth)))
        else:
            arr = np.asarray(values, dtype=np.float64) * scale
            if smooth > 0:
                _, arr = smooth_track(times, arr, False, fps,
                                      passes=max(1, round(smooth)))
        if is_root_rebase:
            # 不能直接和 bone0 的本地平移塞进同一槽位（同 node 同 translation
            # 会互相覆盖）。先单独保存最长的一条，循环结束后再加到 bone0 上。
            if root_track is None or len(times) > len(root_track[0]):
                root_track = (np.asarray(times, dtype=np.float32),
                              np.asarray(arr, dtype=np.float64))
            continue
        slot[chan] = (np.asarray(times, dtype=np.float32), arr)
        stats["channels"] += 1
        stats["keys"] += len(times)

    if strip_root and root_track is not None and root_node is not None:
        rt, rv = root_track
        delta = rv - rv[0]
        if np.any(np.abs(delta) > 1e-7):
            slot = tracks.setdefault(root_node, {})
            base = slot.get("translation")
            if base is None:
                rest = (np.asarray(root_rest_translation, dtype=np.float64).reshape(1, 3)
                        if root_rest_translation is not None else
                        np.zeros((1, 3), dtype=np.float64))
                bt, bv = np.asarray([0.0], dtype=np.float32), rest
            else:
                bt, bv = base
            # 把两种采样时刻取并集；在对方没有关键帧的时刻做线性插值。
            # 结果仍是一条合法的 node0.translation 轨道，烘焙/平滑流程不变。
            ut = np.unique(np.concatenate((np.asarray(bt, dtype=np.float64), rt.astype(np.float64))))
            base_i = np.empty((len(ut), 3), dtype=np.float64)
            delta_i = np.empty((len(ut), 3), dtype=np.float64)
            for c in range(3):
                base_i[:, c] = np.interp(ut, np.asarray(bt, dtype=np.float64), bv[:, c])
                delta_i[:, c] = np.interp(ut, rt.astype(np.float64), delta[:, c])
            combined = base_i + delta_i
            # 少数动作的最后一个关键帧正好落在 duration；这时 motion_to_animation
            # 的 `< duration` closure 不会补首帧，需要在这里把循环末值归零。
            if (loop_root_reset and motion.loop_frame == 0 and len(ut) > 1
                    and abs(float(ut[-1]) - motion.frame_count * dt) < 1e-4):
                combined[-1] = combined[0]
            slot["translation"] = (ut.astype(np.float32), combined)
            if base is None:
                stats["channels"] += 1
            stats["root_rebased"] = 1
            stats["root_stripped"] = 1

    return tracks, stats


def motion_to_animation(writer, motion, fn_to_node, scale, fps, strip_root=True,
                        smooth=1.0, bake=True, bake_fps=None, interp="baked",
                        scale_damp=1.0, cubic_min_gap=0.0, dense_frac=1.0,
                        anim_smooth_ms=0.0, loop_tailfix=True,
                        root_rest_translation=None, loop_root_reset=True):
    """把一个 LMT motion 写成 glTF animation（samplers/channels/extras）。

    返回的 dict 不带 name（调用方决定命名）；动作没有可用通道时返回 None。
    add_animations（精选动作嵌入模型）与 export_motion_sets（全量动作库）
    共用这条路径，保证两边解出来的动画完全一致。

    bake=True 时把稀疏关键帧按 fps 逐帧重采样成曲线（见 bake_track）：
    glTF 的 LINEAR 只有折线，稀疏关键帧会一顿一顿。
    """
    tracks, stats = collect_motion_channels(motion, fn_to_node, scale, fps,
                                            strip_root=strip_root, smooth=smooth,
                                            scale_damp=scale_damp,
                                            root_rest_translation=root_rest_translation,
                                            loop_root_reset=loop_root_reset)
    if not tracks:
        return None

    duration = motion.frame_count / fps
    # 循环动画补一个「结尾=开头」的关键帧：LMT 最后一个关键帧落在
    # frame_count-1 附近，直接循环会在首尾之间硬跳一下
    if motion.loop_frame == 0:
        for slot in tracks.values():
            for chan, (times, values) in list(slot.items()):
                if len(times) > 1 and times[-1] < duration - 1e-4:
                    slot[chan] = (
                        np.append(times, np.float32(duration)),
                        np.vstack([values, values[0]]),
                    )

    if bake and interp != "cubic":
        # 烘焙帧率与源帧率解耦：LMT 是 30fps 手工 K 帧，渲染却跑 60fps。
        # 烘到 30fps 只是把折角变密（速度仍每 1/30 秒突变一次），
        # 烘到 60fps 后每个渲染帧刚好对应一个采样点，折角低于可见阈值。
        bfps = bake_fps or max(fps, 60.0)
        for slot in tracks.values():
            for chan, (times, values) in list(slot.items()):
                # lowpass=0：Blender 导出（Always Sample Animations）就是在 BEZIER
                # 曲线上按帧取点、不做这种 3-tap 后处理。真正的去噪交给
                # anim_smooth_ms 的高斯核（σ 可调，语义明确）。
                slot[chan] = bake_track(times, values, duration, bfps,
                                        is_rotation=(chan == "rotation"),
                                        loop=motion.loop_frame == 0,
                                        lowpass=0, smooth_ms=anim_smooth_ms)
        stats["baked"] = round(bfps)
        # 循环动作末尾的静止段 → 缓回首帧（否则每次循环都「停一下」）。
        # 放在烘焙之后：此时是等距网格，[T, dur] 的线性过渡才真正是匀速。
        if loop_tailfix and motion.loop_frame == 0:
            n = ease_loop_tail(tracks, duration)
            if n:
                stats["loop_tail"] = n

    samplers, channels = [], []
    is_loop = motion.loop_frame == 0
    dense_baked = 0
    sparse_cubic = 0
    for node, slot in sorted(tracks.items()):
        for chan, (times, values) in slot.items():
            vtype = "VEC4" if chan == "rotation" else "VEC3"
            is_rot = chan == "rotation"
            out_times = times
            out_vals = values.astype(np.float32)
            interpolation = "LINEAR"

            # 两类轨道要用两种插值，判据是「相邻关键帧间隔 ≤1.5 帧的占比」：
            #
            # ① 稀疏轨道（idle：66% 的间隔在 6 帧以上）—— 关键帧都在极值上，
            #    必须用曲线才不折线；但切线**不能归零**，否则每到一个关键帧就刹停。
            # ② 密集轨道（walk/尾巴：46%~79% 的间隔只有 1 帧）—— 数据本身就是逐帧
            #    动画，套三次样条等于用相邻差商当切线，8bit 量化噪声被放大成振铃
            #    （每 1/30 秒抖一下 = 「每个关键帧顿一下」）。这类要逐帧烘焙到
            #    渲染帧率再用 LINEAR，让折角密到不可见。
            dense = False
            if len(times) >= 3:
                dts = np.diff(np.asarray(times, dtype=np.float64)) * fps
                dense = float((dts <= 1.5).mean()) > dense_frac

            if interp == "cubic" and len(times) >= 3 and dense:
                out_times, out_vals = bake_track(
                    times, values, duration, bake_fps or max(fps, 60.0),
                    is_rotation=is_rot, loop=is_loop, lowpass=1)
                dense_baked += 1
            elif interp == "cubic" and len(times) >= 3:
                # glTF CUBICSPLINE：每个关键帧写 [inTangent, value, outTangent]，
                # 切线是「值/秒」。播放器用三次 Hermite 求值 —— 效果等同 Blender
                # 里 lmt 导入后的 BEZIER 曲线，而数据仍是稀疏关键帧。
                m = _hermite_tangents(np.asarray(times, dtype=np.float64),
                                      np.asarray(values, dtype=np.float64),
                                      loop=is_loop, monotonic=False,
                                      clamp_extrema=False)
                n = len(times)
                packed = np.empty((n * 3, values.shape[1]), dtype=np.float64)
                packed[0::3] = m
                packed[1::3] = values
                packed[2::3] = m
                packed[0] = 0.0    # 首帧 inTangent 与末帧 outTangent 被忽略
                packed[-1] = 0.0
                out_vals = packed.astype(np.float32)
                interpolation = "CUBICSPLINE"
                sparse_cubic += 1

            acc_t = writer.add_accessor(out_times, FLOAT, "SCALAR", minmax=True)
            acc_v = writer.add_accessor(out_vals, FLOAT, vtype)
            samplers.append({
                "input": acc_t,
                "output": acc_v,
                "interpolation": interpolation,
            })
            channels.append({
                "sampler": len(samplers) - 1,
                "target": {"node": node, "path": chan},
            })

    return {
        "samplers": samplers,
        "channels": channels,
        "extras": {
            "loop": motion.loop_frame == 0,
            "frames": motion.frame_count,
            "fps": fps,
            "duration": round(duration, 3),
            "index": motion.index,
        },
        "stats": stats,
        "duration": duration,
    }


def add_animations(writer, gltf, lmt_path, specs, bones, scale, fps, strip_root=True,
                   smooth=1.0, names=None, bake=True, bake_fps=None, interp="baked",
                   scale_damp=1.0, cubic_min_gap=0.0, dense_frac=1.0,
                   anim_smooth_ms=0.0, loop_tailfix=True):
    """Append glTF animations decoded from one or more LMT files.

    specs entries are (name, motion_index) or (name, motion_index, lmt_file) —
    the third item overrides `lmt_path`, because a monster's motions are spread
    over mot/<set>/<set>.lmt where each set is a *complete* alternative library
    (normal / arch-tempered / ...), not a per-body-part slice. Picking the best
    idle/walk/roar out of every set means reading from several files.

    动作名也允许写成 `set#idx`（与动作库 catalog 一致的标识）；`names` 是
    「动作工坊」保存的自定义命名映射 {set#idx: 用户起的名字}，命中就用
    用户名字作为动画名。
    """
    if not lmt_path and not any(len(s) > 2 for s in specs):
        return set()

    fn_to_node = bone_fn_to_node(bones)
    animations = gltf.setdefault("animations", [])
    cache = {}
    names = names or {}
    exported = set()

    def lmt_of(path):
        if path not in cache:
            with open(path, "rb") as source:
                cache[path] = lmtlib.LMT(source.read())
        return cache[path]

    for spec in specs:
        name, index = spec[0], spec[1]
        src = spec[2] if len(spec) > 2 and spec[2] else lmt_path
        if not src or not record_file(src):
            print(f"  ! motion {index}: lmt missing ({src})")
            continue
        try:
            motion = lmt_of(src).motion(index)
        except lmtlib.LMTError as exc:
            raise ValueError(f"{src}#{index}：{exc}") from exc
        if motion is None or not motion.paths:
            print(f"  ! motion {index} is empty, skipped")
            continue
        anim = motion_to_animation(writer, motion, fn_to_node, scale, fps,
                                   strip_root=strip_root, smooth=smooth,
                                   bake=bake, bake_fps=bake_fps, interp=interp,
                                   scale_damp=scale_damp, cubic_min_gap=cubic_min_gap,
                                   dense_frac=dense_frac,
                                   anim_smooth_ms=anim_smooth_ms,
                                   loop_tailfix=loop_tailfix,
                                   root_rest_translation=(
                                       gltf.get("nodes", [{}])[fn_to_node.get(-1, 0)]
                                       .get("translation")))
        if anim is None:
            print(f"  ! motion {index} produced no channels")
            continue
        stats = anim.pop("stats")
        duration = anim.pop("duration")
        anim["extras"]["source"] = os.path.basename(src)
        # `set#idx` 标识命中自定义命名 → 用用户起的名字
        key = name if "#" in name else None
        display = names.get(key, name) if key else name
        anim["name"] = display

        animations.append(anim)
        exported.add(name)
        print(f"  anim '{display}' <- {os.path.basename(src)}#{index}: "
               f"{len(anim['channels'])} channels, {stats['keys']} keys, {duration:.2f}s, "
               f"loop={motion.loop_frame == 0}, unmapped={stats['unmapped']} "
               f"skipped={stats['skipped']} root_rebased={stats.get('root_rebased', 0)} "
               f"bad={stats['bad']}")
    return exported


def export_motion_sets(mod3_path, out_dir, fps=60, smooth=1.0, strip_root=True,
                       scale=0.01, bake=False, anim_smooth_ms=0.0, loop_tailfix=True):
    """Publish sets at immutable filenames, then atomically switch the catalog."""
    cat_path = os.path.join(out_dir, "catalog.json")
    with staging_dir(out_dir) as work:
        catalog = _build_motion_sets(mod3_path, work, fps, smooth, strip_root, scale, bake,
                                     anim_smooth_ms, loop_tailfix)
        candidates = []
        for entry in catalog["sets"]:
            source = work / entry["file"]
            read_complete_glb(source, animations=[motion["key"] for motion in entry["motions"]])
            with source.open("rb") as f:
                digest = hashlib.file_digest(f, "sha256").hexdigest()
            entry["file"] = f"{entry['set']}-{digest}.glb"
            candidates.append((source, os.path.join(out_dir, entry["file"]), digest))
        index = work / "catalog.json"
        index.write_text(json.dumps(catalog, ensure_ascii=False), encoding="utf-8")
        with file_lock(cat_path):
            added = []
            try:
                for source, target, digest in candidates:
                    if os.path.exists(target):
                        with open(target, "rb") as f:
                            if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                                raise ValueError(f"同指纹文件内容不符：{target}")
                    else:
                        os.replace(source, target)
                        added.append(target)
                os.replace(index, cat_path)
            except (OSError, ValueError):
                for target in added:
                    os.unlink(target)
                raise
    print(f"Wrote {cat_path}: {len(catalog['sets'])} sets, {sum(s['count'] for s in catalog['sets'])} motions")
    return cat_path


def _build_motion_sets(mod3_path, out_dir, fps, smooth, strip_root, scale, bake, anim_smooth_ms, loop_tailfix):
    """把 mot/ 下所有可解析 LMT 的**全部**非空动作导出成「动作库」。

    每个 LMT set 写一个 <set>.glb（只有骨骼节点 + 动画，没有网格/贴图，
    体积几乎全是关键帧数据，每套约 10~20MB），外加 catalog.json：
        {"model": ..., "fps": ..., "sets": [{set, file, lmt, count,
          motions: [{idx, key, frames, secs, loop}]}]}

    key = "set#idx"，是「动作工坊」预览/改名以及 --auto-named 嵌入时
    唯一的稳定标识（LMT 本身没有动作名）。
    """
    print(f"Reading {mod3_path} (motion-set export)")
    model = load_mod3(mod3_path)
    bones, parent, world = bone_world_matrices(model)
    fn_to_node = bone_fn_to_node(bones)

    # 骨骼节点与正式模型完全一致（同名同层级），这样动作库 GLB 里的
    # AnimationClip 轨道名能在正式模型上直接播放（PropertyBinding 按名字找节点）
    nodes = []
    trs = bone_local_trs(world, parent, scale)
    for i, b in enumerate(bones):
        trans, rot, scl = trs[i]
        nodes.append({
            "name": f"B{i:03d}_fn{b.boneFunction}",
            "translation": [float(x) for x in trans],
            "rotation": [float(x) for x in rot],
            "scale": [float(x) for x in scl],
        })
    for i in range(len(bones)):
        if parent[i] >= 0:
            nodes[parent[i]].setdefault("children", []).append(i)

    os.makedirs(out_dir, exist_ok=True)
    catalog = {"model": os.path.splitext(os.path.basename(mod3_path))[0],
               "fps": fps, "sets": []}
    sources = all_mt_lmts(mod3_path)
    if not sources:
        raise ValueError("没有 LMT 输入，未更新动作库")
    rejected = []
    set_names = set()
    for lmt_path in sources:
        set_name = os.path.splitext(os.path.basename(lmt_path))[0]
        if set_name.casefold() in set_names:
            raise ValueError(f"动作库集合名重复：{set_name}")
        set_names.add(set_name.casefold())
        try:
            with open(lmt_path, "rb") as f:
                lf = lmtlib.LMT(f.read())
        except Exception as exc:
            rejected.append(f"{set_name}（{exc}）")
            continue

        w = GLBWriter()
        animations, motions = [], []
        decode_error = None
        invalid_entries = []
        for idx in range(lf.entry_count):
            try:
                motion = lf.motion(idx)
            except lmtlib.LMTError as exc:
                if exc.kind == "path-alias":
                    invalid_entries.append({"index": idx, "kind": exc.kind, "error": str(exc)})
                    continue
                decode_error = f"{set_name}#{idx}（{exc}）"
                break
            if motion is None or not motion.paths:
                continue
            anim = motion_to_animation(w, motion, fn_to_node, scale, fps,
                                       strip_root=strip_root, smooth=smooth,
                                       bake=bake,
                                       anim_smooth_ms=anim_smooth_ms if bake else 0.0,
                                       loop_tailfix=loop_tailfix,
                                       root_rest_translation=(
                                           nodes[fn_to_node.get(-1, 0)].get("translation")))
            if anim is None:
                continue
            stats = anim.pop("stats")
            duration = anim.pop("duration")
            anim["name"] = f"{set_name}#{idx}"
            anim["extras"]["source"] = os.path.basename(lmt_path)
            animations.append(anim)
            motions.append({
                "idx": idx,
                "key": f"{set_name}#{idx}",
                "frames": motion.frame_count,
                "secs": round(duration, 2),
                "loop": motion.loop_frame == 0,
                "channels": len(anim["channels"]),
            })

        if decode_error:
            rejected.append(decode_error)
            continue
        if not animations:
            rejected.append(f"{set_name}（无可解码动作）")
            continue

        gltf = {
            "asset": {"version": "2.0",
                      "generator": "mod3->glb motion library (MH-studio)"},
            "scene": 0,
            "scenes": [{"nodes": [0]}],
            "nodes": nodes,
            "animations": animations,
            "accessors": w.accessors,
            "bufferViews": w.buffer_views,
            "buffers": [{"byteLength": len(w.bin)}],
        }
        json_bytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
        while len(json_bytes) % 4:
            json_bytes += b" "
        while len(w.bin) % 4:
            w.bin.append(0)
        total = 12 + 8 + len(json_bytes) + 8 + len(w.bin)
        out_path = os.path.join(out_dir, f"{set_name}.glb")
        with open(out_path, "wb") as f:
            f.write(struct.pack("<III", GLB_MAGIC, 2, total))
            f.write(struct.pack("<II", len(json_bytes), CHUNK_JSON))
            f.write(json_bytes)
            f.write(struct.pack("<II", len(w.bin), CHUNK_BIN))
            f.write(w.bin)

        catalog["sets"].append({
            "set": set_name,
            "file": f"{set_name}.glb",
            # 绝对路径：动作工坊与 --auto-named 都直接用，不受运行目录影响
            "lmt": os.path.abspath(lmt_path),
            "count": len(motions),
            "motions": motions,
            **({"invalidEntries": invalid_entries} if invalid_entries else {}),
        })
        print(f"  {set_name}: {len(motions)} motions -> "
              f"{out_path} ({total / 1024 / 1024:.1f} MB)")

    if rejected:
        status = "部分集合失败" if catalog["sets"] else "全部集合无法导出"
        raise ValueError(f"{status}，未更新动作库：{'、'.join(rejected)}")
    return catalog


def load_motion_names(path, *, strict=False):
    """读取动作工坊的自定义命名映射 {set#idx: 名字}；文件不存在返回 {}。"""
    if not path or not os.path.isfile(path):
        if strict and path and path != os.devnull:
            raise ValueError(f"找不到命名文件：{path}")
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            raise ValueError("命名文件需要 JSON 对象")
        names = data.get("names", data)
        if strict and (not isinstance(names, dict) or any(not isinstance(v, str) for v in names.values())):
            raise ValueError("命名需要字符串值")
        return {str(k): str(v) for k, v in names.items() if str(v).strip()}
    except Exception as exc:
        if strict:
            raise ValueError(f"命名文件读取失败：{path}（{exc}）") from exc
        print(f"  ! names file ignored ({exc})")
        return {}


def expand_named_specs(catalog_path, names, mod3_path=None):
    """把 catalog 里「被用户起过名字」的动作展开成 --anim 规格列表。

    返回 [(set#idx, idx, lmt_path)]，配合 add_animations 的 names 映射，
    重建模型 GLB 时就会带上所有用户命名过的动作（以用户名字命名）。
    """
    with open(catalog_path, "r", encoding="utf-8") as f:
        catalog = json.load(f)
    cat_dir = os.path.dirname(os.path.abspath(catalog_path))
    model = os.path.splitext(os.path.basename(mod3_path))[0] if mod3_path else catalog.get("model", "")
    model_prefix = model.casefold().removesuffix("_00")
    if mod3_path and catalog.get("model") and catalog["model"].casefold() not in (model.casefold(), model_prefix):
        raise ValueError(f"动作库的模型 {catalog['model']} 与 {model} 不匹配")
    specs = []
    errors = []
    sets = {s["set"]: s for s in catalog.get("sets", [])}
    for key in names:
        set_name, separator, index = key.rpartition("#")
        belongs = set_name in sets or (model_prefix and set_name.casefold().startswith(model_prefix + "_"))
        if not separator or not belongs:
            continue
        group = sets.get(set_name, {})
        matching = [m for m in group.get("motions", []) if m["key"] == key]
        if len(matching) != 1 or not index.isascii() or not index.isdigit() or matching[0]["idx"] != int(index):
            errors.append(f"{key} 的动作索引缺失、重复或不符")
            continue
        lmt = group.get("lmt") or ""
        paths = [lmt] if os.path.isabs(lmt) else [os.path.join(base, lmt) for base in (cat_dir, os.path.dirname(cat_dir), os.getcwd())]
        matches = {os.path.normcase(os.path.realpath(p)): os.path.realpath(p) for p in paths if lmt and os.path.isfile(p)}
        if len(matches) != 1:
            errors.append(f"{key} 的 LMT 不存在或路径有多解：{lmt}")
            continue
        specs.append((key, int(index), next(iter(matches.values()))))
    if errors:
        raise ValueError("无法恢复命名动作：" + "；".join(errors))
    return specs


def embed_texture(writer, path, max_size, fmt="png"):
    if Image is None:
        return None
    try:
        img = Image.open(path)
    except Exception as exc:
        print(f"  ! texture failed {path}: {exc}")
        return None
    img = img.convert("RGB")
    # 注意：max_size = 0 时 _resize_image 原样返回（不降分辨率）
    img = _resize_image(img, max_size)
    buf = io.BytesIO()
    if fmt == "jpeg":
        _save_img(img, buf, "jpeg")
        mime = "image/jpeg"
    else:
        _save_img(img, buf, "png")
        mime = "image/png"
    data = np.frombuffer(buf.getvalue(), dtype=np.uint8)
    view = writer.add_view(data)
    return {"bufferView": view, "mimeType": mime}


def embed_damage_emission(writer, path, max_size, albedo_path):
    """WorldShader Combiner: multiply two sRGB samples in linear light."""
    if Image is None:
        return None
    try:
        with Image.open(path) as em, Image.open(albedo_path) as base:
            emission = _resize_image(em.convert("RGB"), max_size)
            color = base.convert("RGB")
            if color.size != emission.size:
                color = color.resize(emission.size, Image.LANCZOS)
    except (OSError, ValueError) as exc:
        print(f"  ! damage emission skipped: {exc}")
        return None
    # A 256 x 256 LUT avoids full-resolution floating point intermediates.
    s = np.arange(256, dtype=np.float64) / 255
    linear = np.where(s <= .04045, s / 12.92, ((s + .055) / 1.055) ** 2.4)
    product = np.outer(linear, linear)
    encoded = np.where(product <= .0031308, 12.92 * product,
                       1.055 * product ** (1 / 2.4) - .055)
    lut = np.rint(encoded * 255).astype(np.uint8)
    out = Image.fromarray(lut[np.asarray(emission), np.asarray(color)])
    buf = io.BytesIO()
    _save_img(out, buf, "png")
    view = writer.add_view(np.frombuffer(buf.getvalue(), dtype=np.uint8))
    return {"bufferView": view, "mimeType": "image/png"}


def material_extensions(gltf_mat, params, transmission_scale=1.0):
    """把 mrl3 里有、glTF 核心没有的渲染参数映射成 KHR_* 扩展。

    MHW 的材质模型比 glTF 2.0 核心宽得多，这里只映射**语义能对上**的几个，
    其余宁可不写（乱塞扩展只会让不同 viewer 的表现更不一致）:

      KHR_materials_transmission   ← fRefraction × fRefractionBlend
          游戏里冰/水晶走的是「半透明 + 屏幕空间折射」pass。glTF 没有屏幕空间
          折射，最接近的是 transmission（背后场景透过来）。冰的 fRefraction
          是 0.533、fRefractionBlend 1.0 → 透射 0.53，和肉眼看冰的透光量相符。
          判据要求 fTranslucency > 0.2 **且** fRefraction > 0.15：本体材质的
          fTranslucency 是 1.0（它表示"允许透光"而不是"有多透"），只有
          fRefraction 才能区分，不卡这道门会把整只龙变成玻璃。
      KHR_materials_ior            ← 1.0 + 0.6 × fRefraction
          只在写了 transmission 的材质上写。0.533 → 1.32（冰 1.31、水 1.33，
          同一区间）；不透明材质不写，否则会被当成折射体。

    没做的（以及为什么）:
      fSpecular → 语义对不上。FakeEye/FakeSphere 这两个材质在游戏里是特殊
                   shader（高光不走这条通道），字典读出来是 0，套成
                   KHR_materials_specular 会把眼睛的高光关掉；其余材质本来
                   就是 1.0，等于什么都不做。
      fFilmBlend → 不是薄膜干涉，是 MHW 自己的"油膜色偏"（破损件上常是 1.0，
                   套 KHR_materials_iridescence 会变成彩虹）；
      fSubSurfaceBlend → 没有 radius/color 贴图，套 sheen 只是加一层灰白；
      KHR_materials_volume → 需要 thickness，MHW 不提供，猜一个常量会把冰变灰。
    这些差异都已记录在实现说明中。

    返回 True 表示至少写了一个扩展。
    """
    if not params:
        return False
    refr = float(params.get("refraction") or 0.0)
    transl = float(params.get("translucency") or 0.0)
    blend = float(params.get("refraction_blend") or 0.0)
    if transl > 0.2 and refr > 0.15:
        t = max(0.0, min(1.0, refr * (blend if blend > 0.0 else 1.0)
                             * max(0.0, transmission_scale)))
        if t > 0.02:
            gltf_mat.setdefault("extensions", {})["KHR_materials_transmission"] = {
                "transmissionFactor": round(t, 4)
            }
            gltf_mat["extensions"]["KHR_materials_ior"] = {
                "ior": round(1.0 + 0.6 * refr, 3)
            }
            # 双面：冰晶是薄片，从背面看也得有折射
            gltf_mat["doubleSided"] = True
            return True
    return False


def classify_alpha(img, params=None):
    """Work out what a base colour texture's alpha channel means.

    四类，前两类是「游戏把 alpha 当覆盖率/镂空」，后两类才是真不透明度：

      * ``ice_BM``     alpha 中位 0、峰值只有 0.475（65% 像素≈0）——**覆盖率遮罩**：
        美术只标了"哪里有冰晶"，游戏的半透明 pass 靠 fTranslucency/fRefraction
        去混合，alpha 本身不是不透明度。当 BLEND 用会淡到看不见，所以要 MASK。
        这一条**必须结合 mrl3 参数**（材质的 translucency/refraction 有值）才成立，
        否则会把普通的半透明贴图误判成遮罩。
      * ``BML``        alpha 只有 0 / 255 —— 二元镂空（翅膀膜、破损洞），要 MASK。
      * ``damage_BM``  没有任何平台区的软渐变 —— 风化/贴花遮罩，不是透明度，保持 OPAQUE。
      * 其余（峰值 > 200 的渐变）才是真的半透明，BLEND。

    返回 ``(mode, cutoff)``；cutoff 只在 MASK 时有用。
    """
    if img.mode not in ("RGBA", "LA"):
        return "OPAQUE", None
    a = np.asarray(img.convert("RGBA"))[..., 3]
    if int(a.min()) == 255:
        return "OPAQUE", None
    p = params or {}
    # 「材质在游戏的半透明/折射 pass 里」的两个可靠信号：fTranslucency 有值，
    # 或材质级 alpha 系数被压得很低（ice 是 4/255 = 0.016）。
    # 不用 fRefraction 当主判据 —— 它在大约一半的怪物材质上都是默认的 0.5。
    translucent_pass = (p.get("translucency", 0.0) > 0.2
                        or p.get("alpha_coef", 1.0) < 0.1)
    low = float((a < 6).mean())
    med = float(np.median(a)) / 255.0
    amax = int(a.max())
    if translucent_pass and amax <= 160 and med < 0.1 and low > 0.35:
        # 覆盖率遮罩：0.02 的门限只丢"几乎全透"的边角，剩下的按实心画
        return "MASK", 0.02
    # share of pixels sitting between the extremes - a soft mask has plenty,
    # a hard cut-out or a painted translucent surface has almost none
    mid = float(((a > 32) & (a < 224)).mean())
    if mid < 0.02:
        return "MASK", 0.5
    if amax <= 200:
        return "BLEND", None
    return "OPAQUE", None


def load_alpha_map(path, max_size=1024):
    """把一张贴图的 alpha 读成 (h, w) 的 0..1 浮点图，供逐顶点采样。

    只缩放 alpha 单通道：PIL 对 RGBA 整体缩放会按 alpha 加权，把半透明像素
    的 RGB 拉黑，这里只关心 alpha，所以直接取通道再缩放。
    """
    if Image is None:
        return None
    try:
        img = Image.open(path).convert("RGBA")
    except Exception:
        return None
    a = img.split()[3]
    if max_size and max_size > 0 and max(a.size) > max_size:
        ratio = max_size / float(max(a.size))
        a = a.resize((max(1, int(a.width * ratio)), max(1, int(a.height * ratio))),
                     Image.LANCZOS)
    return np.asarray(a, dtype=np.float32) / 255.0


def sample_uv(tex, uv):
    """按 UV（可超出 0..1，贴图 REPEAT）双线性采样，返回 (n,) 浮点数组。"""
    h, w = tex.shape
    u = np.mod(uv[:, 0], 1.0) * (w - 1)
    v = (1.0 - np.mod(uv[:, 1], 1.0)) * (h - 1)
    x0 = np.floor(u).astype(np.int32)
    y0 = np.floor(v).astype(np.int32)
    x1 = np.clip(x0 + 1, 0, w - 1)
    y1 = np.clip(y0 + 1, 0, h - 1)
    fx = (u - x0)[:, None]
    fy = (v - y0)[:, None]
    x0 = np.clip(x0, 0, w - 1)
    y0 = np.clip(y0, 0, h - 1)
    return (
        tex[y0, x0] * (1 - fx[:, 0]) * (1 - fy[:, 0])
        + tex[y0, x1] * fx[:, 0] * (1 - fy[:, 0])
        + tex[y1, x0] * (1 - fx[:, 0]) * fy[:, 0]
        + tex[y1, x1] * fx[:, 0] * fy[:, 0]
    )


def embed_rgb_only(writer, path, max_size, fmt="png"):
    """不带 alpha 的贴图（保留原 RGB，不做任何预乘/合成）。

    冰壳层用：alpha 走逐顶点 COLOR_0，贴图这边必须是纯 RGB，否则
    baseColorTexture.a × COLOR_0.a 会把浓度平方一次，冰壳会淡到看不见。
    """
    if Image is None:
        return None
    try:
        img = Image.open(path).convert("RGBA").convert("RGB")
    except Exception as exc:
        print(f"  ! texture failed {path}: {exc}")
        return None
    img = _resize_image(img, max_size)
    buf = io.BytesIO()
    if fmt == "jpeg":
        _save_img(img, buf, "jpeg", quality=90)
        mime = "image/jpeg"
    else:
        _save_img(img, buf, "png")
        mime = "image/png"
    return {
        "bufferView": writer.add_view(np.frombuffer(buf.getvalue(), dtype=np.uint8)),
        "mimeType": mime,
    }


def embed_albedo(writer, path, max_size, fmt="jpeg", alpha_boost=1.0, params=None,
                 damage_surface=False):
    """Embed a base colour texture, keeping alpha wherever it carries meaning.

    JPEG cannot store alpha, so anything that is not fully opaque has to stay
    PNG - that is the only way the ice ends up translucent and the membrane
    holes end up actually cut out.

    ``params`` 是该材质的 mrl3 渲染参数（fTranslucency / fRefraction / alpha_coef），
    用来判断 alpha 到底是「覆盖率遮罩」还是真的不透明度。

    Returns ``(image_dict, alpha_mode, alpha_cutoff)``.
    """
    if Image is None:
        return None, "OPAQUE", None
    try:
        img = Image.open(path).convert("RGBA")
    except Exception as exc:
        print(f"  ! texture failed {path}: {exc}")
        return None, "OPAQUE", None

    mode, cutoff = classify_alpha(img, params)
    # SKM001 的破损表面用 Albedo_A 混合。断口周围还覆盖一圈透明面。
    if (damage_surface and (params or {}).get("shader") == "CBMhMaterialSKM001Local"
            and mode == "OPAQUE" and img.getchannel("A").getextrema()[0] < 255):
        mode = "BLEND"
    # ⚠️ Resample RGB and alpha separately. PIL weights RGBA resampling by
    # alpha, which drags the colour of low-alpha pixels toward black - on this
    # set it turned the ice from mean RGB 148/194/220 into 59/76/85 and made
    # the whole creature look muddy. Colour must never be filtered through
    # coverage.
    rgb_img = _resize_image(img.convert("RGB"), max_size)
    alpha_img = img.getchannel("A")
    if alpha_img.size != rgb_img.size:
        alpha_img = alpha_img.resize(rgb_img.size, Image.LANCZOS)

    buf = io.BytesIO()
    if mode == "OPAQUE":
        if fmt == "jpeg":
            _save_img(rgb_img, buf, "jpeg")
            mime = "image/jpeg"
        else:
            _save_img(rgb_img, buf, "png")
            mime = "image/png"
    else:
        a = np.asarray(alpha_img, dtype=np.float32)
        if alpha_boost != 1.0:
            a = np.clip(a * alpha_boost, 0.0, 255.0)
        out = rgb_img.convert("RGBA")
        out.putalpha(Image.fromarray(a.astype(np.uint8)))
        _save_img(out, buf, "png")
        mime = "image/png"
    data = np.frombuffer(buf.getvalue(), dtype=np.uint8)
    view = writer.add_view(data)
    return {"bufferView": view, "mimeType": mime}, mode, cutoff


def _is_layer_overlay(name):
    """材质名是不是我们额外叠上去的「叠加层」（tAlbedoBlendMap 那一层）。

    早期叫 `_icelayer`（只想到 em124 的冰），现在统一叫 `_blendlayer`：
    苔藓、积雪、污渍都是同一套机制，不该跟某个模型绑定。旧名继续识别。
    """
    n = (name or "").lower()
    return "icelayer" in n or "blendlayer" in n


def _eye_center(prims):
    """眼球部件（Ch_FakeEye）整体中心，作为眼皮的判定锚点。"""
    for p in prims:
        if "fakeeye" in (p.get("material_name") or "").lower():
            return p["pos"].mean(axis=0)
    return None


def _drop_eye_lids(prims, eye_center, max_verts=600, radius=0.30):
    """删掉盖在眼球上的「眼皮」小片。

    眼皮不是 body 整体的一部分，而是 body 材质里的一个**独立 mesh part**
    （em124 上是 106 顶点 / 172 三角、0.70x0.27x0.15 m，正压在眼球上）。
    所以只删这一片就够了，body 其余三角形保持原样。
    """
    kept, dropped = [], []
    for p in prims:
        name = (p.get("material_name") or "").lower()
        if "body" not in name or _is_layer_overlay(name) or len(p["pos"]) > max_verts:
            kept.append(p)
            continue
        d = float(np.linalg.norm(p["pos"].mean(axis=0) - eye_center))
        if d < radius:
            dropped.append(p)
        else:
            kept.append(p)
    for p in dropped:
        print(f"  drop eye lid: part {p['part']:3} ({p['material_name']}, "
              f"{len(p['pos'])} verts / {len(p['idx']) // 3} tris)")
    return kept


def _eye_open(body_prims, prims, radius):
    """在 body 网格上挖出眼洞（按眼球中心删三角形）。

    眼睛部件（Ch_FakeEye）本来就存在，但头部几何把它整个包住 —— 看起来
    永远闭眼。游戏里眼睑是 shader/形态键控制的，glTF 没法复现，所以这里
    直接在 body 上删掉眼球附近的一小片三角形，让眼球露出来。
    """
    centers = []
    for p in prims:
        if "fakeeye" not in (p.get("material_name") or "").lower():
            continue
        v = p["pos"]
        posx = v[v[:, 0] > 0]
        negx = v[v[:, 0] < 0]
        if len(posx):
            centers.append(posx.mean(axis=0))
        if len(negx):
            centers.append(negx.mean(axis=0))
    if not centers:
        print("  ! --open-eyes: 没找到 FakeEye 部件，跳过")
        return 0
    removed = 0
    for p in body_prims:
        idx = p["idx"].reshape(-1, 3)
        if not len(idx):
            continue
        tri = p["pos"][idx].mean(axis=1)
        keep = np.ones(len(idx), dtype=bool)
        for c in centers:
            keep &= np.linalg.norm(tri - c, axis=1) > radius
        if keep.all():
            continue
        removed += int((~keep).sum())
        p["idx"] = idx[keep].reshape(-1).astype(np.uint32)
    print(f"  open-eyes: 删掉 {removed} 个 body 三角形（半径 {radius} m，"
          f"眼心 {len(centers)} 个）")
    return removed


def convert(mod3_path, out_path, lod=1, tex_size=0, with_textures=True, scale=0.01,
            skip_materials=("FakeSphere",), span_limits=None, tex_format="jpeg",
 lmt_path=None, anims=(), fps=60, strip_root=True, smooth=1.0, names=None,
            bake=True, bake_fps=None, interp="baked", scale_damp=1.0,
            cubic_min_gap=0.0, dense_frac=1.0,
            normal_size=0, rmt_size=0, alpha_boost=1.0,
            drop_albedo=None, force_alpha=(),
            blend_strength=0.5, shell_min_alpha=0.06, uv_flip=True,
            normal_strength=1.0, open_eyes=0.0, drop_eye_lid=False, spring_path=None,
            material_ext=True, anim_smooth_ms=100.0, loop_tailfix=True,
            metal_scale=1.0, rough_scale=1.0, transmission_scale=1.0,
            double_sided=True, required_anims=()):
    if same_output(mod3_path, out_path):
        raise ValueError("GLB 输出不能覆盖源 MOD3")
    record_file(mod3_path)
    print(f"Reading {mod3_path}")
    model = load_mod3(mod3_path)

    # Mod3Materials.__getitem__ returns the material name string; iterating the
    # container yields the raw structs instead.
    mat_names = []
    for i in range(model.Materials.Count()):
        name = model.Materials[i]
        if not isinstance(name, str):
            name = getattr(name, "materialName", str(name))
        mat_names.append(name.rstrip("\x00"))
    print(f"  bones={model.Header.boneCount} parts={model.Header.meshCount} materials={len(mat_names)}")

    mod_dir = os.path.dirname(mod3_path)
    base = os.path.splitext(os.path.basename(mod3_path))[0]
    mrl3_path = os.path.join(mod_dir, base + ".mrl3")
    if not record_file(mrl3_path):
        mrl3_path = next((p for name in matching_names(mod_dir, suffix=".mrl3")
                          if record_file(p := os.path.join(mod_dir, name))), None)
    mat_textures = load_material_textures(mrl3_path, mat_names)

    # 游戏自己的材质渲染参数（mrl3 属性块）：fBaseMapFactor / fMetalic / fRoughness /
    # fTranslucency / fRefraction / fAlphaTestControl / fEmissiveMapFactor ...
    # 有了它就不用再按模型名手工加 --force-alpha，材质语义直接从游戏数据来。
    params_by_name = {}
    raw_params = {}
    try:
        import mrl3_params as mrl3p
        raw_params = mrl3p.parse(mrl3_path) if mrl3_path else {}
        for nm in mat_names:
            info = raw_params.get(material_hash(nm) & 0xFFFFFFFF)
            if info:
                params_by_name[nm] = mrl3p.render_params(info)
                if info["entries_status"] != "complete" or info["properties_status"] != "complete":
                    print(f"  ! mrl3 {nm}：条目 {info['entries_status']}，属性 {info['properties_status']}")
        # 缺块/字段表对不上的材质：退回 Master_MtList.mrl3 里该着色器的默认值
        master = mrl3p.master_defaults(mod_dir)
        if master:
            fallback = 0
            for nm in mat_names:
                cur = params_by_name.get(nm)
                if cur and not cur.get("suspect"):
                    continue
                shader = (cur or {}).get("shader") or ""
                dflt = master.get(shader)
                if dflt:
                    params_by_name[nm] = dict(dflt, from_master=True,
                                               source_entries_status=(cur or {}).get("entries_status"),
                                               source_properties_status=(cur or {}).get("properties_status"))
                    fallback += 1
            if fallback:
                print(f"  mrl3 参数缺失的 {fallback} 个材质 → 用 Master_MtList 默认值")
        if params_by_name:
            print(f"  mrl3 render params: {len(params_by_name)}/{len(mat_names)} 个材质")
    except Exception as exc:
        print(f"  ! mrl3 参数读取失败（{exc}），退回贴图启发式")
        mrl3p = None
    print(f"  material texture map: {json.dumps(mat_textures, ensure_ascii=False)}")

    # Keep every damage part, including standalone tails and unpaired overlays.
    # Pair metadata only controls the preview. Explicit filters remain opt-in.
    damage_ids = {i for i, name in enumerate(mat_names)
                  if "damage" in ((mat_textures.get(name) or {}).get("albedo") or "").lower()}
    pairs = damage_pairs(mod3_path, model, lod, damage_ids)
    dropped = []
    if drop_albedo:
        for name in mat_names:
            albedo = (mat_textures.get(name) or {}).get("albedo") or ""
            if any(s.lower() in albedo.lower() for s in drop_albedo):
                dropped.append(name)
    if dropped:
        print(f"  dropping damaged part materials: {dropped}")
        skip_materials = tuple(skip_materials) + tuple(dropped)

    bones, parent, world = bone_world_matrices(model)
    bone_count = len(bones)
    print(f"  bone world matrices: {bone_count}")

    # coincident bone reps + rest positions (used only for verts with >4 influences; world is cm)
    bone_reps = coincident_bone_reps(bones, parent, world, 0.15 / max(scale, 1e-9))
    bone_pos = np.array([np.asarray(world[i])[:3, 3] for i in range(bone_count)],
                        dtype=np.float64)
    prims, stats = gather_primitives(model, lod, scale, skip_materials,
                                     span_limits=span_limits, uv_flip=uv_flip,
                                     bone_reps=bone_reps, bone_pos=bone_pos)
    retained = {p["vis"] for p in prims}
    pairs = {v: n for v, n in pairs.items() if v in retained and n in retained}
    print(f"  lod={lod} parts={stats['parts']} verts={stats['verts']} tris={stats['tris']} "
          f"skipped={stats['skipped']} skipped_material={stats['skipped_material']} "
          f"skipped_span={stats['skipped_span']}")

    if open_eyes > 0:
        body_prims = [
            p for p in prims
            if "body" in (p.get("material_name") or "").lower()
            and not _is_layer_overlay(p.get("material_name") or "")
        ]
        _eye_open(body_prims, prims, open_eyes)

    # 眼皮部件（visibleCondition == 90，如 em124 的 106 顶点小片）：
    # 以前直接删掉，glTF 里就没有「闭眼」这个状态了。现在**保留几何**，
    # 在 node/mesh 的 extras 里标出来，由工坊决定什么时候显示 ——
    # 默认隐藏（保持睁眼），眨眼/闭眼时把它显出来即可。
    # --drop-eye-lid 仍保留：显式删除，回到旧行为。
    eye_c = _eye_center(prims)
    for p in prims:
        name = (p.get("material_name") or "").lower()
        p["lid"] = bool(
            p.get("vis") == 90
            or (0 < p.get("vis", 0) < 100 and eye_c is not None
                and "body" in name and not _is_layer_overlay(name)
                and len(p["pos"]) <= 600
                and float(np.linalg.norm(p["pos"].mean(axis=0) - eye_c)) < 0.30)
        )
    if any(p["lid"] for p in prims):
        print(f"  eye lid parts kept: "
              f"{[p['part'] for p in prims if p['lid']]}（默认隐藏，可按需显示）")
    if drop_eye_lid:
        if eye_c is None:
            print("  ! drop-eye-lid: 没找到 FakeEye 部件，跳过")
        else:
            prims = _drop_eye_lids(prims, eye_c)
            for p in prims:
                p["lid"] = False

    w = GLBWriter()

    # ---- skin -------------------------------------------------------------
    ibm = np.zeros((bone_count, 4, 4), dtype=np.float32)
    for i in range(bone_count):
        m = world[i].copy()
        m[:3, 3] *= scale
        try:
            inv = np.linalg.inv(m)
        except np.linalg.LinAlgError:
            inv = np.eye(4)
        # glTF matrices are column-major
        ibm[i] = inv.T.astype(np.float32)
    ibm = np.ascontiguousarray(ibm).reshape(bone_count, 16)
    ibm_accessor = w.add_accessor(ibm, FLOAT, "MAT4") if bone_count else None

    nodes = []
    trs = bone_local_trs(world, parent, scale)
    for i, b in enumerate(bones):
        trans, rot, scl = trs[i]
        nodes.append({
            "name": f"B{i:03d}_fn{b.boneFunction}",
            "translation": [float(x) for x in trans],
            "rotation": [float(x) for x in rot],
            "scale": [float(x) for x in scl],
        })
    for i in range(bone_count):
        if parent[i] >= 0:
            p = nodes[parent[i]]
            p.setdefault("children", []).append(i)

    # ---- materials --------------------------------------------------------
    search_dirs = [os.path.dirname(mod3_path)]
    derived_pngs = decode_missing_textures(search_dirs[0], mat_textures, search_dirs, verbose=False) if with_textures else {}

    def resolved_texture(base_name):
        return find_texture(base_name, search_dirs) or derived_pngs.get(base_name)
    materials = []
    images = []
    textures = []
    tex_cache = {}

    def add_texture(base_name, embed_fn, max_size, owner="", **kwargs):
        """Embed a texture once per **material** and return its glTF texture index.

        key 里带 owner（材质名）：不同材质即使引用同名贴图，也各存一份，
        不做跨材质共享/合并。这样每个材质在 GLB 里是自洽的（它引用的
        image/texture 下标只属于它），改一个材质不会牵动另一个。

        kwargs 透传给 embed_fn（法线贴图的 flip_y 就靠它跟着 UV 的 V 走）。
        """
        if not with_textures or not base_name:
            return None
        key = (owner, base_name.lower(), embed_fn.__name__, max_size,
               tuple(sorted(kwargs.items())))
        if key in tex_cache:
            return tex_cache[key]
        path = resolved_texture(base_name)
        if not path:
            tex_cache[key] = None
            return None
        img = embed_fn(w, path, max_size, **kwargs)
        if not img:
            skip_cache()
            tex_cache[key] = None
            return None
        images.append(img)
        textures.append({"sampler": 0, "source": len(images) - 1})
        idx = len(textures) - 1
        tex_cache[key] = idx
        print(f"    texture {base_name} <- {os.path.basename(path)}")
        return idx

    # materials that no surviving primitive uses (the dropped damaged parts)
    # would only cost texture bytes - keep the entry for index stability, but
    # do not embed anything for it
    used_mats = {p["material"] for p in prims}
    blend_mat_of = {}  # 基础材质索引 -> 叠加层材质索引
    pending_blend = []

    for mat_idx, name in enumerate(mat_names):
        gltf_mat = {
            "name": name,
            "pbrMetallicRoughness": {
                "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                # MHW's _RMT green channel marks a lot of the skin as metal, but
                # a metallic surface has nothing to reflect without an
                # environment map, so those areas render flat black. The pet has
                # no IBL, so metalness is switched off and only roughness is
                # taken from the map.
                "metallicFactor": 0.0,
                "roughnessFactor": 1.0,
            },
            "doubleSided": double_sided,
        }
        if mat_idx not in used_mats:
            materials.append(gltf_mat)
            continue
        tex_info = mat_textures.get(name, {})
        rp = params_by_name.get(name) or {}
        if rp.get("suspect"):
            # 字段表错位（个别版本/变体的属性块）→ 只留贴图，参数全部走默认
            print(f"    {name}: mrl3 属性块校验失败（量纲越界），参数忽略")
            rp = {}
        force_cutoff = None
        has_blend_layer = bool(tex_info.get("albedo_blend")) and blend_strength > 0

        # ---- 游戏参数直接落到 glTF 材质 ------------------------------------
        # fBaseMapFactor 就是游戏里乘在基础色上的系数；fMetalic / fRoughness
        # 乘在 RMT 贴图上；fEmissiveMapFactor + bEmissive 决定自发光。
        if rp:
            pbr = gltf_mat["pbrMetallicRoughness"]
            base = rp.get("base_color") or [1.0, 1.0, 1.0, 1.0]
            # 眼睛/假球用 [0,0,0,1] 表示"基础色不来自贴图"，照抄会把它们变全黑
            if max(base[:3]) >= 0.5:
                pbr["baseColorFactor"][:3] = [round(float(v), 4) for v in base[:3]]
            # 只接受 0.05~1 之间的 alpha：再低就是"几乎不显示"的中间态（例如
            # 破损件的淡入系数 0.016），直接搬过来等于让模型消失
            if 0.05 <= base[3] < 1.0:
                pbr["baseColorFactor"][3] = round(float(base[3]), 4)
            if tex_info.get("rmt"):
                # 实时预览面板里调的是「乘数」，导出时必须乘回去，否则
                # 预览调好的观感和最终模型不一致
                pbr["metallicFactor"] = round(
                    min(1.0, float(rp.get("metallic", 1.0)) * metal_scale), 4)
                pbr["roughnessFactor"] = round(
                    min(1.0, float(rp.get("roughness", 1.0)) * rough_scale), 4)
            emis = rp.get("emissive") or [0.0, 0.0, 0.0]
            if max(emis) > 0.01:
                gltf_mat["emissiveFactor"] = [round(float(v), 4) for v in emis[:3]]
            print(f"    {name}: 游戏参数 {rp['shader'] or '?'} · "
                  f"translucency={rp['translucency']:.2f} refraction={rp['refraction']:.2f} "
                  f"coef={rp['alpha_coef']:.3f} flag={rp['alpha_flag']} "
                  f"metal={rp['metallic']:.2f} rough={rp['roughness']:.2f}")
            # 折射/透射等 glTF 核心没有的部分（--no-material-ext 可关掉）
            source = raw_params.get(material_hash(name) & 0xFFFFFFFF)
            props = (source or {}).get("properties") or {}
            profile = emission_profile(mod3_path, source)
            # Verified EM100 body uses diffuse translucency, not glass. Do not
            # change the older refraction heuristic for ice or other shaders.
            diffuse_body = (not rp.get("from_master") and
                            rp["shader"] == "CBMhMaterialEM100Local" and
                            tex_info.get("albedo") == "em013_00_BML" and
                            props.get("fRefractionBlend") == 0)
            if profile:
                # The neutral volume has no active refraction blend. Preserve
                # its optional emission tracks without forcing a glass surface.
                gltf_mat.setdefault("extras", {})["mhwEmission"] = profile
            elif material_ext and not diffuse_body and material_extensions(gltf_mat, rp,
                                                   transmission_scale):
                exts = gltf_mat.get("extensions") or {}
                print(f"    {name}: 材质扩展 "
                      f"{', '.join(k.replace('KHR_materials_', '') for k in exts)}")

        # albedo is embedded separately: its alpha channel decides whether the
        # material is opaque, blended or alpha-tested
        albedo = tex_info.get("albedo")
        if "mhwEmission" in gltf_mat.get("extras", {}):
            albedo = None
        alpha_mode = "OPAQUE"
        albedo_idx = None
        auto_cutoff = None
        if with_textures and albedo:
            key = ("albedo", name, albedo.lower(), tex_size, alpha_boost)
            if key not in tex_cache:
                img, mode, cut = None, "OPAQUE", None
                path = resolved_texture(albedo)
                if path:
                    img, mode, cut = embed_albedo(w, path, tex_size, tex_format,
                                                  alpha_boost, params=rp,
                                                  damage_surface=mat_idx in damage_ids)
                    if not img:
                        skip_cache()
                    if img:
                        images.append(img)
                        textures.append({"sampler": 0, "source": len(images) - 1})
                        print(f"    texture {albedo} <- "
                              f"{os.path.basename(path)} (alpha={mode}"
                              f"{'' if cut is None else ' %.3f' % cut})")
                tex_cache[key] = (len(textures) - 1 if img else None, mode, cut)
            albedo_idx, alpha_mode, auto_cutoff = tex_cache[key]
            if albedo_idx is not None:
                gltf_mat["pbrMetallicRoughness"]["baseColorTexture"] = {
                    "index": albedo_idx
                }
            else:
                print(f"    ! albedo not found for {name}: {albedo}")

        # force_alpha overrides the alpha classification per material, as
        # "substring:mode[:value]". mode = opaque / mask / blend；mask 的 value
        # 是 cutoff，blend 的 value 是整体不透明度。
        # MHW 的冰晶在游戏里是半透明的，但在图集里 2/3 的三角落在全透区：
        # 按 OPAQUE 画就是把它们全实心画出来（像石头），按 BLEND 画才对。
        forced = False
        force_opacity = None
        for spec in force_alpha:
            parts = spec.split(":")
            key = parts[0].lower()
            if not key or key not in name.lower():
                continue
            mode = (parts[1] if len(parts) > 1 else "opaque").upper()
            value = float(parts[2]) if len(parts) > 2 else None
            cutoff = None
            opacity = None
            if mode == "MASK":
                cutoff = value if value is not None else 0.02
            elif mode == "BLEND":
                opacity = value if value is not None else 0.75
            if mode != alpha_mode:
                print(f"    {name}: {alpha_mode} -> {mode}"
                      f"{'' if value is None else f' {value}'} (forced)")
            alpha_mode = mode
            force_cutoff = cutoff
            force_opacity = opacity
            forced = True

        # 有 blend 层时基础色贴图的 alpha 是「冰层遮罩」而不是不透明度
        # （BML 里有 1.5% 的 alpha=0 像素，按 MASK 剪裁就在身上打出一片漏洞）。
        # alpha 是二元镂空（1.54% 全透，集中在 UV 图集右下 = 翅膀膜/尾鳍），
        # 这是真实的破洞，不是「冰壳遮罩」。之前一律强制 OPAQUE 把它填上了，
        # 表现就是「body 的透明通道在导出模型里消失了」。保留 classify_alpha
        # 的判断（MASK 0.5），只在确实需要时说 --force-alpha body:opaque。
        if has_blend_layer and not forced and alpha_mode == "BLEND":
            # 例外：alpha 是渐变（不是二元）时才是 blend 遮罩，这时本体保持 OPAQUE，
            # 真正的半透明交给 icelayer
            print(f"    {name}: BLEND -> OPAQUE (albedo alpha is a gradient blend mask, "
                  f"real transparency comes from {tex_info['albedo_blend']})")
            alpha_mode = "OPAQUE"

        if alpha_mode == "BLEND":
            # 真正的半透明（冰晶 / 冰壳）。depthWrite=false 由 three 按
            # transparent 自动处理，同深度层用 LEQUAL 稳定贴合。
            gltf_mat["alphaMode"] = "BLEND"
            if force_opacity is not None:
                gltf_mat["pbrMetallicRoughness"]["baseColorFactor"][3] = force_opacity
        elif alpha_mode == "MASK":
            gltf_mat["alphaMode"] = "MASK"
            if force_cutoff is not None:
                gltf_mat["alphaCutoff"] = force_cutoff
            elif auto_cutoff is not None:
                gltf_mat["alphaCutoff"] = auto_cutoff
            else:
                gltf_mat["alphaCutoff"] = 0.5

        # ⚠️ 法线的 G 通道必须跟着 UV 的 V 一起翻：DirectX 的法线贴图 G 朝下，
        # 而 Mod3Mesh 先把 V 翻成 Blender 约定（此时 G 也要翻才能对上），
        # 我们又把它翻回 glTF 约定 —— 那 G 就必须保持原样，否则凹凸整体反向。
        normal_idx = add_texture(tex_info.get("normal"), embed_normal_map, normal_size, name,
                                 flip_y=not uv_flip)
        if normal_idx is not None:
            # 参考材质里法线强度是 1.75（眼睛 1.0）。觉得凹凸太夸张就传
            # --normal-strength 1 拉回 glTF 的默认语义。
            # ⚠️ 别把这个值赋给 `scale`——那会覆盖掉同名的「单位换算」参数
            # （0.01），随后被 add_animations 当成骨架缩放用，动画里的根骨
            # 平移会被放大 175 倍，模型直接飞出视野。
            nrm_scale = normal_strength
            gltf_mat["normalTexture"] = {"index": normal_idx, "scale": nrm_scale}

        # OZK001's static damage combiner reads the map even with bEmissive
        # off. Restrict this exception to the verified texture pair. Never
        # replace a missing mask with uniform emission over the whole part.
        if (with_textures and rp and not rp.get("from_master") and
                rp.get("shader") == "CBMhMaterialOZK001Local" and
                tex_info.get("albedo") == "em013_00_damage_BML" and
                tex_info.get("emissive") == "em013_00_damage_EM" and
                props.get("bEmissive") is False and albedo_idx is not None):
            rgb = (props.get("fEmissiveMapFactor") or [])[:3]
            if len(rgb) == 3 and all(np.isfinite(v) and v >= 0 for v in rgb) and max(rgb) > 0:
                em_idx = add_texture(tex_info["emissive"], embed_damage_emission,
                                     tex_size, name, albedo_path=resolved_texture(albedo))
                if em_idx is not None:
                    strength = max(1.0, *rgb)
                    gltf_mat["emissiveTexture"] = {"index": em_idx}
                    gltf_mat["emissiveFactor"] = [float(v / strength) for v in rgb]
                    if material_ext and strength > 1:
                        gltf_mat.setdefault("extensions", {})["KHR_materials_emissive_strength"] = {
                            "emissiveStrength": float(strength)}

        # RMT 非颜色数据：R=粗糙度、G=金属度。
        # embed_rmt_map 重排成 glTF 的 G=粗糙、B=金属。
        rmt_idx = add_texture(tex_info.get("rmt"), embed_rmt_map, rmt_size, name)
        if rmt_idx is not None:
            pbr = gltf_mat["pbrMetallicRoughness"]
            pbr["metallicRoughnessTexture"] = {"index": rmt_idx}
            # ⚠️ 这里以前硬写 1.0，把上面按 mrl3 fMetalic/fRoughness × 实时预览
            # 倍率算好的值全盖掉了 —— 结果是「读了游戏参数但永远等于 1」。
            # 只有 rp 缺失（参数块读不出来）时才退回 1.0，等于直接用贴图。
            if not rp:
                pbr["metallicFactor"] = round(min(1.0, max(0.0, metal_scale)), 4)
                pbr["roughnessFactor"] = round(min(1.0, max(0.0, rough_scale)), 4)
        materials.append(gltf_mat)

        # 冰壳层的材质要等所有基础材质都追加完再建，否则会打乱
        # 「mod3 材质序号 == glTF materials 下标」的对应关系
        if has_blend_layer:
            pending_blend.append((mat_idx, name, tex_info["albedo_blend"],
                                  tex_info.get("normal_blend")))

    # ---- 第二层：半透明冰壳 -----------------------------------------------
    # 游戏里这个材质是「本体 + 冰壳」两层，冰壳用 tAlbedoBlendMap 的半透明
    # 覆盖在全身（本体 98% 不透明，冰壳才是最外层看到的东西）。glTF 没有叠加
    # 层，只能把同一份几何再画一遍：共用同一批 accessor，只换材质，等于零额外
    # 顶点开销；两层深度完全相同，透明层 depthWrite=false 时按 LEQUAL 稳定贴
    # 上去，不会 z-fighting。
    # ---- 第二层：半透明冰壳 -----------------------------------------------
    # 游戏里这个材质是「本体 + 冰壳」两层：同一份几何画两遍，第二遍用
    # tAlbedoBlendMap 的半透明覆盖（本体几乎不透明，冰壳才是最外层看到的）。
    # glTF 没有叠加层，只能照做 —— 共用同一批 accessor，只换材质。
    #
    # 关键：冰壳的「哪里是冰」全在 blend 贴图的 alpha 里（4.6% 不透明 /
    # 44.8% 中间值 / 50.5% 全透）。早先只看 baseColorFactor.a 给一个统一
    # 0.45，等于给整只龙糊了一层均匀的奶白膜 —— 这是「冰的透明度不对」的
    # 主因。现在把 alpha 采样成逐顶点 COLOR_0：
    #   * 有冰的地方才半透明，没冰的三角直接裁掉（顺带省掉一半填充率）
    #   * 贴图本身必须去掉 alpha 通道，否则 a 被平方一次，冰壳会淡到看不见
    blend_alpha_of = {}
    for mat_idx, name, blend_name, blend_normal in pending_blend:
        if not with_textures:
            print(f"    (--no-textures) skip blend layer {blend_name}")
            continue
        blend_path = resolved_texture(blend_name)
        if not blend_path:
            print(f"    ! blend layer texture not found: {blend_name}")
            continue
        key = ("blendrgb", name, blend_name.lower(), tex_size)
        if key not in tex_cache:
            img = embed_rgb_only(w, blend_path, tex_size, "png")
            if img:
                images.append(img)
                textures.append({"sampler": 0, "source": len(images) - 1})
                print(f"    texture {blend_name} <- "
                      f"{os.path.basename(blend_path)} (blend layer, RGB)")
                tex_cache[key] = len(textures) - 1
            else:
                tex_cache[key] = None
                skip_cache()
        blend_idx = tex_cache[key]
        if blend_idx is None:
            continue
        blend_mat_of[mat_idx] = len(materials)
        # 0 = 用原始 alpha 贴图分辨率，不做降采样（逐顶点采样精度更高）
        blend_alpha_of[mat_idx] = load_alpha_map(blend_path, 0)
        shell_mat = {
            "name": f"{name}_blendlayer",
            "pbrMetallicRoughness": {
                # baseColorFactor.a 是整体浓度上限，真实分布来自 COLOR_0
                "baseColorFactor": [1.0, 1.0, 1.0, blend_strength],
                "metallicFactor": 0.0,
                "roughnessFactor": 0.55,
                "baseColorTexture": {"index": blend_idx},
            },
            "alphaMode": "BLEND",
            "doubleSided": True,
            "extras": {"layer": "blend"},
        }
        # 冰壳自己的法线（tNormalBlendMap）。之前只给本体法线，冰壳那一层是
        # 完全平的 —— 冰面看起来像贴纸，这是「贴图不对」的观感来源之一。
        if blend_normal:
            nb_idx = add_texture(blend_normal, embed_normal_map, normal_size,
                                 name + "_blend", flip_y=not uv_flip)
            if nb_idx is not None:
                shell_mat["normalTexture"] = {"index": nb_idx, "scale": 1.0}
                print(f"    blend layer normal <- {blend_normal}")
        materials.append(shell_mat)

    # ---- primitives / meshes / nodes --------------------------------------
    # 每个 meshPart 一个 glTF mesh + 一个 node，**不合并**。
    # 部件名（P003_body）保留下来，程序里才能按名字隐藏 / 替换 / 做部位命中；
    # 一旦拼成一个大 mesh，这些信息就不可逆地丢了。
    gltf_meshes = []
    part_nodes = []
    for p in prims:
        pos = p["pos"].astype(np.float32)
        acc_pos = w.add_accessor(pos, FLOAT, "VEC3", ARRAY_BUFFER, minmax=True)
        acc_nrm = w.add_accessor(p["nrm"].astype(np.float32), FLOAT, "VEC3", ARRAY_BUFFER)
        tan = p["tan"].astype(np.float32)
        if tan.shape[0] != pos.shape[0]:
            tan = np.zeros((pos.shape[0], 4), dtype=np.float32)
            tan[:, 3] = 1.0
        acc_tan = w.add_accessor(tan, FLOAT, "VEC4", ARRAY_BUFFER)
        acc_uv = w.add_accessor(p["uv"].astype(np.float32), FLOAT, "VEC2", ARRAY_BUFFER)
        if bone_count:
            acc_j = w.add_accessor(p["joints"], UNSIGNED_BYTE, "VEC4", ARRAY_BUFFER)
            # Fold the rounding remainder into the dominant joint.
            wt = p["weights"]
            w8 = np.floor(wt * 255.0).astype(np.int32)
            rem = 255 - w8.sum(axis=1)
            dom = w8.argmax(axis=1)
            w8[np.arange(len(w8)), dom] += rem
            w8 = np.clip(w8, 0, 255).astype(np.uint8)
            acc_w = w.add_accessor(w8, UNSIGNED_BYTE, "VEC4", ARRAY_BUFFER, normalized=True)

        idx = p["idx"].astype(np.int64).reshape(-1)
        if pos.shape[0] < 65536 and idx.max() < 65536:
            acc_i = w.add_accessor(idx.astype(np.uint16), UNSIGNED_SHORT,
                                   "SCALAR", ELEMENT_ARRAY_BUFFER)
        else:
            acc_i = w.add_accessor(idx.astype(np.uint32), UNSIGNED_INT,
                                   "SCALAR", ELEMENT_ARRAY_BUFFER)
        prim = {
            "attributes": {
                "POSITION": acc_pos,
                "NORMAL": acc_nrm,
                "TANGENT": acc_tan,
                "TEXCOORD_0": acc_uv,
                **({"JOINTS_0": acc_j, "WEIGHTS_0": acc_w} if bone_count else {}),
            },
            "indices": acc_i,
            "material": p["material"],
        }
        part_prims = [prim]
        # 冰壳层共用同一批顶点 accessor，额外只多一份 COLOR_0（逐顶点 alpha）
        if p["material"] in blend_mat_of:
            shell = {
                "attributes": dict(prim["attributes"]),
                "indices": acc_i,
                "material": blend_mat_of[p["material"]],
            }
            amap = blend_alpha_of.get(p["material"])
            if amap is not None:
                a = sample_uv(amap, p["uv"].astype(np.float32))
                a = np.clip(a, 0.0, 1.0)
                col = np.empty((a.shape[0], 4), dtype=np.float64)
                col[:, :3] = 1.0
                col[:, 3] = a
                shell["attributes"]["COLOR_0"] = w.add_accessor(
                    np.round(col * 255.0).astype(np.uint8), UNSIGNED_BYTE, "VEC4",
                    ARRAY_BUFFER, normalized=True,
                )
                # 完全没冰的三角直接不画：既省填充率，也避免整只龙糊一层奶白
                if shell_min_alpha > 0:
                    tris = idx.reshape(-1, 3)
                    tri_a = a[tris].mean(axis=1)
                    keep = tri_a >= shell_min_alpha
                    if keep.any() and not keep.all():
                        kept = tris[keep].reshape(-1)
                        shell["indices"] = w.add_accessor(
                            kept.astype(np.uint16 if kept.max() < 65536 else np.uint32),
                            UNSIGNED_SHORT if kept.max() < 65536 else UNSIGNED_INT,
                            "SCALAR", ELEMENT_ARRAY_BUFFER,
                        )
                        print(f"    blend layer: kept {int(keep.sum())}/{len(keep)} tris "
                              f"(alpha >= {shell_min_alpha})")
            part_prims.append(shell)

        mat_name = _safe_node_name(p.get("material_name") or f"mat{p['material']}")
        mesh_name = f"P{p['part']:03d}_{mat_name}"
        variant = {"sourcePart": p["sourcePart"]}
        # A broken group may contain both the underlying cap and a damage layer.
        if p["material"] in damage_ids and p["vis"] not in (0, 90):
            variant["damageSurface"] = True
        # A severed-tail asset may have damage textures on its base (group 0).
        if p["vis"] not in (0, 90) and (p["material"] in damage_ids or p["vis"] in pairs):
            variant["breakPart"] = True
        if p["vis"] in pairs:
            variant["intactGroup"] = pairs[p["vis"]]
        gltf_meshes.append({
            "name": mesh_name,
            "primitives": part_prims,
            "extras": {
                **variant,
                "part": p["part"],
                "material": p["material"],
                "materialName": p.get("material_name", ""),
                "lod": p.get("lod"),
                # 游戏数据里的部件显示条件（0 = 始终显示；90 = 眼皮；
                # 100+/200+ = 按部位状态切换的组）。工坊按它做显隐。
                "visibleCondition": int(p.get("vis") or 0),
                "shadowCast": int(p.get("shadow") or 0),
                "pet": "eyelid" if p.get("lid") else "part",
            },
        })
        nodes.append({
            "name": mesh_name,
            "mesh": len(gltf_meshes) - 1,
            **({"skin": 0} if bone_count else {}),
            # 节点上也放一份（three 的 GLTFLoader 会读进 object.userData，
            # mesh 级 extras 不一定被挂到 Object3D 上）
            "extras": {
                **variant,
                "part": p["part"],
                "visibleCondition": int(p.get("vis") or 0),
                "pet": "eyelid" if p.get("lid") else "part",
            },
        })
        part_nodes.append(len(nodes) - 1)

    if not gltf_meshes:
        raise SystemExit("没有可导出的部件（检查 --lod / --skip-materials / --drop-albedo）")

    # Do not parent independent bones to the first animated root. A common
    # identity node keeps all of their tracks reachable without changing pose.
    roots = [i for i, par in enumerate(parent) if par < 0]
    if len(roots) > 1:
        nodes.append({"name": "Armature", "children": roots})
        roots = [len(nodes) - 1]
    gltf = {
        "asset": {"version": "2.0", "generator": "mod3->glb (MH-studio tool)"},
        "scene": 0,
        "scenes": [{"nodes": roots + part_nodes}],
        "nodes": nodes,
        "meshes": gltf_meshes,
        "materials": materials,
        "accessors": w.accessors,
        "bufferViews": w.buffer_views,
        "buffers": [{"byteLength": len(w.bin)}],
    }
    if bone_count:
        gltf["skins"] = [{
            "name": "skeleton", "inverseBindMatrices": ibm_accessor,
            "joints": list(range(bone_count)), "skeleton": roots[0],
        }]
    if images:
        gltf["images"] = images
        gltf["textures"] = textures
        gltf["samplers"] = [{"magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497}]

    # 弹簧骨骼（物理）参数：写进 scenes[0].extras.spring。
    # 运行时按 node 名（B007_fn103）找到骨骼，自己模拟 —— glTF 没有物理，
    # 但这些参数必须跟着模型走，否则换台机器就只剩骨骼动画、尾巴不会甩。
    if spring_path and record_file(spring_path):
        sp = load_spring(spring_path, bones)
        if sp:
            gltf["scenes"][0].setdefault("extras", {})["spring"] = sp

    if anims:
        exported = add_animations(w, gltf, lmt_path, list(anims), bones, scale, fps,
                                  strip_root=strip_root, smooth=smooth, names=names,
                                  bake=bake, bake_fps=bake_fps, interp=interp,
                                  scale_damp=scale_damp, cubic_min_gap=cubic_min_gap,
                                  dense_frac=dense_frac,
                                  anim_smooth_ms=anim_smooth_ms, loop_tailfix=loop_tailfix)
        if missing := set(required_anims) - exported:
            raise ValueError(f"要求的动作没有生成：{', '.join(sorted(missing))}")

    # 声明用到的扩展。glTF 规范要求 extensionsUsed 里列出所有扩展，否则
    # 严格的加载器/校验器会忽略（或直接报 unallowed extension）。
    used_ext = sorted({k for m in materials for k in (m.get("extensions") or {})})
    if used_ext:
        gltf["extensionsUsed"] = used_ext

    # ---- pack -------------------------------------------------------------
    while len(w.bin) % 4:
        w.bin.append(0)
    # animations append geometry after the initial gltf dict was built
    gltf["buffers"] = [{"byteLength": len(w.bin)}]
    json_bytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    while len(json_bytes) % 4:
        json_bytes += b" "

    total = 12 + 8 + len(json_bytes) + 8 + len(w.bin)
    with staging_dir(os.path.dirname(os.path.abspath(out_path))) as work:
        candidate = work / "model.glb"
        with candidate.open("wb") as f:
            f.write(struct.pack("<III", GLB_MAGIC, 2, total))
            f.write(struct.pack("<II", len(json_bytes), CHUNK_JSON))
            f.write(json_bytes)
            f.write(struct.pack("<II", len(w.bin), CHUNK_BIN))
            f.write(w.bin)
        read_complete_glb(candidate, mesh=True, animations=[(names or {}).get(key, key) for key in required_anims])
        # 目标已存在但被系统保护（只读 / ACL 异常 / 安全删除钩子）时，os.replace 覆盖
        # 会报 WinError 5 拒绝访问，整次转换功亏一篑。先尝试删除旧文件；仍失败就换一个
        # 带序号的名字，保证总能写出结果。
        if os.path.exists(out_path):
            try:
                os.remove(out_path)
            except OSError:
                base, ext = os.path.splitext(out_path)
                i = 2
                alt = f"{base}_{i}{ext}"
                while os.path.exists(alt):
                    i += 1
                    alt = f"{base}_{i}{ext}"
                print(f"  ! 原输出 {out_path} 被保护，改用 {alt}")
                out_path = alt
        os.replace(candidate, out_path)
    print(f"Wrote {out_path} ({total / 1024 / 1024:.1f} MB)")
    return out_path


def default_spring_for(mod3_path):
    """<root>/ik/<name>.spn2：mod3 在 <root>/mod/<name>_00.mod3，spn2 在 <root>/ik/<name>.spn2。"""
    mod_dir = os.path.dirname(os.path.abspath(mod3_path))
    root = os.path.dirname(mod_dir)
    base = os.path.splitext(os.path.basename(mod3_path))[0]
    name = base.split("_")[0]
    cand = os.path.join(root, "ik", name + ".spn2")
    return cand if record_file(cand) else None


def load_spring(spn2_path, bones):
    """解析 spn2，把 boneFunction 映射成 glTF 节点名，供运行时做弹簧模拟。"""
    try:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from spn2 import parse as parse_spn2
        data = parse_spn2(spn2_path)
    except Exception as exc:
        skip_cache()
        print(f"  ! spring parse failed ({spn2_path}): {exc}")
        return None
    fn_to_name = {int(b.boneFunction): f"B{i:03d}_fn{int(b.boneFunction)}"
                  for i, b in enumerate(bones)}
    chains = []
    for c in data["chains"]:
        node = fn_to_name.get(c["bone"])
        if not node:
            continue
        chains.append({
            "node": node,
            "flag": c["flag"],
            "stiffness": c["stiffness"],
            "damping": c["damping"],
            "gravity": c["gravity"],
        })
    if not chains:
        print("  ! spring: 所有链的骨骼都不在模型里，跳过")
        return None
    print(f"  spring: {len(chains)} chains <- {os.path.basename(spn2_path)}")
    return {"gravity": data["gravity"], "chains": chains}


def _motion_root_candidates(mod_dir):
    """Possible ``mot`` roots for a MOD3.

    Normal enemies use ``<root>/<variant>/mod/x.mod3`` with motion in
    ``<root>/<variant>/mot/x/x.lmt``.  Environment creatures use
    ``ec/<id>/<variant>/mod/x.mod3`` but keep motion one level higher in
    ``ec/<id>/mot/x/x.lmt``.  Check both without changing regular monsters.
    """
    mod_dir = os.path.abspath(mod_dir)
    roots = []
    for candidate in (os.path.dirname(mod_dir), os.path.dirname(os.path.dirname(mod_dir))):
        motion_root = os.path.join(candidate, "mot")
        if os.path.isdir(motion_root) and motion_root not in roots:
            roots.append(motion_root)
    return roots


def default_lmt_for(mod3_path):
    """Guess the sibling motion file: <root>/mod/x.mod3 -> <root>/mot/x/x.lmt."""
    mod_dir = os.path.dirname(os.path.abspath(mod3_path))
    base = os.path.splitext(os.path.basename(mod3_path))[0]
    for motion_root in _motion_root_candidates(mod_dir):
        cand = os.path.join(motion_root, base, base + ".lmt")
        if record_file(cand):
            return cand
    return None


def all_mt_lmts(mod3_path, include_face=False):
    """Every .lmt under <root>/mot/ (each sub-dir is an alternative motion set).

    ⚠️ `*_fs` 目录是**面部表情库**，不是身体动作：每个动作只驱动 5 个通道
    （全身动作是 123~126 个），loop 全为 false。导出动作库时默认跳过，
    否则动作列表里会混进几百条「只有眼珠/下巴会动」的条目。
    需要排查时用 include_face=True。
    """
    mod_dir = os.path.dirname(os.path.abspath(mod3_path))
    out = []
    skipped = []
    seen = set()
    for root in _motion_root_candidates(mod_dir):
        for dirpath, dirs, files in os.walk(root):
            base = os.path.basename(dirpath).lower()
            if not include_face and base.endswith("_fs"):
                dirs[:] = []  # 不往子目录走
                skipped.append(os.path.basename(dirpath))
                continue
            for name in sorted(files):
                if name.lower().endswith(".lmt"):
                    hit = os.path.join(dirpath, name)
                    if hit not in seen:
                        seen.add(hit)
                        out.append(hit)
    if skipped:
        print(f"  skip face-expression sets: {', '.join(sorted(skipped))}")
    return out


def inspect_model(mod3_path, include_face=False):
    """解析模型（不做转换），返回给工坊展示的结构化信息。

    回答三个问题：
      1. 能不能转 —— 几何层面：骨骼数 / 部件数 / 材质数
      2. 贴图齐不齐 —— mrl3 引用的每张贴图，mod 目录里是「已转 png」「只有 .tex」「完全没有」
      3. 有哪些动作库 —— mot/ 下每个 .lmt 的条目数（每个子目录是一整套动作）

    只读，不产生任何文件。内部 print 走 stderr，stdout 只留给 JSON。
    """
    mod_dir = os.path.dirname(os.path.abspath(mod3_path))
    base = os.path.splitext(os.path.basename(mod3_path))[0]

    model = load_mod3(mod3_path)
    mat_names = []
    for i in range(model.Materials.Count()):
        name = model.Materials[i]
        if not isinstance(name, str):
            name = getattr(name, "materialName", str(name))
        mat_names.append(name.rstrip("\x00"))

    mrl3_path = os.path.join(mod_dir, base + ".mrl3")
    if not os.path.isfile(mrl3_path):
        cands = sorted(f for f in os.listdir(mod_dir) if f.lower().endswith(".mrl3"))
        mrl3_path = os.path.join(mod_dir, cands[0]) if cands else None

    texmap = load_material_textures(mrl3_path, mat_names) if mrl3_path else {}
    mat_info = mrl3_material_info(mrl3_path)
    # 游戏的渲染参数（mrl3 属性块）：转换时会按这些自动决定 alpha / 金属度等
    game_params = {}
    try:
        import mrl3_params as mrl3p
        raw = mrl3p.parse(mrl3_path) if mrl3_path else {}
        for nm in mat_names:
            inf = raw.get(material_hash(nm) & 0xFFFFFFFF)
            if inf:
                game_params[nm] = mrl3p.render_params(inf)
    except Exception:
        pass

    search_dirs = [mod_dir]
    mats = []
    n_png = n_tex = n_missing = 0
    for name in mat_names:
        m = texmap.get(name) or {}
        entry = {"name": name, "slots": {}}
        for slot in ("albedo", "normal", "rmt", "emissive"):
            b = m.get(slot)
            if not b:
                continue
            png = find_texture(b, search_dirs)
            has_tex = any(os.path.isfile(os.path.join(mod_dir, b + ext))
                          for ext in (".tex", ".TEX"))
            entry["slots"][slot] = {"base": b, "png": bool(png), "tex": has_tex}
            if png:
                n_png += 1
            elif has_tex:
                n_tex += 1
            else:
                n_missing += 1
        entry["albedo"] = m.get("albedo")
        mi = mat_info.get(material_hash(name)) if mat_info else None
        if mi:
            entry["alpha"] = mi["alpha"]
            entry["shader"] = mi["shader"]
            entry["alphaFlag"] = mi["alphaFlag"]
        gp = game_params.get(name)
        if gp:
            entry["game"] = {
                "translucency": round(gp["translucency"], 3),
                "refraction": round(gp["refraction"], 3),
                "alphaTest": round(gp["alpha_test"], 3),
                "metallic": round(gp["metallic"], 3),
                "roughness": round(gp["roughness"], 3),
                "suspect": gp["suspect"],
            }
        mats.append(entry)

    lmts = []
    for path in all_mt_lmts(mod3_path, include_face=include_face):
        set_dir = os.path.basename(os.path.dirname(path))
        item = {"path": path, "set": set_dir,
                "file": os.path.basename(path),
                "face": set_dir.lower().endswith("_fs"),
                "entries": 0, "live": 0, "error": None}
        try:
            lf = lmtlib.LMT(open(path, "rb").read())
            item["entries"] = lf.entry_count
            item["live"] = sum(1 for i in range(lf.entry_count) if lf.motion_offsets[i])
        except Exception as exc:
            item["error"] = str(exc)
        lmts.append(item)
    lmts.sort(key=lambda x: (x["face"], x["set"]))

    # 部件显示条件（mod3 mesh part 的 visibleCondition）：
    # 0 = 始终显示；90 = 眼皮；100+/200+ = 按部位状态切换的组（见 docs）。
    vis_groups = {}
    lid_parts = 0
    for mp in model.MeshParts:
        v = int(mp.Header.visibleCondition)
        vis_groups[v] = vis_groups.get(v, 0) + 1
        if v == 90:
            lid_parts += 1

    return {
        "ok": True,
        "mod3": os.path.abspath(mod3_path),
        "name": base,
        "dir": mod_dir,
        "mrl3": mrl3_path,
        "bones": getattr(model.Header, "boneCount", 0),
        "parts": getattr(model.Header, "meshCount", 0),
        "materials": mats,
        "textures": {"png": n_png, "texOnly": n_tex, "missing": n_missing},
        "visibleGroups": {str(k): v for k, v in sorted(vis_groups.items())},
        "eyeLidParts": lid_parts,
        "lmts": lmts,
        "defaultLmt": default_lmt_for(mod3_path),
        "spring": default_spring_for(mod3_path),
    }


def motion_fingerprint(motion):
    """动作内容指纹 v2，按输入顺序记录完整的解码参数和通道边界。

    同一个 lmt 的相邻动作序号段可能互相引用同一份数据。前端只能
    列出序号和时长，用户看到一堆 5.50s/125 通道的条目根本没法挑 —— 所以在这里
    按内容分好组，让前端把重复项折叠起来。
    """
    h = hashlib.sha256(b"lmt-motion-v2\0")
    h.update(struct.pack("<iii", motion.frame_count, motion.loop_frame,
                         len(motion.paths)))
    for p in motion.paths:
        h.update(struct.pack("<iiiid", p.usage, p.bone_id, p.joint_type, p.buffer_type, p.weight))
        h.update(struct.pack("<I", len(p.reference_frame)))
        h.update(struct.pack(f"<{len(p.reference_frame)}d", *p.reference_frame))
        h.update(b"\x01" if p.bounds is not None else b"\x00")
        if p.bounds is not None:
            for values in (p.bounds.mult, p.bounds.add):
                h.update(struct.pack("<I", len(values)))
                h.update(struct.pack(f"<{len(values)}d", *values))
        h.update(struct.pack("<I", len(p.buffer)))
        h.update(p.buffer)
    return h.hexdigest()


def inspect_motions(lmt_path):
    """列出某个 lmt 里所有非空动作（给工坊的动作选择列表用）。

    名称是拿不到的（LMT 本身不存动作名），能给的只有序号 / 时长 / 通道数 / 是否循环，
    所以前端只能按这些线索让用户挑；再加上内容指纹分组，把完全相同的条目折叠掉。
    """
    with open(lmt_path, "rb") as source:
        lf = lmtlib.LMT(source.read())
    motions = []
    first_by_hash = {}
    invalid = []
    for idx, frames, loop, paths, live in lf.summary():
        if not live:
            continue
        try:
            motion = lf.motion(idx)
            status = "valid" if motion and motion.paths else "empty"
            diagnostic = {}
        except lmtlib.LMTError as exc:
            motion = None
            status = "invalid"
            diagnostic = {"kind": exc.kind, "error": str(exc)}
            invalid.append({"index": idx, **diagnostic})
        digest = motion_fingerprint(motion) if status == "valid" else None
        lead = None
        if digest is not None:
            lead = first_by_hash.setdefault(digest, idx)
            if lead == idx:
                lead = None
        motions.append({
            "index": idx,
            "frames": frames,
            "secs": round(frames / 30.0, 3),
            "loop": loop == 0,
            "paths": paths,
            "hash": (digest or "")[:12],
            "dupOf": lead,          # 与哪个序号内容完全相同（None = 该组第一个）
            "status": status,
            **diagnostic,
        })
    unique = sum(1 for m in motions if m["dupOf"] is None)
    return {"ok": True, "lmt": os.path.abspath(lmt_path), "fingerprintVersion": 2,
            "entries": lf.entry_count, "motions": motions,
            "unique": unique, "dups": len(motions) - unique, "invalidEntries": invalid}


def inspect_motions_all(mod3_path):
    """列出动作文件夹（mot/ 下每个非表情 .lmt）里的全部动作，供转换弹窗默认全选。"""
    groups = []
    for path in all_mt_lmts(mod3_path):
        set_dir = os.path.basename(os.path.dirname(path))
        try:
            info = inspect_motions(path)
            groups.append({
                "path": os.path.abspath(path),
                "set": set_dir,
                "file": os.path.basename(path),
                "entries": info["entries"],
                "unique": info["unique"],
                "motions": info["motions"],
            })
        except Exception as exc:            # noqa: BLE001
            groups.append({"path": os.path.abspath(path), "set": set_dir,
                           "file": os.path.basename(path), "entries": 0, "unique": 0,
                           "error": str(exc), "motions": []})
    return {"ok": True, "mod3": os.path.abspath(mod3_path),
            "groups": groups, "count": sum(len(g["motions"]) for g in groups)}


def print_motions(lmt_path):
    info = inspect_motions(lmt_path)
    print(f"{lmt_path}: {info['entries']} entries, "
          f"{len(info['motions'])} live, {info['unique']} unique，{len(info['invalidEntries'])} invalid")
    print(f"{'idx':>4} {'frames':>6} {'secs':>6} {'loop':>5} {'paths':>5}  dup")
    for row in info["motions"]:
        idx, dup = row["index"], row["dupOf"]
        if row["status"] == "invalid":
            print(f"{idx:>4} 无效：{row['error']}")
            continue
        print(f"{idx:>4} {row['frames']:>6} {row['secs']:>6.2f} "
              f"{('yes' if row['loop'] else 'no'):>5} {row['paths']:>5}  "
              f"{('= #%d' % dup) if dup is not None else ''}")


def main():
    # 输出统一 UTF-8：`--inspect` / `--inspect-motions` 的 JSON 里有中文路径，
    # 而 Windows 上重定向到管道时默认编码是 cp936 —— 父进程（工坊服务）按 utf-8
    # 解码就会得到「锟斤拷」，路径失效。这一行和 `--internal-convert` 分支保持一致。
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    ap = argparse.ArgumentParser()
    ap.add_argument("mod3")
    ap.add_argument("out", nargs="?")
    ap.add_argument("--lod", type=int, default=1)
    ap.add_argument("--tex-size", type=int, default=0,
                    help="max long edge of the base colour texture; 0 (default) = "
                         "keep the original resolution, never downscale")
    ap.add_argument("--no-textures", action="store_true")
    ap.add_argument("--scale", type=float, default=0.01)
    ap.add_argument("--skip-materials", default="FakeSphere",
                    help="comma separated substrings of material names to drop")
    ap.add_argument("--drop-albedo", default=None,
                    help="drop matching albedo substrings (comma separated). Default keeps "
                         "all damage variants. Use damage for the old filter.")
    ap.add_argument("--force-alpha", default="",
                    help="override alphaMode per material, as "
                         "substr:mode[:cutoff] (mode = opaque|mask|blend), comma "
                         "separated. 默认留空 = 自动：按 mrl3 属性块（fTranslucency /"
                         "fRefraction / alpha_coef）+ 贴图 alpha 直方图判断。"
                         "以前这里写死 ice:mask:0.02，换个冰属性模型就不适用了")
    ap.add_argument("--max-part-span", type=float, default=0.0,
                    help="drop any mesh part whose bounding box is wider than this "
                         "(metres). 特效平面（冰雾/光环）在模型里是单个超大 mesh，"
                         "靠尺寸就能剔掉，不用按材质名写死。0 = 不限制")
    ap.add_argument("--tex-format", default="jpeg", choices=["jpeg", "png"])
    ap.add_argument("--normal-size", type=int, default=0,
                    help="normal map resolution; 0 (default) = original size "
                         "(normals always ship as PNG)")
    ap.add_argument("--rmt-size", type=int, default=0,
                    help="metallic/roughness map resolution; 0 (default) = original size")
    ap.add_argument("--normal-strength", type=float, default=1.0,
                    help="normalTexture.scale（glTF 默认 1.0）。1.75 是 MHW 参考材质"
                         "的做法，凹凸更夸张，但对所有模型统一用同一数值并不合适，"
                         "所以默认走标准语义，需要时自己加")
    ap.add_argument("--open-eyes", type=float, default=0.0, metavar="RADIUS",
                    help="debug/fallback: delete body triangles within RADIUS metres of each "
                         "eyeball centre. Off by default — the eyelid is its own mesh part "
                         "(kept and marked in extras), so body should stay untouched.")
    ap.add_argument("--spring", default=None, metavar="SPN2",
                    help="spring-bone file (.spn2); default: <mod3>/../ik/<name>.spn2 "
                         "when it exists, so the runtime can simulate tail/wing inertia")
    ap.add_argument("--no-spring", action="store_true",
                    help="do not embed spring-bone parameters")
    ap.add_argument("--drop-eye-lid", action="store_true",
                    help="drop the eyelid mesh part entirely (old behaviour). Default: keep it, "
                         "tag it with extras.pet='eyelid' and extras.visibleCondition=90; the "
                         "viewer/runtime hides it by default so the eyeball stays visible and "
                         "can show it for blinking.")
    ap.add_argument("--no-drop-eye-lid", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--alpha-boost", type=float, default=1.0,
                    help="multiply translucent albedo alpha; MHW ice peaks at "
                         "~0.47 coverage, so >1 makes the crystals read better "
                         "at MH-studio size")
    ap.add_argument("--blend-strength", type=float, default=0.5,
                    help="max opacity of the second (translucent ice/snow) albedo "
                         "layer that MHW blends over the body; the real coverage "
                         "comes from the blend map's alpha; 0 disables the layer")
    ap.add_argument("--shell-min-alpha", type=float, default=0.06,
                    help="drop overlay-layer triangles whose blend alpha is below this")
    ap.add_argument("--no-uv-flip", action="store_true",
                    help="debug only: keep V as the Blender-oriented importer produced it "
                         "(1-uvY) instead of flipping back to the glTF convention "
                         "(origin top-left, V down). Default is the correct glTF one.")
    ap.add_argument("--lmt", help="motion file; defaults to the sibling mot/ dir")
    ap.add_argument("--anim", action="append", default=[], metavar="NAME:INDEX[@LMT]",
                    help="embed one motion, repeatable; add @path/to/other.lmt to "
                         "take it from another motion set (mot/<set>/<set>.lmt); "
                         "NAME may be `set#idx` to pick up its custom name")
    ap.add_argument("--anim-file", metavar="FILE",
                    help="read --anim specs from a text file, one NAME:INDEX[@LMT] per "
                         "line (blank lines and # comments ignored). Used when the "
                         "spec list is too long for the Windows command line.")
    ap.add_argument("--fps", type=float, default=60.0,
                    help="MHW LMT 按 60 fps 解释（用户确认；默认 60）")
    ap.add_argument("--bake-export", action="store_true",
                    help="also bake frames into --export-motion-sets GLBs "
                         "(much bigger; the 289-motion library grows ~10x)")
    ap.add_argument("--dense-frac", type=float, default=1.0,
                    help="EXPERIMENTAL. A track whose fraction of 1-frame key gaps "
                         "exceeds this gets resampled to --bake-fps + LINEAR. "
                         "Default 1.0 = never bake: measured on em124, keeping every "
                         "track on sparse CUBICSPLINE beats both the mixed and the "
                         "fully-baked variants on max|dv|, p99|dv| and p99|a|.")
    ap.add_argument("--scale-damp", type=float, default=1.0,
                    help="bone scale channels (usage=2): 1 (default) = keep as authored "
                         "(呼吸 / 挤压拉伸), 0 = drop them entirely, 0<x<1 = damp toward 1. "
                         "实测 em124 的缩放骨不绑顶点（无视觉影响），em024 有少量顶点受影响"
                         "（最大约 7cm）——保留是默认，觉得某个模型被拉坏再用 0")
    ap.add_argument("--interp", choices=["baked", "cubic"], default="baked",
                    help="baked (default) = sample the curve on a uniform time grid "
                         "and write LINEAR — this is exactly what Blender's glTF "
                         "exporter does (Always Sample Animations), and it is what "
                         "the user-verified smooth reference 冰呪.glb contains; "
                         "cubic = keep sparse LMT keyframes + CUBICSPLINE. NOTE: "
                         "sparse cubic keeps keyframe gaps of 1..15 frames, so the "
                         "acceleration is unevenly distributed in time and reads as "
                         "a hitch on every key even though the curve is C1")
    ap.add_argument("--no-material-ext", action="store_true",
                    help="不写 KHR_materials_transmission / ior / specular。"
                         "默认写入：游戏里冰/水晶走「半透明 + 折射」pass，"
                         "mrl3 的 fRefraction 就是它的强度；关掉后冰会变成"
                         "纯 alpha-test 的实心片")
    ap.add_argument("--metal-scale", type=float, default=1.0,
                    help="乘在 mrl3 fMetalic 上的系数（与 RMT 贴图相乘）。给「实时预览」"
                         "里调好的金属度做导出用：0 = 完全关掉金属感")
    ap.add_argument("--rough-scale", type=float, default=1.0,
                    help="乘在 mrl3 fRoughness 上的系数（与 RMT 贴图相乘）")
    ap.add_argument("--transmission-scale", type=float, default=1.0,
                    help="乘在 KHR_materials_transmission 上的系数（只影响本来就有透射的材质）")
    ap.add_argument("--single-sided", action="store_true",
                    help="不写 doubleSided（默认双面：MHW 的翅膀膜/披风是单层布片，"
                         "单面渲染会从背面看穿）")
    ap.add_argument("--anim-smooth-ms", type=float, default=100.0,
                    help="动画高斯低通的 σ（毫秒，默认 100）。LMT 关键帧是 8bit "
                         "量化值，三次样条会把这点噪声放大成 2~4 帧的尖峰 —— "
                         "表现是「尾巴走到关键帧附近慢半拍再猛冲」。100ms 是实测"
                         "既压平尖峰又不糊掉动作的折中；0 = 关掉")
    ap.add_argument("--no-loop-tailfix", action="store_true",
                    help="关掉「循环动作末尾静止段缓回首帧」。默认开启：LMT 的 "
                         "idle 类动作最后 100~300ms 完全静止，直接 LoopRepeat "
                         "每次回到开头都会停一下")
    ap.add_argument("--bake-fps", type=float, default=60.0,
                    help="resample rate for baked motions (default 60; the render "
                         "loop runs at 60fps so one sample == one drawn frame)")
    ap.add_argument("--no-bake", action="store_true",
                    help="keep sparse keyframes + LINEAR interpolation instead of "
                         "resampling every frame (motions will look steppy)")
    ap.add_argument("--smooth", type=float, default=1.0,
                    help="keyframe smoothing passes (3-tap average) that removes "
                         "quantisation jitter; 0 disables")
    ap.add_argument("--names", default=None,
                    help="motion-names.json from the motion studio: {set#idx: name}; "
                         "renames `set#idx` animations")
    ap.add_argument("--auto-named", action="store_true",
                    help="with --catalog: embed every motion that has a custom "
                         "name in --names, named accordingly")
    ap.add_argument("--require-animations", action="store_true", help="fail if any explicitly selected animation is missing")
    ap.add_argument("--catalog", default=None,
                    help="motions/catalog.json produced by --export-motion-sets")
    ap.add_argument("--export-motion-sets", metavar="DIR", default=None,
                    help="export EVERY live motion of every mot/<set> lmt into "
                         "DIR/<set>-<sha256>.glb + catalog.json (motion library for the "
                         "preview/renaming tool), then exit")
    ap.add_argument("--list-motions", action="store_true",
                    help="print motion durations of the default .lmt, then exit")
    ap.add_argument("--inspect", action="store_true",
                    help="print model info (bones / materials / textures / lmt sets) "
                         "as JSON on stdout, then exit")
    ap.add_argument("--inspect-motions", action="store_true",
                    help="print every live motion of --lmt (default sibling lmt) as "
                         "JSON on stdout, then exit")
    ap.add_argument("--inspect-motions-all", action="store_true",
                    help="print every live motion of every non-face mot/<set> lmt as "
                         "JSON on stdout, then exit")
    ap.add_argument("--list-lmts", action="store_true",
                    help="print every .lmt in the sibling mot/ dir with its motion "
                         "count, then exit")
    ap.add_argument("--tex-fast", action="store_true",
                    help="预览用：贴图编码走快速路径（JPEG 质量 -20 / PNG compress_level=1），"
                         "省掉大部分编码时间，代价是画质略低、体积略大")
    ap.add_argument("--dependency-manifest", help=argparse.SUPPRESS)
    args = ap.parse_args()

    global TEX_FAST
    TEX_FAST = bool(args.tex_fast)

    if args.inspect:
        # 内部解析会往 stdout 打日志，全部改道 stderr，stdout 只留 JSON
        with contextlib.redirect_stdout(sys.stderr):
            info = inspect_model(args.mod3, include_face=True)
        print(json.dumps(info, ensure_ascii=False))
        return

    if args.export_motion_sets:
        export_motion_sets(args.mod3, args.export_motion_sets, fps=args.fps,
                           smooth=args.smooth, scale=args.scale, bake=args.bake_export,
                           anim_smooth_ms=args.anim_smooth_ms,
                           loop_tailfix=not args.no_loop_tailfix)
        return

    names = load_motion_names(args.names, strict=args.auto_named) if args.names else {}

    anim_specs = list(args.anim)
    if args.anim_file:
        try:
            with open(args.anim_file, encoding="utf-8") as _af:
                for _line in _af:
                    _line = _line.strip()
                    if not _line or _line.startswith("#"):
                        continue
                    anim_specs.append(_line)
        except OSError as exc:
            ap.error(f"--anim-file 读取失败：{exc}")

    anims = []
    required_anims = []
    if args.auto_named:
        if not (args.catalog and args.names):
            ap.error("--auto-named requires --catalog and --names")
        anims.extend(expand_named_specs(args.catalog, names, args.mod3))
        required_anims.extend(spec[0] for spec in anims)
    for spec in anim_specs:
        src = None
        if "@" in spec:
            spec, src = spec.split("@", 1)
        if ":" not in spec:
            ap.error(f"--anim expects NAME:INDEX[@LMT], got {spec!r}")
        name, idx = spec.rsplit(":", 1)
        anims.append((name, int(idx), src))
        if args.require_animations:
            required_anims.append(name)

    lmt_path = args.lmt or default_lmt_for(args.mod3)
    if args.inspect_motions_all:
        with contextlib.redirect_stdout(sys.stderr):
            info = inspect_motions_all(args.mod3)
        print(json.dumps(info, ensure_ascii=False))
        return
    if args.inspect_motions:
        if not lmt_path:
            print(json.dumps({"ok": False, "error": "no lmt found"}))
            return
        try:
            with contextlib.redirect_stdout(sys.stderr):
                info = inspect_motions(lmt_path)
        except (OSError, lmtlib.LMTError) as exc:
            print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False))
            raise SystemExit(1) from None
        print(json.dumps(info, ensure_ascii=False))
        return
    if args.list_lmts:
        for path in all_mt_lmts(args.mod3, include_face=True):
            set_dir = os.path.basename(os.path.dirname(path)).lower()
            tag = "  [face]" if set_dir.endswith("_fs") else ""
            try:
                lf = lmtlib.LMT(open(path, "rb").read())
            except Exception as exc:
                print(f"{path}: {exc}")
                continue
            live = sum(1 for i in range(lf.entry_count) if lf.motion_offsets[i])
            print(f"{os.path.relpath(path, os.path.dirname(args.mod3))}: "
                  f"{lf.entry_count} entries, {live} non-empty{tag}")
        return
    if args.list_motions:
        if not lmt_path:
            print("no lmt file found")
            return
        print_motions(lmt_path)
        return

    if not args.out:
        ap.error("output path is required")
    inputs = [args.catalog, args.names, lmt_path, *(spec[2] for spec in anims)]
    if any(same_output(path, args.out) for path in inputs if path):
        ap.error("GLB 输出不能覆盖动作或命名输入")

    skip = tuple(s.strip() for s in args.skip_materials.split(",") if s.strip())
    drop_albedo = (None if args.drop_albedo is None else
                   tuple(s.strip() for s in args.drop_albedo.split(",") if s.strip()))
    force_alpha = tuple(s.strip() for s in args.force_alpha.split(",") if s.strip())
    manifest_path = args.dependency_manifest
    if manifest_path:
        if args.auto_named:
            ap.error("dependency manifests are for source preview conversion")
        if any(same_output(p, manifest_path) for p in (args.mod3, args.out, *inputs) if p):
            ap.error("依赖清单不能覆盖模型或动作输入")
    with (trace_inputs() if manifest_path else contextlib.nullcontext()) as trace:
        if trace is not None:
            for name in ("convert.py", "mod3_fast.py", "mrl3_params.py", "mhw_variants.py",
                         "spn2.py", "lmt.py", "mathutils.py",
                         "artifact_output.py", "preview_inputs.py", "texture_decode.py"):
                record_file(os.path.join(BASE, name))
            if Image is not None:
                record_file(Image.__file__)
                record_file(Image.core.__file__)
            lmt_path = args.lmt or (default_lmt_for(args.mod3) if anims else None)
        convert(args.mod3, args.out, args.lod, args.tex_size,
                not args.no_textures, args.scale, skip,
                {"*": args.max_part_span} if args.max_part_span > 0 else {},
                args.tex_format,
                lmt_path=lmt_path, anims=tuple(anims), fps=args.fps,
                normal_size=args.normal_size, rmt_size=args.rmt_size,
                alpha_boost=args.alpha_boost,
                drop_albedo=drop_albedo, force_alpha=force_alpha,
                blend_strength=args.blend_strength, shell_min_alpha=args.shell_min_alpha,
                uv_flip=not args.no_uv_flip,
                normal_strength=args.normal_strength,
                open_eyes=args.open_eyes,
                drop_eye_lid=args.drop_eye_lid,
                spring_path=(None if args.no_spring
                             else (args.spring or default_spring_for(args.mod3))),
                smooth=args.smooth,
                names=names or None,
                bake=not args.no_bake, bake_fps=args.bake_fps, interp=args.interp,
                scale_damp=args.scale_damp, dense_frac=args.dense_frac,
                material_ext=not args.no_material_ext,
                metal_scale=args.metal_scale, rough_scale=args.rough_scale,
                transmission_scale=args.transmission_scale,
                double_sided=not args.single_sided,
                anim_smooth_ms=args.anim_smooth_ms,
                loop_tailfix=not args.no_loop_tailfix,
                required_anims=required_anims)
        if trace is not None:
            manifest = manifest_for(trace)
            if not manifest_matches(manifest):
                raise ValueError("预览转换期间输入已变化，请重试")
            with open(manifest_path, "w", encoding="utf-8") as f:
                json.dump(manifest, f, ensure_ascii=False)


if __name__ == "__main__":
    main()
