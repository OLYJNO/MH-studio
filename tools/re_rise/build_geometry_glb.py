"""从 Wilds 原数据直接生成纯几何 glb（无材质），用于验证几何解析正确性。

对照插件 re_mesh_parse.py 的 subMesh 切分：
  顶点范围: [vertexStartIndex, 下一个 subMesh 的 vertexStartIndex)
           最后一个到 vertexInfoList[0].vertexStartIndex + visconGroup.vertexCount
  索引范围: faceBuffer[faceStartIndex*2 : faceStartIndex*2 + faceCount*2]    (u16)
            faceBuffer[faceStartIndex*4 : ... + faceCount*4]                (u32)
  faceBuffer = streaming[bufferStart + vertexBufferLength : bufferStart + unpaddedBufferSize]

用法：
  python build_geometry_glb.py <art.mesh> <stream.mesh> <out.glb> [--lod 0]
"""
import json
import math
import os
import struct
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "re_convert"))
from artifact_output import read_complete_glb, same_output, staging_dir
import mesh as M  # noqa: E402
from mdf2json import hair_over_color


def build(art_path, stream_path, out_path, lod=0, with_skin=True, mdf_json=None,
          hide_viscon=None):
    if any(same_output(path, out_path) for path in (art_path, stream_path, mdf_json) if path):
        raise ValueError("GLB 输出不能覆盖几何或材质输入")
    m = M.Mesh(art_path)
    m.read_names()
    m.read_lod()
    lod_count = len(m.lod_groups)
    if not 0 <= lod < lod_count:
        raise ValueError(f"LOD {lod} 越界，有效级别 0..{lod_count - 1}")
    m.read_skeleton()
    m.read_remaps()
    verts = m.read_vertices(stream_path)
    if lod not in verts or lod >= m.streaming_entry_count:
        raise ValueError(f"LOD {lod} 缺少对应的 streaming 顶点流")

    if m.inline_vertices:
        sb = m.data
    else:
        with open(stream_path, "rb") as stream:
            sb = stream.read()

    # faceBuffer：每个 streaming entry 一份
    face_buffers = []
    for i in range(m.streaming_entry_count):
        bstart, _ = m.streaming_entries[i]
        sh = m.streaming_buffer_headers[i]
        vlen = sh["vertexBufferLength"]
        ulen = sh["unpaddedBufferSize"]
        face_buffers.append(sb[bstart + vlen: bstart + ulen])

    has32 = bool(m.has32_index)
    lod_group = m.lod_groups[lod]

    # glTF 累积
    accessors, buffer_views, meshes_json, nodes_json = [], [], [], []
    bin_chunks = []

    def add_view(data: bytes, target=None):
        off = sum(len(c) for c in bin_chunks)
        while off % 4:
            bin_chunks.append(b"\x00")
            off += 1
        buffer_views.append({"buffer": 0, "byteOffset": off, "byteLength": len(data),
                             **({"target": target} if target else {})})
        bin_chunks.append(data)
        return len(buffer_views) - 1

    def add_accessor(view, comp_type, count, type_, minmax=None):
        a = {"bufferView": view, "componentType": comp_type, "count": count, "type": type_}
        if minmax:
            a["min"], a["max"] = minmax
        accessors.append(a)
        return len(accessors) - 1

    prims = []
    total_tris = 0
    # 材质：按 mdf 的材质名顺序建 glTF materials（贴图由 bake_materials 后续填）
    gltf_materials = []
    if mdf_json:
        try:
            with open(mdf_json, encoding="utf-8") as source:
                mdf = json.load(source)
            for rec in mdf:
                nm = rec.get("materialName") or rec.get("name")
                gltf_materials.append({
                    "name": nm,
                    "doubleSided": True,   # RE 材质基本都双面（插件路径也设 True）
                    "pbrMetallicRoughness": {
                        "metallicFactor": 0.0,
                        "roughnessFactor": 0.8,
                    },
                })
            print("materials from mdf: %d" % len(gltf_materials), flush=True)
        except (OSError, ValueError, AttributeError, TypeError) as exc:
            raise ValueError(f"MDF 读取失败：{mdf_json}（{exc}）") from exc

    # 关键：subMesh.materialIndex 对应的是 **mesh.material_names** 的顺序，
    # 不是 mdf 的材质顺序！两者完全不同：
    #   mesh.material_names[0] = Fin_1001     mdf[0].name = Body_1001
    # 之前直接用 mdf 索引会让所有材质错配（颜色/UV 全乱）。
    mat_name_to_idx = {}
    for i, gm in enumerate(gltf_materials):
        mat_name_to_idx[gm.get("name")] = i

    def resolve_material(sub_index):
        try:
            real = m.material_names[sub_index]
        except Exception:
            return None
        return mat_name_to_idx.get(real)

    for mg in lod_group["meshGroups"]:
        # Keep switchable parts in the file. Only an explicit export filter drops them.
        if hide_viscon:
            lo, hi = hide_viscon
            if lo <= mg["visconGroupId"] < hi:
                continue
        subs = mg["subMeshes"]
        if not subs:
            continue
        # 注意：subMesh 的 vertexBufferIndex 字段对 Wilds 读出恒为同一值，
        # 实际应按 LOD 序号索引 streaming entry（LOD0 -> entry[0]）。
        vb_index = lod
        vd = verts.get(vb_index)
        if vd is None or vd.get("Position") is None:
            continue
        pos_all = vd["Position"]
        nrm_all = vd.get("Normal")
        uv_all = vd.get("UV")
        fb = face_buffers[vb_index]

        last = len(subs) - 1
        for si, s in enumerate(subs):
            vstart = s["vertexStartIndex"]
            if si == last:
                vend = subs[0]["vertexStartIndex"] + mg["vertexCount"]
            else:
                vend = subs[si + 1]["vertexStartIndex"]
            if vend <= vstart:
                continue
            vend = min(vend, len(pos_all))

            fstart = s["indexStart"]   # mesh.py 里存的是 indexStart
            fcount = s["numIndices"]
            step = 4 if has32 else 2
            b0 = fstart * step
            b1 = b0 + fcount * step
            if b1 > len(fb):
                continue
            idx = np.frombuffer(fb[b0:b1], dtype="<u4" if has32 else "<u2").astype(np.uint32)
            # 索引若是绝对顶点号，减去 vstart 变成本地
            imax = int(idx.max()) if len(idx) else 0
            if imax >= (vend - vstart) and imax < len(pos_all):
                idx = idx - vstart
            idx = idx[idx < (vend - vstart)]
            if len(idx) < 3:
                continue
            # 索引是「顶点号」，不是三角序号 —— 绝不能 //3*3。
            # 之前这里写成 (idx // 3 * 3) 会把 [0,1,2] 变成 [0,0,0]，
            # 产生 57% 的退化三角形（面积 0），Blender 导入时丢掉 65% 的面。
            idx = idx.reshape(-1, 3)

            p = pos_all[vstart:vend].astype(np.float32)
            n = (nrm_all[vstart:vend].astype(np.float32) if nrm_all is not None else None)
            uv = (uv_all[vstart:vend].astype(np.float32) if uv_all is not None else None)

            v_pos = add_view(p.tobytes(), 34962)
            a_pos = add_accessor(v_pos, 5126, len(p), "VEC3",
                                 [p.min(axis=0).tolist(), p.max(axis=0).tolist()])
            attrs = {"POSITION": a_pos}
            if n is not None:
                v_n = add_view(n.tobytes(), 34962)
                attrs["NORMAL"] = add_accessor(v_n, 5126, len(n), "VEC3")
            if uv is not None:
                v_uv = add_view(uv.tobytes(), 34962)
                attrs["TEXCOORD_0"] = add_accessor(v_uv, 5126, len(uv), "VEC2")

            # 骨骼蒙皮（JOINTS_0 / WEIGHTS_0）
            if with_skin and vd.get("BoneIndices") is not None:
                bi = vd["BoneIndices"][vstart:vend]
                bw = vd["BoneWeights"][vstart:vend]
                if bi is not None and bw is not None and len(bi) == len(p):
                    # 取权重最大的 4 个做 JOINTS_0/WEIGHTS_0
                    j4 = np.zeros((len(bi), 4), dtype=np.uint16)
                    w4 = np.zeros((len(bw), 4), dtype=np.float32)
                    # 关键：权重位域里的索引是「boneRemapList 索引」，不是骨骼下标！
                    # 必须经 m.bone_remap 转成真实骨骼下标，否则权重会绑到无关骨骼
                    # （表现为「骨骼对全身生效」+「一碰物理就扭曲」）。
                    # 验证：权重索引 252 -> bone_remap[252]=335 -> body_Fin2_01，
                    # 与插件导出的 glb 完全一致（125/body_Fin2_01）。
                    bremap = m.bone_remap
                    nremap = len(bremap)
                    for k in range(len(bi)):
                        pairs = []
                        for t in range(min(8, bi.shape[1])):
                            w = float(bw[k][t])
                            if w <= 0.0:
                                continue
                            raw = int(bi[k][t])
                            real = bremap[raw] if raw < nremap else 0
                            pairs.append((w, real))
                        pairs.sort(key=lambda x: -x[0])
                        pairs = pairs[:4]
                        wsum = sum(w for w, _ in pairs) or 1.0
                        for t, (w, j) in enumerate(pairs):
                            j4[k][t] = j
                            w4[k][t] = w / wsum
                    v_j = add_view(j4.tobytes(), 34962)
                    attrs["JOINTS_0"] = add_accessor(v_j, 5123, len(j4), "VEC4")
                    v_w = add_view(w4.tobytes(), 34962)
                    attrs["WEIGHTS_0"] = add_accessor(v_w, 5126, len(w4), "VEC4")

            # 索引：顶点数 < 65536 时用 u16（5123），否则 u32（5125）。
            # Blender 的 glTF 导入器对 u32 索引的处理有 bug（实测只导入 31~44% 的面）。
            if (vend - vstart) < 65536:
                idx_arr = idx.astype(np.uint16)
                a_idx = add_accessor(add_view(idx_arr.tobytes(), 34963),
                                     5123, idx.size, "SCALAR")
            else:
                a_idx = add_accessor(add_view(idx.astype(np.uint32).tobytes(), 34963),
                                     5125, idx.size, "SCALAR")

            primitive = {"attributes": attrs, "indices": a_idx, "mode": 4,
                         "__group": mg["visconGroupId"], "__sub": si}
            material = resolve_material(s["materialIndex"])
            if material is not None:
                primitive["material"] = material
                # HairOver 的布局独立于 ALBD。保留第二套 UV 供材质阶段采样。
                uv2 = vd.get("UV2")
                if uv2 is not None and any(
                        slot.get("type") == "HairOverMap" and (
                            "_ho_alba" in (slot.get("path") or "").lower()
                            or (slot.get("path") or "").lower().endswith("ho_alb.tex")
                            or hair_over_color(mdf[material], slot.get("path")))
                        for slot in mdf[material].get("tex", [])):
                    coords = uv2[vstart:vend].astype("<f4")
                    if len(coords) == len(p) and np.isfinite(coords).all():
                        attrs["TEXCOORD_1"] = add_accessor(
                            add_view(coords.tobytes(), 34962), 5126, len(p), "VEC2")
            prims.append(primitive)
            total_tris += idx.size // 3

    if not prims:
        raise ValueError(f"LOD {lod} 没有可用图元")
    # 每个 group 一个 mesh + node（对应插件导出的「多个独立 mesh」结构）。
    # 注意：把 37 个 primitive 塞进单个 mesh 时，Blender 的 glTF 导入器会丢面
    # （实测只导入 1/3：67375 面 vs 应有的 192062），渲染出来像「一坨」。
    # 每个 primitive 一个独立 mesh（与插件导出的结构一致）。
    # Blender 的 glTF 导入器在「单个 mesh 多 primitive」时会丢面
    # （实测 Group_0 的 10 个 primitive 只导入 43651/108175），
    # 拆成独立 mesh 后正常。
    meshes_json = []
    nodes_json = []
    kept_groups = {p["__group"] for p in prims}
    for p in prims:
        gid = p.pop("__group", 0)
        sub = p.pop("__sub", 0)
        mat_name = ""
        if gltf_materials and p.get("material") is not None:
            try:
                mat_name = gltf_materials[p["material"]].get("name") or ""
            except Exception:
                mat_name = ""
        nm = "Group_%d_Sub_%d" % (gid, sub)
        if mat_name:
            nm += "__" + mat_name
        extras = {"visibleCondition": gid, "subMesh": sub}
        if 200 <= gid < 250 and gid - 100 in kept_groups:
            extras["intactGroup"] = gid - 100
        meshes_json.append({"primitives": [p], "name": nm, "extras": extras})
        nodes_json.append({"mesh": len(meshes_json) - 1, "name": nm, "extras": extras})

    # ---- 骨骼：建 glTF node 树 + skin
    skins = []
    if with_skin and m.bone_count:
        # RE 矩阵是行主序（平移在 M[3][:3]），glTF 要列主序 → 转置
        def mat_col_major(flat16):
            # glTF 的 MAT4 是「列主序」，但它的内存展平方式恰好等于
            # RE 行主序矩阵的**原样展平**（e[12..14] 就是平移）。
            # 之前这里多做了一次 .T，把平移挪到了 e[11]，
            # 导致 three.js 的 bone.matrixWorld * boneInverse ≠ I，
            # 模型在工坊里炸开成尖刺（Blender 宽容所以看不出来）。
            M = np.array(flat16, dtype=np.float32).reshape(4, 4)
            return M.reshape(16).tolist()

        # 骨骼 node 索引 = 骨骼 index（因为它们从 0 连续编号）
        #
        # 注意：glTF 规范里 node 的 `matrix` 与 `translation`/`rotation`/`scale` 互斥。
        # 如果写 matrix，之后动画的 rotation channel 会**覆盖**整条 matrix，
        # 骨骼就丢了 rest 变换（表现为模型炸成尖刺）。
        # 所以这里把行主序的 local 矩阵分解成 TRS，动画才能正确叠加。
        def mat_to_trs(flat16):
            M = np.array(flat16, dtype=np.float64).reshape(4, 4)   # RE 行主序
            # 转成列主序（glTF）
            C = M.T
            # RE 行主序：平移在最后一行 M[3][:3]；转置后就是最后一列 C[:3, 3]
            t = C[:3, 3].copy()
            # 3x3 部分
            R = C[:3, :3].copy()
            sx = float(np.linalg.norm(R[:, 0]))
            sy = float(np.linalg.norm(R[:, 1]))
            sz = float(np.linalg.norm(R[:, 2]))
            if sx < 1e-8 or sy < 1e-8 or sz < 1e-8:
                return t.tolist(), [0.0, 0.0, 0.0, 1.0], [1.0, 1.0, 1.0]
            Rn = np.stack([R[:, 0] / sx, R[:, 1] / sy, R[:, 2] / sz], axis=1)
            # 3x3 -> 四元数
            tr = Rn[0, 0] + Rn[1, 1] + Rn[2, 2]
            if tr > 0:
                s = math.sqrt(tr + 1.0) * 2
                w = 0.25 * s
                x = (Rn[2, 1] - Rn[1, 2]) / s
                y = (Rn[0, 2] - Rn[2, 0]) / s
                z = (Rn[1, 0] - Rn[0, 1]) / s
            elif Rn[0, 0] > Rn[1, 1] and Rn[0, 0] > Rn[2, 2]:
                s = math.sqrt(1.0 + Rn[0, 0] - Rn[1, 1] - Rn[2, 2]) * 2
                w = (Rn[2, 1] - Rn[1, 2]) / s
                x = 0.25 * s
                y = (Rn[0, 1] + Rn[1, 0]) / s
                z = (Rn[0, 2] + Rn[2, 0]) / s
            elif Rn[1, 1] > Rn[2, 2]:
                s = math.sqrt(1.0 + Rn[1, 1] - Rn[0, 0] - Rn[2, 2]) * 2
                w = (Rn[0, 2] - Rn[2, 0]) / s
                x = (Rn[0, 1] + Rn[1, 0]) / s
                y = 0.25 * s
                z = (Rn[1, 2] + Rn[2, 1]) / s
            else:
                s = math.sqrt(1.0 + Rn[2, 2] - Rn[0, 0] - Rn[1, 1]) * 2
                w = (Rn[1, 0] - Rn[0, 1]) / s
                x = (Rn[0, 2] + Rn[2, 0]) / s
                y = (Rn[1, 2] + Rn[2, 1]) / s
                z = 0.25 * s
            q = [float(x), float(y), float(z), float(w)]
            n = math.sqrt(sum(v * v for v in q)) or 1.0
            q = [v / n for v in q]
            return t.tolist(), q, [sx, sy, sz]

        bone_nodes = []
        for i, bone in enumerate(m.bones):
            node = {"name": bone.get("name") or ("bone_%d" % i)}
            if i < len(m.bone_local_matrices):
                t, q, s = mat_to_trs(m.bone_local_matrices[i])
                node["translation"] = t
                node["rotation"] = q
                if abs(s[0] - 1) > 1e-4 or abs(s[1] - 1) > 1e-4 or abs(s[2] - 1) > 1e-4:
                    node["scale"] = s
            bone_nodes.append(node)

        # children：用 parent 反向建（比 child/sibling 链更稳）
        for i, bone in enumerate(m.bones):
            bone_nodes[i].setdefault("children", [])
        roots = []
        for i, bone in enumerate(m.bones):
            par = bone["parent"]
            if par is None or par < 0 or par >= len(m.bones):
                roots.append(i)
            else:
                bone_nodes[par].setdefault("children", []).append(i)
        for n in bone_nodes:
            if "children" in n and not n["children"]:
                del n["children"]

        # inverseBindMatrices（列主序 MAT4 数组）
        ibm = np.array([mat_col_major(x) for x in m.bone_inverse_matrices],
                       dtype=np.float32).reshape(-1, 16)
        v_ibm = add_view(ibm.tobytes())
        a_ibm = add_accessor(v_ibm, 5126, len(ibm), "MAT4")

        # 注意：不要设 skin.skeleton！
        # glTF 规范里 skeleton 是「公共根」，three.js 会用它算 bindMatrix；
        # 而 root 骨骼的 translation=[0,0,1.5] 会让 bindMatrix 带平移，
        # 导致蒙皮错乱（在工坊里表现为「几何炸开成尖刺」）。
        # Blender 忽略这个字段所以看不到问题。
        skin = {"joints": list(range(len(m.bones))),
                "inverseBindMatrices": a_ibm}
        skins.append(skin)

        # mesh node 要挂 skin
        # prims 已按 group 分配到各 mesh
        mesh_node_list = nodes_json
        for mn_ in mesh_node_list:
            mn_["skin"] = 0
        nodes_json = bone_nodes + mesh_node_list
        scene_nodes = list(roots) + [len(bone_nodes) + k for k in range(len(mesh_node_list))]
    else:
        mesh_node_list = nodes_json
        nodes_json = mesh_node_list
        scene_nodes = list(range(len(mesh_node_list)))

    bin_data = b"".join(bin_chunks)
    while len(bin_data) % 4:
        bin_data += b"\x00"

    gltf = {
        "asset": {"version": "2.0", "generator": "re_rise/build_geometry_glb"},
        "scene": 0,
        "scenes": [{"nodes": scene_nodes}],
        "nodes": nodes_json,
        "meshes": meshes_json,
        "accessors": accessors,
        "bufferViews": buffer_views,
        "buffers": [{"byteLength": len(bin_data)}],
    }
    if skins:
        gltf["skins"] = skins
    if gltf_materials:
        gltf["materials"] = gltf_materials

    js = json.dumps(gltf, separators=(",", ":")).encode()
    js += b" " * ((4 - len(js) % 4) % 4)
    total = 12 + 8 + len(js) + 8 + len(bin_data)
    with staging_dir(os.path.dirname(os.path.abspath(out_path))) as work:
        candidate = work / "geometry.glb"
        with candidate.open("wb") as f:
            f.write(struct.pack("<III", 0x46546C67, 2, total))
            f.write(struct.pack("<I", len(js)) + b"JSON" + js)
            f.write(struct.pack("<I", len(bin_data)) + b"BIN\x00" + bin_data)
        read_complete_glb(candidate, mesh=True)
        os.replace(candidate, out_path)

    print("WROTE %s  primitives=%d  triangles=%d  顶点=%d  bin=%.2f MB"
          % (out_path, len(prims), total_tris,
             sum(a["count"] for a in accessors if a["type"] == "VEC3"),
             len(bin_data) / 1048576), flush=True)
    return len(prims), total_tris


if __name__ == "__main__":
    a, s, o = sys.argv[1:4]
    lod = 0
    mdf = None
    if "--lod" in sys.argv:
        lod = int(sys.argv[sys.argv.index("--lod") + 1])
    if "--mdf" in sys.argv:
        mdf = sys.argv[sys.argv.index("--mdf") + 1]
    # 默认保留完整部件，显隐由预览器处理。
    # --keep-all 全保留；--hide-viscon 覆盖，支持 `--hide-viscon LO HI`（两个参数）
    # 和旧写法 `--hide-viscon LO,HI`。
    hide = None
    if "--hide-viscon" in sys.argv:
        _i = sys.argv.index("--hide-viscon")
        if _i + 1 < len(sys.argv) and "," in sys.argv[_i + 1]:
            _lo, _hi = sys.argv[_i + 1].split(",")
            hide = (int(_lo), int(_hi))
        elif _i + 2 < len(sys.argv):
            hide = (int(sys.argv[_i + 1]), int(sys.argv[_i + 2]))
        else:
            sys.exit("--hide-viscon 需要两个整数：--hide-viscon LO HI")
    build(a, s, o, lod, mdf_json=mdf, hide_viscon=hide)
