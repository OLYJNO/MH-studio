"""把 Wilds 的 `.chain2` 物理链烘焙成 glTF 动画（纯物理，不依赖 mot）。

流程：
  1. 读 rigged glb（骨骼 node 树）
  2. 读 chain2（76 个 group，每组 3~5 节点）
  3. 用 group.terminateNodeNameHash 反查末端骨骼名
  4. 沿 glb 的 parent 关系往上找链（默认 4 段）
  5. 每条链跑 Verlet（重力 + 阻尼 + 段长约束）
  6. 每帧的旋转写进 glTF 的 animations[]

用法：
  python physics2.py bake <rigged.glb> <art.mesh> <chain2.14> <out.glb> [--frames 120] [--fps 30]
"""
import json
import math
import struct
import sys

import numpy as np

import chain2 as C2  # noqa: E402
import hash as H  # noqa: E402
import mesh as M  # noqa: E402
from verlet import VerletChain  # noqa: E402


def read_glb(path):
    d = open(path, "rb").read()
    ln = struct.unpack_from("<I", d, 12)[0]
    return json.loads(d[20:20 + ln]), bytearray(d[20 + ln + 8:])


def write_glb(g, bd, path):
    j = json.dumps(g, separators=(",", ":")).encode()
    j += b" " * ((4 - len(j) % 4) % 4)
    total = 12 + 8 + len(j) + 8 + len(bd)
    open(path, "wb").write(struct.pack("<III", 0x46546C67, 2, total)
                           + struct.pack("<I", len(j)) + b"JSON" + j
                           + struct.pack("<I", len(bd)) + b"BIN\x00" + bytes(bd))


def qaxis(axis, ang):
    a = np.asarray(axis, dtype=np.float64)
    s, c = math.sin(ang / 2.0), math.cos(ang / 2.0)
    return [float(a[0] * s), float(a[1] * s), float(a[2] * s), float(c)]


def qmul(a, b):
    """四元数乘法 a*b（x,y,z,w）。"""
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return [
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    ]


def add_acc(accs, views, bin_data, arr, typ):
    a = np.asarray(arr, dtype=np.float32)
    off = len(bin_data)
    while off % 4:
        bin_data.append(0)
        off += 1
    views.append({"buffer": 0, "byteOffset": off, "byteLength": a.nbytes})
    bin_data.extend(a.tobytes())
    acc = {"bufferView": len(views) - 1, "componentType": 5126,
           "count": int(a.shape[0]) if a.ndim else 1, "type": typ}
    accs.append(acc)
    return len(accs) - 1


def _match_chain_settings(c, setting_id):
    """按 chainSettings 记录的 **id 字段** 取一条链的物理参数。

    不能按数组下标取：实测 settings 的 id 是 0,1,2,4,5,6,7（缺 3），group 的
    settingID 出现 7，按下标会越界再回退到第 0 条（gravityY=-30 / damping=0.12），
    而 settingID=7 真正的参数是 gravityY=-1.0 / damping=0.01 / springForce=0.005。
    找不到对应 id 时退回 default_setting_idx 指向的记录，再退到第 0 条。
    每条链只调一次，segments 与 spring_chains[].settings 共用同一份结果。
    """
    _call = c.chain_settings if hasattr(c, "chain_settings") else []
    if not _call:
        return None
    _by_id = {d.get("id"): d for d in _call}
    _cmine = _by_id.get(int(setting_id or 0))
    if _cmine is None:
        _cmine = _by_id.get(getattr(c, "default_setting_idx", None)) or _call[0]
    return _cmine


def bake(model_glb, art_mesh, chain_path, out_glb, frames=120, fps=30.0,
         gravity=9.8, damping=0.9, max_segs=5, with_anim=False):
    # 默认不烘焙动画：游戏里的物理是引擎用 chain2 参数**实时**算的，
    # 我们烘焙的 Verlet 动画不是游戏数据，会干扰「还原游戏表现」。
    # 只导出 scenes[0].extras.spring，交给工坊的 SpringBoneSystem 实时模拟。
    if not with_anim:
        frames = 0
    g, bin_data = read_glb(model_glb)
    nodes = g["nodes"]
    name_to_node = {n.get("name"): i for i, n in enumerate(nodes) if n.get("name")}

    # 旧 extras.spring 里的 drop（毛发/鳍相对骨骼的下探距离）。
    # 2026-11-19：当前版本的 segments 不再自己算 drop，但重导物理时要**保留旧值**，
    # 否则 chain-physics 的地面碰撞会失去 drop（毛发重新穿地）。
    _old_drop = {}
    _old_colliders = []
    try:
        _old_sp = (g.get("scenes") or [{}])[0].get("extras", {}).get("spring", {})
        for _ch in _old_sp.get("chains", []):
            for _s in _ch.get("segments", []):
                _bn = _s.get("bone")
                _dv = _s.get("drop")
                if _bn and isinstance(_dv, (int, float)):
                    _old_drop[_bn] = float(_dv)
        _old_colliders = list(_old_sp.get("bodyColliders") or [])
    except Exception:
        _old_drop = {}
        _old_colliders = []

    # 骨骼名 hash 表（从 Art mesh 读）
    m = M.Mesh(art_mesh)
    m.read_names()
    m.read_lod()
    m.read_skeleton()
    m.read_remaps()
    bh = {}
    for b in m.bones:
        if b.get("name"):
            bh[H.hash_wide(b["name"])] = b["name"]

    # chain2 group
    c = C2.Chain2(chain_path)
    try:
        c.read_settings()          # 解析 chainSettings（真实 gravity / damping）
    except Exception as _e:
        print("read_settings 失败（不影响其它功能）:", _e)
    groups = c.read_groups()

    # 父链
    parent = {}
    for i, n in enumerate(nodes):
        for ch in n.get("children", []):
            parent[nodes[ch].get("name")] = n.get("name")

    # 组装每条链（末端骨骼 + 往上找 max_segs 层）
    chains = []
    for grp in groups:
        end = bh.get(grp["terminateNodeNameHash"])
        if not end or end not in name_to_node:
            continue
        segs = []
        cur = end
        for _ in range(max_segs + 1):
            if not cur or cur not in name_to_node:
                break
            segs.append(cur)
            cur = parent.get(cur)
        if len(segs) >= 2:
            chains.append({
                "group": grp["index"],
                "end": end,
                "segs": segs,                      # [末端, 父, 祖父, ...]
                "nodes": grp["nodes"],
                "nodeCount": grp["nodeCount"],
                "angleLimit": grp["nodes"][0]["angleLimitRad"] if grp["nodes"] else 0.5,
                "gravityCoef": grp["nodes"][0]["gravityCoef"] if grp["nodes"] else 1.0,
                "settingID": grp.get("settingID", 0),
                "endRotConstMax": grp.get("endRotConstMax", 0.0),
                "dampingNoise": grp.get("dampingNoise", [0.0, 0.0]),
            })

    if not chains:
        print("no chain bones matched")
        return False

    while len(bin_data) % 4:
        bin_data.append(0)

    views = g.setdefault("bufferViews", [])
    accs = g.setdefault("accessors", [])
    channels, samplers = [], []
    times = np.array([k / fps for k in range(frames)], dtype="<f4")

    for chain in chains:
        segs = chain["segs"]
        nseg = len(segs) - 1
        if nseg < 1:
            continue
        # 用 chain2 的 gravityCoef 调重力，angleLimitRad 调幅度
        gscale = max(0.05, min(2.0, chain["gravityCoef"]))
        amp = max(0.02, min(1.2, chain["angleLimit"])) * 0.35
        vc = VerletChain(nseg, seg_len=1.0, damping=damping,
                         gravity=(0.0, -gravity * gscale, 0.0))
        # 关键：VerletChain 初始垂直向下、重力也向下 → rotations() 永远是 0。
        # 必须给一个初始扰动（横向偏移 + 初速），链才会摆起来。
        # 用 group 序号做相位，避免所有链同步摆动。
        phase = (chain["group"] * 0.7) % (2 * math.pi)
        for k in range(1, nseg):
            px, py, pz = vc.pos[k]
            off = 0.35 * k
            vc.pos[k] = (px + off * math.cos(phase), py, pz + off * math.sin(phase))
        vc.prev = [(x * 0.88, y, z * 0.88) for (x, y, z) in vc.pos]

        frame_rots = []
        for _ in range(frames):
            vc.step(1.0 / fps)
            frame_rots.append(dict(vc.rotations()))

        # 只对「链的末端骨骼」写旋转。
        # 之前对每一段（4 段）都写 rotation，每段 0.3rad 累积 ≈ 68°，
        # 导致整个模型形变（工坊里看起来像被揉成一团）。
        # 只动末端 → 只有最末梢摆动，形变极小。
        for i, name in enumerate(segs[:1]):
            if frames == 0:
                break   # 不烘焙动画（只导出 extras.spring 给工坊实时物理）
            node = name_to_node.get(name)
            if node is None:
                continue
            # 关键：glTF 的 rotation channel 是**绝对局部旋转**，不是增量。
            # 直接写 qaxis(...) 会覆盖骨骼的 rest rotation → 模型炸开。
            # 必须 rest_quat × physics_quat。
            rest_q = nodes[node].get("rotation") or [0.0, 0.0, 0.0, 1.0]
            quats = []
            for k in range(frames):
                ang = float(frame_rots[k].get(i + 1, 0.0)) * amp
                # fade-in：前 30 帧从 0 渐变到完整幅度。
                # 否则第 0 帧就是大幅摆动，工坊一打开模型就「炸开」，
                # 要等动画播放一会儿才「慢慢恢复正常」。
                fade = min(1.0, k / 30.0)
                ang *= fade
                quats.append(qmul(qaxis((1.0, 0.0, 0.0), ang), rest_q))
            t_acc = add_acc(accs, views, bin_data, times, "SCALAR")
            q_acc = add_acc(accs, views, bin_data, np.array(quats, dtype="<f4"), "VEC4")
            samplers.append({"input": t_acc, "output": q_acc, "interpolation": "LINEAR"})
            channels.append({"sampler": len(samplers) - 1,
                             "target": {"node": node, "path": "rotation"}})

    # 关键：工坊（three.js）的 SpringBoneSystem 从 scenes[0].extras.spring 读参数，
    # 自己做**实时**弹簧物理（旋转模型时靠惯性冲量甩动）。
    # glTF 本身没有物理，只能这样把链的参数带出去。
    # 游戏实现：chain2 的每条链有 nodeCount 个节点，**每一节都有自己的
    # angleLimitDirection（四元数）和 angleLimitRad（最大角度）**。
    # 所以物理必须逐节约束，而不是只动末端一节。
    def quat_to_cone_axis(q):
        """angleLimitDirection 是**骨骼自然朝向**的四元数（不是摆动轴）。

        它把骨骼默认方向 (0,1,0) 旋转到骨骼“应该朝向”的方向，
        这个方向就是「摆动限制锥的中心轴」；angleLimitRad 是锥的半角。
        之前把 (x,y,z)/s（四元数的旋转轴）当成摆动轴是错的 ——
        那是绕骨骼自身转，必然扭曲。
        """
        if not q or len(q) != 4:
            return None
        qx, qy, qz, qw = q
        # 用四元数旋转 (0,1,0)
        # v' = v + 2*q_vec × (q_vec × v + qw*v)
        vx, vy, vz = 0.0, 1.0, 0.0
        # t = 2 * (q_vec × v)
        tx = 2.0 * (qy * vz - qz * vy)
        ty = 2.0 * (qz * vx - qx * vz)
        tz = 2.0 * (qx * vy - qy * vx)
        nx = vx + qw * tx + (qy * tz - qz * ty)
        ny = vy + qw * ty + (qz * tx - qx * tz)
        nz = vz + qw * tz + (qx * ty - qy * tx)
        ln = (nx * nx + ny * ny + nz * nz) ** 0.5
        if ln < 1e-6:
            return None
        return [round(nx / ln, 4), round(ny / ln, 4), round(nz / ln, 4)]

    spring_chains = []
    for chain in chains:
        end = chain["end"]
        segs = chain.get("segs") or [end]
        nodes_ = chain.get("nodes") or []
        # 关键：chain2 的 nodeCount 才是「这条链真正有几节」。
        # 之前 segs 往上找了 6 层，把 Head（头骨）都算进来了 ——
        # 转 Head 会把整个头和身体拉长，这是「身体拉长」的真正原因。
        nc = int(chain.get("nodeCount") or len(nodes_) or len(segs))
        segs = segs[:nc]
        # 关键：nodes 的顺序是 **链根 → 链梢**（依据：angleLimitRad 前小后大，
        # 根部限制小=更硬、梢部限制大=更软，符合物理常识；插件也注明
        # terminateNodeNameHash 是「链末端骨骼」不在 nodes 里）。
        # 而 segs 是 [末端, 父, 祖父...]（梢 → 根），所以必须反向对应：
        #   segs[i]  ↔  nodes[nodeCount - 1 - i]
        # 关键：group 的 settingID 匹配的是 settings 记录里的 **id 字段**，不是数组下标。
        # 实测 settings 的 id 是 0,1,2,4,5,6,7（缺 3），而 group 的 settingID 出现 7，
        # 若按数组下标就会越界回退到第 0 条（-30/0.12），错得离谱；
        # 按 id 匹配则 settingID=7 正确指向 gravityY=-1.0 / damping=0.01 的那条。
        # 每条链只查一次，segments 与 spring_chains[].settings 共用这一份（见 #2）。
        _cmine = _match_chain_settings(c, chain.get("settingID", 0))
        _seg_damp = float(_cmine.get("damping")) if _cmine else 0.22
        _seg_gY = float(_cmine.get("gravityY")) if _cmine else 0.0
        _seg_sF = float(_cmine.get("springForce")) if _cmine else 0.0
        # 2026-11-24：二次阻尼（速度平方项）。游戏数据里 082 全部记录都是 0.05，
        # 之前只解析没消费。前端用 a -= c·|v|·v 的形式，让「快速摆动」比「慢速漂移」衰减更快
        # —— 这是毛发/鳍「甩一下迅速停住」的手感来源，单线性阻尼做不出来。
        _seg_sD = float(_cmine.get("secondDamping")) if _cmine else 0.05
        # 2026-11-24：碰撞/弹簧的限速与耗散参数。
        # ⚠ 实测 082 的 7 条 settings 里 collideMaxVelocity / friction /
        #   shockAbsorptionRate / springMaxVelocity **全部为 0**，springLimitRate 只有
        #   id=1 是 0.08。所以这几项接上**在当前模型上看不到效果**，
        #   价值在于：其他模型的 chain2 若给了非零值就能直接生效（不用再改代码）。
        def _f(key, dflt=0.0):
            return float(_cmine.get(key)) if _cmine and _cmine.get(key) is not None else dflt
        _seg_cMV = _f("collideMaxVelocity")
        _seg_fric = _f("friction")
        _seg_shock = _f("shockAbsorptionRate")
        _seg_sMV = _f("springMaxVelocity")
        _seg_sLR = _f("springLimitRate")
        segments = []
        ncnt = len(nodes_)
        for si, bone_name in enumerate(segs):
            ni = ncnt - 1 - si
            n = nodes_[ni] if 0 <= ni < ncnt else {}
            axis = quat_to_cone_axis(n.get("angleLimitDirection"))
            lim = float(n.get("angleLimitRad") or 0.5)
            # 2026-11-19（A3）：游戏 angleLimitRad 最大到 π/2，旧代码硬 clamp 1.5 rad（86°）
            # 会把 56/243 个节点截断，毛发/鳍摆到极限显得「硬」。放开到 π/2；
            # 注意：改这里后需要**重新跑模型转换**（physics2 → extras.spring）才会进 glb。
            lim = max(0.05, min(math.pi / 2, lim))
            ang = max(0.05, min(math.pi / 2, lim))
            # 不再自创刚度：回弹力完全由 chainSettings.springForce 决定
            grav = float(n.get("gravityCoef") or 1.0)
            if grav <= 0:
                grav = 1.0
            if axis is None:
                # (0,0,0,1) 是单位四元数 = 没有方向约束（44 个节点）。
                # 不能跳过：这些骨骼在游戏里是有物理的。
                # 方向取同一条链里**最近的有效邻居**（同一条链的摆动轴通常一致），
                # 找不到才退化为绕 X 轴。
                axis = None
                for d in range(1, ncnt + 1):
                    for cand in (ni - d, ni + d):
                        if 0 <= cand < ncnt:
                            a2 = quat_to_cone_axis(nodes_[cand].get("angleLimitDirection"))
                            if a2:
                                axis = a2
                                break
                    if axis:
                        break
                if axis is None:
                    axis = [1.0, 0.0, 0.0]
            segments.append({
                "bone": bone_name,
                "axis": axis,
                "limit": round(lim, 4),
                # 地面碰撞用：毛发/鳍相对骨骼的下探距离（重导时保留旧 extras 里的值；
                # 输入没有旧值时为 0，地面碰撞只兜底 radius）
                "drop": round(float(_old_drop.get(bone_name, 0.0)), 4),
                # damping 优先用 chainSettings 的真实值（0.12），拿不到才退回 0.22
                "damping": round(_seg_damp, 4),
                "secondDamping": round(_seg_sD, 4),
                # 碰撞/弹簧限速与耗散（082 全为 0，为其他模型预留）
                "collideMaxVelocity": round(_seg_cMV, 4),
                "friction": round(_seg_fric, 4),
                "shockAbsorptionRate": round(_seg_shock, 4),
                "springMaxVelocity": round(_seg_sMV, 4),
                "springLimitRate": round(_seg_sLR, 4),
                # gravity 用 chainSettings.gravityY（实测 -30），配合 gravityCoef
                "gravity": round(grav, 4),
                "gravityY": round(_seg_gY, 4),
                "springForce": round(_seg_sF, 4),
                # 运动力：游戏用它表达「被角色动作带动的强度」。
                # 实测只有 settingID=7（毛，30 条链）是 10.0，其余全 0
                # —— 即「毛跟动作走，鳍靠重力」。我们之前给所有链都用统一的
                # lag 0.15，等于给鳍也加了运动力，这是错的。
                "motionForce": round(float(_cmine.get("motionForce") or 0.0) if _cmine else 0.0, 4),
                # 碰撞：节点级 radius / shape（0=球 1=胶囊），实测 68/243 个节点有半径
                "radius": round(float(n.get("collisionRadius") or 0.0), 4),
                "shape": int(n.get("collisionShape") or 0),
            })
        if not segments:
            continue
        # 附上 chainSettings 的真实物理参数：直接复用上面按 **id 字段** 匹配到的
        # _cmine，不能再按数组下标取（settingID=7 时会错拿到第 0 条 -30/0.12）。
        # settings 是 segments[0] 的冗余记录，三个物理值对齐到 segments 的 4 位小数
        # 口径，保证两者逐条一致（原始 5 位小数见 chain2.read_settings）。
        _cs = dict(_cmine) if _cmine else None
        if _cs is not None:
            _cs["damping"] = round(_seg_damp, 4)
            _cs["gravityY"] = round(_seg_gY, 4)
            _cs["springForce"] = round(_seg_sF, 4)
        spring_chains.append({
            "node": end,
            "damping": segments[0].get("damping"),
            "gravity": segments[0]["gravity"],
            "springForce": segments[0].get("springForce", 0.0),
            "axis": segments[0]["axis"],
            "limit": segments[0]["limit"],
            "segments": segments,
            "settingID": chain.get("settingID", 0),
            "settings": _cs,
        })

    # 身体碰撞体：chain2 的 chainModelCollision（我们之前完全没解析）。
    # 这是「鳍/毛穿过身体」的解法 —— 它挂在某根骨骼上，带 radius/endRadius。
    body_colliders = []
    try:
        c.read_model_collisions()
        # hash -> 骨骼名（用 hash_wide 反查）
        from noesis_mot import hash_wide as _hash_wide
        _h2n = {}
        for _n in nodes:
            _nm = _n.get("name")
            if _nm:
                _h2n[_hash_wide(_nm)] = _nm
        for _mc in getattr(c, "model_collisions", []):
            _jc = _h2n.get(_mc["jointNameHash"])
            _jp = _h2n.get(_mc["pairJointNameHash"])
            if not _jc:
                continue
            body_colliders.append({
                "joint": _jc,
                "pairJoint": _jp,
                "pos": _mc["pos"],
                "pairPos": _mc["pairPos"],
                "radius": _mc["radius"],
                "endRadius": _mc["endRadius"],
                "shape": _mc["shape"],
            })
    except Exception as _e:
        print("model_collisions 解析失败（不影响其它）:", _e)
    if body_colliders:
        print("body colliders: %d 个 -> %s" % (
            len(body_colliders), [b["joint"] for b in body_colliders]))

    # groundY：模型世界 Y 的地面高度（默认 0 = 模型脚底平面）。
    # SpringBoneSystem 用它做毛发/鳍/尾巴的地面碰撞（趴姿不穿地）。
    # C2（2026-11-17）：把 Chain2 **组件级**的积分器配置一起写进 spec。
    # 工坊之前按「CalculateMode=Quality」固定 4 子步；有了这两个字段就可以
    # 直接按游戏配置决定子步数（前端 update 使用同一套配置）。
    # 保留旧的 bodyColliders（13 个自建碰撞体是之前流程手工加的；重导不能丢），
    # 再把新解析出的碰撞体按 joint 去重合并进去。
    _merged_colliders = list(_old_colliders)
    _seen_joints = {b.get("joint") for b in _merged_colliders if b.get("joint")}
    for _b in body_colliders:
        _j = _b.get("joint")
        if _j and _j not in _seen_joints:
            _merged_colliders.append(_b)
            _seen_joints.add(_j)
    if _merged_colliders:
        body_colliders = _merged_colliders
        print("body colliders（合并旧值后）: %d 个" % len(body_colliders))

    spring_spec = {"format": "chain2", "gravity": 1.0, "groundY": 0.0, "chains": spring_chains,
                   "bodyColliders": body_colliders,
                   "calculateMode": int(getattr(c, "calculate_mode", 0) or 0),
                   "calculateStepTime": round(
                       float(getattr(c, "calculate_step_time", 0.0) or 0.0), 5)}
    g.setdefault("scenes", [{}])
    if not g["scenes"]:
        g["scenes"] = [{}]
    g["scenes"][0].setdefault("extras", {})["spring"] = spring_spec
    print("spring spec: %d chains -> scenes[0].extras.spring" % len(spring_chains), flush=True)

    if channels:
        g.setdefault("animations", []).append(
            {"name": "physics_chain2", "channels": channels, "samplers": samplers})
    g["buffers"] = [{"byteLength": len(bin_data)}]
    write_glb(g, bin_data, out_glb)
    print("wrote %s  groups=%d chains=%d channels=%d frames=%d size=%.2f MB"
          % (out_glb, len(groups), len(chains), len(channels), frames,
             len(bin_data) / 1048576))
    return True


def main():
    argv = sys.argv[1:]
    if len(argv) < 5 or argv[0] != "bake":
        print(__doc__)
        return 1
    model, art, chain, out = argv[1:5]
    frames, fps = 120, 30.0
    # 默认不烘焙动画：游戏里物理是引擎用 chain2 参数实时算的，
    # 我们烘焙的「Verlet 假动画」不是游戏数据，会干扰还原。
    # 需要时显式加 --with-anim。
    with_anim = "--with-anim" in argv
    for i, a in enumerate(argv):
        if a == "--frames" and i + 1 < len(argv):
            frames = int(argv[i + 1])
        if a == "--fps" and i + 1 < len(argv):
            fps = float(argv[i + 1])
    ok = bake(model, art, chain, out, frames=frames, fps=fps, with_anim=with_anim)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
