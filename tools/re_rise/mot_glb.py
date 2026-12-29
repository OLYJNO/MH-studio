"""自研 motlist → 带动画 glb（v3：Noesis 逻辑的纯 Python 复现 + rest 组合）。

pose = rest^-1 × anim（相对 rest 的增量），与 Noesis 的 kfBone 语义一致。
"""
import argparse
import json
import os
import re
import math
import struct
import sys
from pathlib import Path

import numpy as np

# 项目根目录：本文件在 <root>/tools/re_rise/ 下，按 __file__ 推导而不是相对 cwd
# （否则从非项目根 cwd 运行会 ModuleNotFoundError: noesis_mot）。
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TOOLS = os.path.join(ROOT, "tools", "re_rise")
sys.path.insert(0, TOOLS)
from noesis_mot import Mot, quat_transpose

sys.path.insert(0, os.path.join(ROOT, "tools", "re_convert"))
from artifact_output import read_complete_glb, staging_dir

def finite_float(value):
    number = float(value)
    if not math.isfinite(number):
        raise argparse.ArgumentTypeError("需要有限数值")
    return number


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False, usage=(
        "%(prog)s {convert,convert-multi} GLB MOT OUT [INDEX ...] [OPTIONS]\n"
        "       %(prog)s convert-mix GLB OUT MOT:INDEX [MOT:INDEX ...] [OPTIONS]"))
    parser.add_argument("command", nargs="?", choices=("convert", "convert-multi", "convert-mix"))
    parser.add_argument("operands", nargs="*")
    parser.add_argument("--keep-root-motion", action="store_true", help="保留 root 位移")
    parser.add_argument("--keep-root-y", action="store_true", help="保留相对 root Y 位移")
    parser.add_argument("--strip-root-rot", action="store_true", help="去除 root 转向")
    parser.add_argument("--bake-root-rot-to-hip", action="store_true", help="将 root 转向烘焙到 Hip")
    parser.add_argument("--lock-hip-yaw", action="store_true", help="固定 Hip 偏航，保留俯仰和侧倾")
    parser.add_argument("--lock-hip-y", action="store_true", help="固定 Hip Y")
    parser.add_argument("--hip-y-relative", action="store_true", help="保留段内 Hip Y 起伏")
    parser.add_argument("--strip-hip-rot", action="store_true", help="去除 Hip 旋转")
    parser.add_argument("--spine-gain", type=finite_float, default=1.0, help="脊椎旋转角度倍率")
    parser.add_argument("--bone-rest-from-mot", action="store_true", help="使用动作文件绑定姿势并重算逆绑定矩阵")
    parser.add_argument("--bone-rest-fix", action="store_true", help="按 GLB 静置姿势修正通道")
    parser.add_argument("--hip-y-offset", type=finite_float, default=0.0, help="Hip Y 偏移（米）")
    parser.add_argument("--clips-file", metavar="FILE",
                        help="从文本文件读取 MOT:INDEX（每行一条，空行/# 注释忽略），"
                             "与命令行动作条目合并；动作多到命令行放不下时使用")
    args = parser.parse_intermixed_args(argv)
    try:
        if args.command == "convert-mix":
            glb, out, *specs = args.operands
            extra_specs = []
            if args.clips_file:
                with open(args.clips_file, encoding="utf-8") as _cf:
                    for _line in _cf:
                        _line = _line.strip()
                        if _line and not _line.startswith("#"):
                            extra_specs.append(_line)
            specs = extra_specs + specs
            if not specs:
                parser.error("convert-mix 需要至少一个 MOT:INDEX")
            selections = []
            for spec in specs:
                mot, separator, index = spec.rpartition(":")
                if not mot or not separator or not index:
                    parser.error(f"无效的动作条目 {spec}，需要 MOT:INDEX")
                selections.append((mot, int(index)))
        elif args.command:
            glb, mot, out, *indices = args.operands
            selections = [(mot, int(i)) for i in indices] or [(mot, 0)]
        else:
            # 保留无子命令时的本地诊断用法。
            glb = os.path.join(ROOT, "测试用模型", "rise", "em124.glb")
            out = os.path.join(ROOT, "测试用模型", "rise", "em124_selfanim.glb")
            mot = os.path.join(ROOT, "模型", "rise", "em124", "natives", "STM", "enemy",
                               "em124", "00", "mot", "em124_00_00.motlist.528")
            selections = [(mot, 0)]
    except ValueError as exc:
        parser.error(f"动作参数无效：{exc}")
    return glb, out, selections, args


def resolve_jobs(selections):
    """读取目录并在开始生成任何轨道前验证所有索引。"""
    catalogs = {}
    jobs = []
    for path, index in selections:
        key = os.path.normcase(os.path.abspath(path))
        if key not in catalogs:
            catalogs[key] = Mot(path, 0).list_mots()
        catalog = catalogs[key]
        if not 0 <= index < len(catalog):
            raise ValueError(f"动作索引 {index} 越界：{path}（共 {len(catalog)} 段）")
        name = catalog[index][1]
        if not name:
            short = re.sub(r"\.motlist\.\d+$", "", Path(path).name)
            name = f"{short}_c{index}"
        jobs.append((path, index, name))
    return jobs


def read_glb(path):
    d = Path(path).read_bytes()
    ln = struct.unpack_from("<I", d, 12)[0]
    return json.loads(d[20:20 + ln]), bytearray(d[20 + ln + 8:])


def qconj(q):
    return (-q[0], -q[1], -q[2], q[3])


def q_scale(q, k):
    """把旋转角乘以 k，轴保持不变。k=1 原样，k=2 角度翻倍。"""
    import math as _m
    q = np.asarray(q, dtype=np.float64)
    w = max(-1.0, min(1.0, float(q[3])))
    ang = 2.0 * _m.acos(w)
    s = _m.sqrt(max(0.0, 1.0 - w * w))
    if s < 1e-9 or k == 1.0:
        return q
    axis = q[:3] / s
    a2 = ang * k / 2.0
    return np.array([*(axis * _m.sin(a2)), _m.cos(a2)], dtype=np.float64)


def qmul(a, b):
    x1, y1, z1, w1 = a
    x2, y2, z2, w2 = b
    return (w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2)


def add_acc(accs, views, bin_data, arr, typ):
    arr = np.ascontiguousarray(arr, dtype="<f4")
    bounds = {}
    if typ == "SCALAR":
        if not len(arr) or not np.isfinite(arr).all() or arr[0] < 0 or np.any(np.diff(arr) <= 0):
            raise ValueError("动作时间必须非空、有限、非负且严格递增")
        bounds = {"min": [float(arr[0])], "max": [float(arr[-1])]}
    off = len(bin_data)
    bin_data += arr.tobytes()
    views.append({"buffer": 0, "byteOffset": off, "byteLength": arr.nbytes})
    accs.append({"bufferView": len(views) - 1, "componentType": 5126,
                 "count": int(arr.shape[0]), "type": typ, **bounds})
    return len(accs) - 1


def slerp_q(a, b, k):
    """四元数球面插值（a,b 是 (x,y,z,w)）。"""
    d = a[0]*b[0] + a[1]*b[1] + a[2]*b[2] + a[3]*b[3]
    if d < 0:
        b = (-b[0], -b[1], -b[2], -b[3])
        d = -d
    if d > 0.9995:
        out = tuple(a[i] + (b[i] - a[i]) * k for i in range(4))
        n = sum(v * v for v in out) ** 0.5 or 1.0
        return tuple(v / n for v in out)
    th0 = math.acos(max(-1.0, min(1.0, d)))
    th = th0 * k
    s0 = math.cos(th) - d * math.sin(th) / math.sin(th0)
    s1 = math.sin(th) / math.sin(th0)
    out = tuple(a[i] * s0 + b[i] * s1 for i in range(4))
    n = sum(v * v for v in out) ** 0.5 or 1.0
    return tuple(v / n for v in out)


def _rot_at(frames, t):
    """在 [(t, q_noesis)] 帧表里按时间插值（slerp）。返回 glb 约定（已 qconj）的四元数。"""
    if not frames:
        return None
    ts = [f[0] for f in frames]
    if t <= ts[0]:
        return qconj(frames[0][1])
    if t >= ts[-1]:
        return qconj(frames[-1][1])
    i = 0
    while i + 1 < len(ts) and ts[i + 1] < t:
        i += 1
    dt = ts[i + 1] - ts[i]
    u = (t - ts[i]) / dt if dt > 1e-9 else 0.0
    q = slerp_q(tuple(frames[i][1]), tuple(frames[i + 1][1]), u)
    return qconj(q)


def _mat3_from_q(q):
    """四元数 → 3x3 旋转矩阵。"""
    x, y, z, w = q
    n = math.sqrt(x * x + y * y + z * z + w * w)
    if n < 1e-12:
        return np.eye(3)
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def _quat_from_mat3(R):
    """3x3 旋转矩阵 → 四元数 (x,y,z,w)（Shelve 算法）。"""
    tr = R[0, 0] + R[1, 1] + R[2, 2]
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2
        return ((R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s,
                (R[1, 0] - R[0, 1]) / s, 0.25 * s)
    if R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        return (0.25 * s, (R[0, 1] + R[1, 0]) / s,
                (R[0, 2] + R[2, 0]) / s, (R[2, 1] - R[1, 2]) / s)
    if R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        return ((R[0, 1] + R[1, 0]) / s, 0.25 * s,
                (R[1, 2] + R[2, 1]) / s, (R[0, 2] - R[2, 0]) / s)
    s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
    return ((R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s,
            0.25 * s, (R[1, 0] - R[0, 1]) / s)


def _lock_yaw(q):
    """把世界朝向里的 yaw（绕世界 Y）归零，保留 pitch/roll。

    用旋转矩阵左乘 Ry(-yaw)：R' = Ry(-yaw) · R。
    （四元数 swing-twist 分解在 180° 附近数值不稳，实测会残留 359°，故用矩阵法。）
    """
    R = _mat3_from_q(q)
    yaw = math.atan2(R[0, 2], R[2, 2])
    c, s = math.cos(-yaw), math.sin(-yaw)
    Ry = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
    return _quat_from_mat3(Ry @ R)


def resample_rot(frames, fps, max_step_deg=8.0):
    """把稀疏旋转关键帧重采样成密关键帧。

    mot 的自适应稀疏：root 在某个 clip 里相邻关键帧间隔 0.2s、角度差 44°，
    glTF 的 LINEAR 在这段会「突变」→ 看起来剧烈抖动。
    按角度步长细分后，每段都足够小，线性插值就贴近真实曲线。
    """
    if len(frames) < 2:
        return frames
    out = []
    for i in range(len(frames) - 1):
        t0, q0 = frames[i]
        t1, q1 = frames[i + 1]
        out.append((t0, q0))
        # 计算两帧夹角
        d = abs(sum(q0[k] * q1[k] for k in range(4)))
        d = max(-1.0, min(1.0, d))
        ang = 2.0 * math.degrees(math.acos(d))
        if ang <= max_step_deg or t1 <= t0:
            continue
        n = int(math.ceil(ang / max_step_deg))
        for j in range(1, n):
            k = j / n
            out.append((t0 + (t1 - t0) * k, slerp_q(q0, q1, k)))
    out.append(frames[-1])
    return out


def pos_relative(frames, ptimes, pvals):
    """pos（绝对）逐帧减去父骨骼的 pos（按时间线性插值）。"""
    out = []
    n = len(ptimes)
    for t, p in frames:
        if n == 0:
            out.append((t, p))
            continue
        i = int(np.searchsorted(ptimes, t)) - 1
        i = max(0, min(i, n - 2)) if n >= 2 else 0
        if n >= 2:
            t0, t1 = float(ptimes[i]), float(ptimes[i + 1])
            k = (t - t0) / (t1 - t0) if t1 > t0 else 0.0
            k = max(0.0, min(1.0, k))
            pp = pvals[i] * (1 - k) + pvals[i + 1] * k
        else:
            pp = pvals[0]
        out.append((t, (p[0] - float(pp[0]), p[1] - float(pp[1]), p[2] - float(pp[2]))))
    return out


def mat_quat(m):
    """从 4x4 列主序矩阵提取旋转四元数（x,y,z,w）。"""
    # glTF matrix 是列主序：m[0..3] 第 0 列
    r00, r10, r20 = m[0], m[1], m[2]
    r01, r11, r21 = m[4], m[5], m[6]
    r02, r12, r22 = m[8], m[9], m[10]
    tr = r00 + r11 + r22
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2
        w = 0.25 * s
        x = (r21 - r12) / s
        y = (r02 - r20) / s
        z = (r10 - r01) / s
    elif r00 > r11 and r00 > r22:
        s = math.sqrt(1.0 + r00 - r11 - r22) * 2
        w = (r21 - r12) / s
        x = 0.25 * s
        y = (r01 + r10) / s
        z = (r02 + r20) / s
    elif r11 > r22:
        s = math.sqrt(1.0 + r11 - r00 - r22) * 2
        w = (r02 - r20) / s
        x = (r01 + r10) / s
        y = 0.25 * s
        z = (r12 + r21) / s
    else:
        s = math.sqrt(1.0 + r22 - r00 - r11) * 2
        w = (r10 - r01) / s
        x = (r02 + r20) / s
        y = (r12 + r21) / s
        z = 0.25 * s
    return (x, y, z, w)


def q_to_mat(q):
    """四元数 (x,y,z,w) → 3x3 旋转矩阵。"""
    x, y, z, w = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def _node_local_matrix(n):
    """节点的局部 rest 矩阵（支持 matrix 与 TRS 两种写法）。"""
    if "matrix" in n:
        return np.array(n["matrix"], dtype=np.float64).reshape(4, 4).T
    m = np.eye(4)
    r = n.get("rotation", (0.0, 0.0, 0.0, 1.0))
    s = n.get("scale", (1.0, 1.0, 1.0))
    m[:3, :3] = q_to_mat(r) @ np.diag(s)
    m[:3, 3] = n.get("translation", (0.0, 0.0, 0.0))
    return m


def rewrite_bone_rest(g, mot, accs, views, bin_data):
    """把 glb 骨骼 rest 换成 mot 的绑定姿势，并按新绑定姿势重算 inverseBindMatrices。

    为什么：glb 骨骼 rest 来自 mod3，mot 骨骼 rest 来自游戏动作数据，两者不同
    （实测 Hip Y：glb 2.070 / mot 1.821，差 0.249；Head 相对 Hip 链长差约 0.6m）。
    不统一的话「蒙皮正确」和「骨骼位置与游戏一致」永远无法同时满足。
    拓扑已用游戏内采集确认一致（游戏 411 关节 ≡ glb skin joints 411），
    所以只改 rest + 重算逆矩阵，顶点/权重/拓扑都不动。
    """
    nodes = g["nodes"]
    names = [n.get("name", "") for n in nodes]
    by_name = {b["name"]: b for b in mot.bones}
    parent = {}
    for i, n in enumerate(nodes):
        for c in n.get("children", []):
            parent[c] = i

    changed = 0
    for i, nm in enumerate(names):
        b = by_name.get(nm)
        if b is None or nm == "root":
            continue
        n = nodes[i]
        n.pop("matrix", None)
        n.pop("scale", None)
        n["translation"] = [float(v) for v in b["pos"][:3]]
        # mot 的四元数约定与 glb 相反（实测轴一致性 97.6% vs 2.4%）
        n["rotation"] = [float(-b["rot"][0]), float(-b["rot"][1]),
                         float(-b["rot"][2]), float(b["rot"][3])]
        changed += 1

    cache = {}

    def world(i):
        if i in cache:
            return cache[i]
        m = _node_local_matrix(nodes[i])
        if i in parent:
            m = world(parent[i]) @ m
        cache[i] = m
        return m

    for skin in g.get("skins", []):
        joints = skin["joints"]
        inv = np.zeros((len(joints), 16), dtype="<f4")
        for k, ji in enumerate(joints):
            inv[k] = np.linalg.inv(world(ji)).flatten(order="F")
        skin["inverseBindMatrices"] = add_acc(accs, views, bin_data, inv, "MAT4")
    print("   [retarget] 骨骼 rest ← mot 绑定姿势：%d 关节；inverseBind 已重算" % changed)


def _split_spine_subframes(tracks, fps):
    """对分支脊柱的弦长误差和反向旋转弧补采样，保留源帧。"""
    names = ("Hip", "Spine0", "Spine1", "Spine2", "Spine3", "Chest", "root_2", "root_1")
    if not all(tracks.get(n, {}).get("pos") and tracks[n].get("rot") for n in names):
        return tracks

    def sample(keys, times, rotation=False):
        t, values = zip(*keys)
        values = np.asarray(values)
        if not rotation:
            return np.stack([np.interp(times, t, v) for v in values.T], axis=1)
        # 和 glTF LINEAR 的最短弧四元数插值一致，输出局部旋转矩阵。
        t = np.asarray(t)
        j = np.searchsorted(t, times).clip(0, len(t) - 1)
        i = (j - 1).clip(0)
        u = ((times - t[i]) / np.maximum(t[j] - t[i], 1e-12)).clip(0, 1)[:, None]
        a, b = values[i], values[j]
        dot = (a * b).sum(axis=1, keepdims=True)
        b = np.where(dot < 0, -b, b)
        angle = np.arccos(np.abs(dot).clip(0, 1))
        # sin(kθ)/sin(θ)，在 θ=0 时极限为 k。
        def weight(k):
            return k * np.sinc(k * angle / np.pi) / np.sinc(angle / np.pi)
        q = a * weight(1 - u) + b * weight(u)
        q /= np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
        x, y, z, w = q.T
        return np.stack((1-2*(y*y+z*z), 2*(x*y+z*w), 2*(x*z-y*w),
                         2*(x*y-z*w), 1-2*(x*x+z*z), 2*(y*z+x*w),
                         2*(x*z+y*w), 2*(y*z-x*w), 1-2*(x*x+y*y)), axis=1).reshape(-1, 3, 3)

    def pose(times):
        p = np.stack([sample(tracks[n]["pos"], times) for n in names], axis=1)
        r = np.stack([sample(tracks[n]["rot"], times, True) for n in names], axis=1)
        # 在共同的 root 空间测量。Hip 和 Chest 各自还有一层父骨。
        p[:, (0, 5)] = p[:, 6:] + (r[:, 6:] @ p[:, (0, 5), :, None])[..., 0]
        r[:, (0, 5)] = r[:, 6:] @ r[:, (0, 5)]
        return p, r

    end = max(keys[-1][0] for n in names for keys in (tracks[n]["pos"], tracks[n]["rot"]))
    if not 1 <= end * fps <= 10000:
        return tracks
    grid = np.arange(round(end * fps) + 1) / fps
    p, r = pose(grid)
    mid, mid_r = pose((grid[1:] + grid[:-1]) * .5)
    links = np.diff(p[:, :6], axis=1)
    lengths = np.linalg.norm(links, axis=2)
    target = (lengths[1:] + lengths[:-1]) * .5
    actual = np.linalg.norm(np.diff(mid[:, :6], axis=1), axis=2)
    # 偏离相邻源帧长度均值超过 0.5% 才细分。避免向普通动作追加密集轨道。
    stretch = (np.abs(actual - target) > .005 * np.maximum(target, 1e-6)).any(axis=1)

    # 接近半圈时各骨的最短弧可能反向。只处理两端相对姿态接近、
    # 中点却离两端都超过 90° 的骨段。trace(A.T @ B) = 1 + 2 cos θ。
    def relative(m):
        return m[:, :5].swapaxes(-1, -2) @ m[:, 1:6]

    def trace_delta(a, b):
        return (a * b).sum(axis=(-1, -2))

    rel, half = relative(r), relative(mid_r)
    twist = ((trace_delta(rel[:-1], rel[1:]) > 1)
             & (trace_delta(rel[:-1], half) < 1)
             & (trace_delta(rel[1:], half) < 1)).any(axis=1)
    # 不覆盖区间内已有的源旋转关键帧。
    if twist.any():
        for name in names:
            for t, _ in tracks[name]["rot"]:
                frame = t * fps
                if 0 <= frame < len(twist) and abs(frame - round(frame)) > 1e-5:
                    twist[int(frame)] = False
    bad = np.flatnonzero(stretch | twist)
    # 对异常超长、持续剧烈跳变的轨道保留原采样，限制额外内存和文件增长。
    if not len(bad) or len(bad) > 512:
        return tracks

    # 在各段起点的旋转空间内插值骨段向量，代替对两端位置分别画直线。
    local = (r[:, :5].swapaxes(-1, -2) @ links[..., None])[..., 0]
    steps = 24
    i = np.repeat(bad, steps - 1)
    u = np.tile(np.arange(1, steps) / steps, len(bad))
    times = (i + u) / fps
    q, rot = pose(times)
    # 从 Spine2 向两端逐段插值相对姿态，位置重建也使用同一组旋转。
    corrected = np.flatnonzero(twist[i])
    for j in corrected:
        for parent, child in ((3, 2), (2, 1), (1, 0), (3, 4), (4, 5)):
            k = min(parent, child)
            a = _quat_from_mat3(rel[i[j], k])
            b = _quat_from_mat3(rel[i[j] + 1, k])
            delta = _mat3_from_q(slerp_q(a, b, u[j]))
            rot[j, child] = rot[j, parent] @ (delta if child > parent else delta.T)
    offsets = local[i] + u[:, None, None] * (local[i+1] - local[i])
    # Hip 并非总指向 Spine0。局部方向也会变化，长度独立按两端源值插值。
    size = np.linalg.norm(offsets, axis=2)
    desired = lengths[i] + u[:, None] * (lengths[i+1] - lengths[i])
    offsets *= np.divide(desired, size, out=np.ones_like(size), where=size > 1e-8)[..., None]
    segments = (rot[:, :5] @ offsets[..., None])[..., 0]
    points = np.zeros_like(q[:, :6])
    points[:, 1:] = np.cumsum(segments, axis=1)
    points += (q[:, :6] - points).mean(axis=1, keepdims=True)
    points[:, (0, 5)] = (rot[:, 6:].swapaxes(-1, -2)
                         @ (points[:, (0, 5)] - q[:, 6:])[..., None])[..., 0]

    # 稀疏通道也要补上区间端点，否则新增采样会影响相邻未修正的帧。
    ends = np.unique(np.r_[bad, bad + 1])
    result = dict(tracks)
    for k, name in enumerate(names[:6]):
        keys = tracks[name]["pos"]
        merged = dict(zip(grid[ends], sample(keys, grid[ends])))
        merged.update(zip(times, points[:, k]))
        merged.update(keys)
        result[name] = dict(tracks[name], pos=sorted(merged.items()))
        if len(corrected) and k != 3:
            keys = tracks[name]["rot"]
            local_rot = rot[corrected, k]
            if k in (0, 5):
                parent = 6 if k == 0 else 7
                local_rot = rot[corrected, parent].swapaxes(-1, -2) @ local_rot
            bounds = grid[np.flatnonzero(np.r_[twist, False] | np.r_[False, twist])]
            rotations = {t: qconj(_quat_from_mat3(m))
                         for t, m in zip(bounds, sample(keys, bounds, True))}
            rotations.update((t, qconj(_quat_from_mat3(m)))
                             for t, m in zip(times[corrected], local_rot))
            rotations.update(keys)
            result[name]["rot"] = sorted(rotations.items())
    return result


def build(glb, out_path, jobs, options):
    g, bin_data = read_glb(glb)
    nodes = g["nodes"]
    name_to_node = {n["name"]: i for i, n in enumerate(nodes) if n.get("name")}
    first_path, first_clip, _ = jobs[0]
    is_mix = options.command == "convert-mix"
    # 保留多源转换用首个文件的第 0 段初始化绑定姿势的行为。
    mot = Mot(first_path, 0 if is_mix else first_clip)
    hip_base = [None, None, None]
    strip_root_motion = not options.keep_root_motion
    tracks = mot.bone_tracks()
    rest = {b["name"]: b["rot"] for b in mot.bones}  # 局部 rest（motlist）
    bone_parent = {b["name"]: (mot.bones[b["parent"]]["name"] if b["parent"] >= 0 else None) for b in mot.bones}
    rest_pos = {b["name"]: b["pos"][:3] for b in mot.bones}
    if len(bin_data) % 4:
        bin_data += b"\x00" * (4 - len(bin_data) % 4)
    views = g.setdefault("bufferViews", [])
    accs = g.setdefault("accessors", [])

    # 骨架重定向（可选）：骨骼 rest 换成 mot 绑定姿势 + 重算 inverseBindMatrices
    if options.bone_rest_from_mot:
        rewrite_bone_rest(g, mot, accs, views, bin_data)

    # glb 骨骼的 rest 旋转/位置（动画通道的基准）；支持 matrix 与 TRS 两种写法
    glb_rest = {}
    glb_rest_pos = {}
    for n in nodes:
        nm = n.get("name")
        if not nm:
            continue
        if n.get("matrix"):
            glb_rest[nm] = mat_quat(n["matrix"])
        elif "rotation" in n:
            glb_rest[nm] = tuple(n["rotation"])
        if "translation" in n:
            glb_rest_pos[nm] = tuple(n["translation"])

    # ---- 导出游戏自带的 IK 接触点骨骼（L_Foot_IK / R_Arm_IK …）
    #
    # mot 里这 4 根的 pos 是**世界坐标**（不是 root 局部坐标）：实测 04_032
    # L_Foot_IK 首帧 (1.81, 0.19, -2.84)，与模型绑定姿势下 L_Foot0 世界
    # (1.46, 0.19, -3.31) 同一坐标系、量级一致。而 mot 的 root pos 也是世界坐标
    # （首帧≈(0,0,0)），所以直接把这些节点挂到**场景根**（不是 root 子级），
    # 动画通道写 mot 原值即可与模型对齐。
    #
    # 之前挂在 root 下、当局部坐标用，结果世界位置多叠了一次 root 位移：
    # 实测 X 偏了 3.2m（≈ root 的 X 位移），IK 把脚拉到错误位置。
    # 它们不参与蒙皮（不是 skin 的 joint），只是普通节点 + 位置通道。
    _ik_names = [b["name"] for b in mot.bones if b["name"].endswith("_IK")]
    if _ik_names:
        _scene = g.get("scenes", [{}])[0]
        _scene_nodes = _scene.setdefault("nodes", [])
        for _nm in _ik_names:
            _rp = next((b["pos"] for b in mot.bones if b["name"] == _nm), None)
            if _rp is None or _nm in name_to_node:
                continue
            _idx = len(nodes)
            nodes.append({"name": _nm,
                          "translation": [float(_rp[0]), float(_rp[1]), float(_rp[2])]})
            _scene_nodes.append(_idx)
            name_to_node[_nm] = _idx
        print("   [ik] 导出接触点骨骼:", ", ".join(
            n for n in _ik_names if n in name_to_node))

    # 对每个 clip 生成一条 animation（共用一个 bin buffer）
    # 根运动累积：每段的 root 都从自己的 0 开始，直接首尾相接会「飘回原点 + 甩回 0°」。
    # 这里把前面所有段的累计位移/旋转加上去，让相邻 clip 的根真正连起来。
    _cum_pos = None      # (x,y,z) 累计位移
    _cum_rot = None      # (x,y,z,w) 累计旋转
    for _ci, (_mp, _clip, _label) in enumerate(jobs):
        if _ci == 0 and (not is_mix or first_clip == 0):
            _mot, _tracks, _rest = mot, tracks, rest
            _bone_parent, _rest_pos = bone_parent, rest_pos
        else:
            _mot = Mot(_mp, _clip)
            _tracks = _mot.bone_tracks()
            _rest = {b["name"]: b["rot"] for b in _mot.bones}
            _bone_parent = {b["name"]: (_mot.bones[b["parent"]]["name"] if b["parent"] >= 0 else None)
                            for b in _mot.bones}
            _rest_pos = {b["name"]: b["pos"][:3] for b in _mot.bones}
        # 每个 clip 单独判定。分支式躯干的首帧已有姿态，逐骨归零会破坏段间相对位置。
        split_positions = _mot.uses_split_positions
        if split_positions and not (options.lock_hip_y or options.hip_y_relative
                                    or options.bone_rest_fix or options.bake_root_rot_to_hip
                                    or options.lock_hip_yaw or options.strip_hip_rot
                                    or options.spine_gain != 1.0):
            _tracks = _split_spine_subframes(_tracks, float(_mot.frame_rate or 60))
        flat_spine_rig = ("root_1" in _rest and "root_2" in _rest
                          and _bone_parent.get("Spine0") == "root"
                          and _bone_parent.get("Spine1") == "root"
                          and _bone_parent.get("Hip") == "root_2")
        channels, samplers = [], []
        # --bake-root-rot-to-hip：预取本 clip 的 root 旋转帧（resample 后），供 Hip 烘焙用
        _root_rot_frames = None
        if options.bake_root_rot_to_hip:
            _rtr = _tracks.get("root", {})
            if "rot" in _rtr and _rtr["rot"]:
                _root_rot_frames = resample_rot(_rtr["rot"], float(_mot.frame_rate or 60), 8.0)
        for bone_name, tr in _tracks.items():
            # 根运动：mot 里 root 的位移是「游戏世界坐标」（实测 04_114 跑到
            # X -16.5~12.7 / Y -17.4~22.4 / Z 12.6~35.4），而模型顶点是局部坐标。
            # 直接写进去会把整个模型推出视野——表现成「模型跑飞」或「看着全直」。
            # 必须先减去本 clip 首帧（相对化，从原点起步），跨 clip 时再把上一段
            # 的末位移累积上去，这样多段串起来才是连续轨迹。
            if bone_name == "root" and "pos" in tr and tr["pos"]:
                pf = tr["pos"]
                bx, by, bz = pf[0][1]
                # X/Z 减去首帧（保留水平轨迹），Y 默认直接锁死到 0：
                # 实测 04_114 的 root Y 跨度 40 米（-17.4~22.4），那是地形高度
                # 混进了位移；跑动动作不该上下几十米，锁死后模型才不会「四处乱飞」。
                # Y 锁到 0：root 的 rest translation 是 (0,0,1.5)，Y 本来就是 0。
                # 用首帧值（-8.24）会把模型压低八米。
                # --keep-root-y：Y 不再锁 0，改为和 X/Z 一样减去首帧（相对化），
                # 保留跳跃/升降的合法起伏。换模型/动作看到下面的警告时按需打开。
                _ys = [p[1] for (_t, p) in pf]
                _y_span = max(_ys) - min(_ys)
                if options.keep_root_y:
                    pf = [(t, (p[0] - bx, p[1] - by, p[2] - bz)) for (t, p) in pf]
                else:
                    if _y_span > 0.05:
                        print("   [root] WARN 剥离 root 位移 Y：%s 原始 Y 跨度 %.2f m"
                              "（首帧 %.2f）；若属合法跳跃/升降请加 --keep-root-y"
                              % (_label, _y_span, by))
                    pf = [(t, (p[0] - bx, 0.0, p[2] - bz)) for (t, p) in pf]
                if _cum_pos is not None:
                    cx, cy, cz = _cum_pos
                    pf = [(t, (p[0] + cx, p[1] + cy, p[2] + cz)) for (t, p) in pf]
                last = pf[-1][1]
                _cum_pos = (float(last[0]), float(last[1]), float(last[2]))
                tr = dict(tr)
                tr["pos"] = pf
                _tracks[bone_name] = tr
                print("   [root] 相对化后末位移 (%.2f, %.2f, %.2f)" % _cum_pos)
            if strip_root_motion and bone_name == "root" and "pos" in tr:
                tr = {k: v for k, v in tr.items() if k != "pos"}
            if options.strip_root_rot and bone_name == "root" and "rot" in tr:
                tr = {k: v for k, v in tr.items() if k != "rot"}
            if options.strip_hip_rot and bone_name == "Hip" and "rot" in tr:
                tr = {k: v for k, v in tr.items() if k != "rot"}
            node = name_to_node.get(bone_name)
            if node is None:
                continue
            r = _rest.get(bone_name)
            if "rot" in tr and r:
                frames = tr["rot"]
                if frames:
                    # 消除稀疏关键帧造成的插值跳变
                    frames = resample_rot(frames, float(_mot.frame_rate or 60), 8.0)
                    times = np.array([t for t, q in frames], dtype="<f4")
                    gr = glb_rest.get(bone_name)
                    mr = _rest.get(bone_name)
                    # mot 的旋转通道是「绝对局部旋转」（绑定帧 ≈ mot rest），不是增量。
                    # glb 需要的是「相对绑定姿势的增量」叠加在 glb 骨骼的 rest 旋转上：
                    #     glb_local = glb_rest × (qconj(mot_rest)^-1 × qconj(mot_anim))
                    # 直接写 qconj(mot_anim) 等于把 mot 的绝对旋转当成增量，会多转
                    # 一个「mot rest」的角度 —— 前腿/脊椎的姿势偏差、幅度放大都出在这。
                    # （qconj：mot 的四元数约定与 glb 相反，实测轴一致性 97.6% vs 2.4%）
                    quats = []
                    for _t, _q in frames:
                        q = qconj(_q)  # mot 约定 → glb 约定
                        if options.bake_root_rot_to_hip and bone_name == "Hip" and _root_rot_frames:
                            # 剥掉 root 后，把 root 旋转乘回 Hip：W_hip = R_root × R_hip_local
                            _rq = _rot_at(_root_rot_frames, _t)
                            if _rq is not None:
                                q = qmul(_rq, q)
                        if options.bone_rest_fix and gr is not None and mr is not None:
                            # 相对化：增量叠加在 glb rest 上（对照实验，默认不用）
                            delta = qmul(qconj(_q), mr)
                            if options.spine_gain != 1.0 and bone_name.startswith("Spine"):
                                delta = q_scale(delta, options.spine_gain)
                            q = qmul(gr, delta)
                        elif options.spine_gain != 1.0 and bone_name.startswith("Spine"):
                            # 旧公式：直接放大绝对局部旋转的角度（--spine-gain 0.3 的语义）
                            q = q_scale(q, options.spine_gain)
                        quats.append(q)
                    if options.lock_hip_yaw and bone_name == "Hip" and quats:
                        # 去掉 Hip 世界朝向的 yaw 分量，只留 pitch/roll（原地播放不转）
                        quats = [_lock_yaw(_qq) for _qq in quats]
                    quats = np.array(quats, dtype="<f4")
                    # 四元数符号统一：q 和 -q 是同一个旋转，但符号不一致时
                    # three.js 的 slerp 会走「相反方向」的那一半路径。
                    # 实测 04_114 的 root 转身角度在 122°→89°→119°→173° 之间来回跳，
                    # 就是符号翻转造成的，视觉上表现为模型左右乱摆、像站在斜面上。
                    if len(quats) > 1:
                        for _i in range(1, len(quats)):
                            if float(np.dot(quats[_i - 1], quats[_i])) < 0.0:
                                quats[_i] = -quats[_i]
                    t_acc = add_acc(accs, views, bin_data, times, "SCALAR")
                    q_acc = add_acc(accs, views, bin_data, quats, "VEC4")
                    samplers.append({"input": t_acc, "output": q_acc, "interpolation": "LINEAR"})
                    channels.append({"sampler": len(samplers) - 1,
                                     "target": {"node": node, "path": "rotation"}})
            if "pos" in tr:
                frames = tr["pos"]
                # Hip 是真正的根（root 是空节点），它的位移就是**角色整体移动**。
                # 原地播放时锁死水平位移（X/Z），只保留 Y 的起伏。
                #
                # 实测（2026-11-14）：Hip 静止时距原点 4.15，但
                #   em0082_01_022 起止位移 6.63、em0082_04_114 是 5.04、
                #   em0082_04_165 中途跨度 5.82 —— 播完模型会挪几米，
                #   连续播放越走越远，甚至跑出屏幕。
                # 先试过「只减线性漂移」，结果 04_114 的变化率反而从 55% 涨到 177%
                # （它的起止位移比总跨度还大，减完把中间推到更远），所以改成锁死。
                if ((strip_root_motion and not flat_spine_rig)
                        or options.lock_hip_y or options.hip_y_relative) and bone_name == "Hip" and len(frames) >= 2:
                    # 全局基准：用**第一个 clip** 的 Hip 水平位置，所有 clip 共用。
                    #
                    # 各 clip 锁到自己的首帧会让水平位置各不相同：
                    #   00_003_Loop X 0.262 / Z -3.227、00_007 X -1.214 / Z -2.917、
                    #   01_013 X 0.257 / Z -1.890。
                    # 单独播看不出来，但多 clip **串成一条**时会沿这些值漂移
                    # （实测拼接后 Hip 水平跨度 4.7，角色在段间平移）。
                    # 统一基准后每个 clip 的水平位置一致，拼接就没有位移。
                    if hip_base[0] is None:
                        hip_base[0] = float(frames[0][1][0])
                        hip_base[1] = float(frames[0][1][1])
                        hip_base[2] = float(frames[0][1][2])
                    x0, z0 = hip_base[0], hip_base[2]
                    xs = [f[0] for _, f in frames]
                    zs = [f[2] for _, f in frames]
                    base_y = hip_base[1]
                    seg_y0 = float(frames[0][1][1])
                    if options.lock_hip_y:
                        frames = [(t, (x0, base_y, z0)) for (t, _p) in frames]
                    elif options.hip_y_relative:
                        # 段内相对：减去本段首帧，再加全局基准
                        frames = [(t, (x0, base_y + (p[1] - seg_y0), z0))
                                  for (t, p) in frames]
                    else:
                        frames = [(t, (x0, p[1], z0)) for (t, p) in frames]
                    # 整体高度修正：Hip 的锁定基准来自 mot 首帧（Hip rest），
                    # 而 glb 绑定姿势的 Hip Y 更高，直接用会让整个模型下沉/穿地。
                    # 加一个固定偏移把模型抬回来（默认 0，04_032 实测约 +0.215）。
                    if options.hip_y_offset != 0.0:
                        frames = [(t, (p[0], p[1] + options.hip_y_offset, p[2]))
                                  for (t, p) in frames]
                    tr = dict(tr)
                    tr["pos"] = frames
                    print("   [hip] %-22s 锁定水平（原跨度 x=%.2f z=%.2f）"
                          % (_label, max(xs) - min(xs), max(zs) - min(zs)))
                if frames and (split_positions or any(abs(v) > 1e-6 for t, f in frames for v in f)):
                    # 显式零位移同样有效。只对未验证的旧布局保留首帧偏移兼容路径。
                    if flat_spine_rig and not split_positions and bone_name != "root":
                        g_rp = glb_rest_pos.get(bone_name)
                        if g_rp is not None and frames:
                            p0 = frames[0][1]
                            frames = [(t, (g_rp[0] + p[0] - p0[0],
                                           g_rp[1] + p[1] - p0[1],
                                           g_rp[2] + p[2] - p0[2]))
                                      for (t, p) in frames]
                    if options.bone_rest_fix and bone_name != "root":
                        g_rp = glb_rest_pos.get(bone_name)
                        m_rp = _rest_pos.get(bone_name)
                        if g_rp is not None and m_rp is not None:
                            frames = [(t, (g_rp[0] + p[0] - m_rp[0],
                                           g_rp[1] + p[1] - m_rp[1],
                                           g_rp[2] + p[2] - m_rp[2]))
                                      for (t, p) in frames]
                    rel = frames
                    rtimes = np.array([t for t, p in rel], dtype="<f4")
                    # mot 的 pos 本身就是「Y-up 的绝对局部位置」，和 glb 的坐标系一致，
                    # **不需要交换 y/z**（之前那一步是错的，导致所有骨骼 y/z 颠倒）。
                    # 验证：mot 的 Hip rest = (+0.262, +1.809, -3.227)，
                    # 而 hip 的首帧 pos 也是 (+0.262, +1.809, -3.227) —— 完全相同，
                    # 且与 glb 的 rest (+0.000, +2.070, -3.600) 同量级同方向；
                    # Spine0/1/2 的 z（0.591/0.676/0.808）也对应 glb rest 的 0.600/0.700/0.900。
                    pos = np.array([p for t, p in rel], dtype="<f4")
                    t_acc = add_acc(accs, views, bin_data, rtimes, "SCALAR")
                    p_acc = add_acc(accs, views, bin_data, pos, "VEC3")
                    samplers.append({"input": t_acc, "output": p_acc, "interpolation": "LINEAR"})
                    channels.append({"sampler": len(samplers) - 1,
                                     "target": {"node": node, "path": "translation"}})
        if not channels:
            raise ValueError(f"动作 {_mp}:{_clip} 没有匹配基底的通道")
        g.setdefault("animations", []).append({
            "name": _label, "channels": channels, "samplers": samplers})
        print("   %-24s -> %d channels" % (_label, len(channels)))

    g["buffers"] = [{"byteLength": len(bin_data)}]
    new_json = json.dumps(g, separators=(",", ":")).encode()
    new_json += b" " * ((4 - len(new_json) % 4) % 4)
    total = 12 + 8 + len(new_json) + 8 + len(bin_data)
    out = struct.pack("<III", 0x46546C67, 2, total) + struct.pack("<I", len(new_json)) + b"JSON" + new_json + struct.pack("<I", len(bin_data)) + b"BIN\x00" + bytes(bin_data)
    with staging_dir(Path(out_path).absolute().parent) as work:
        candidate = work / "animation.glb"
        candidate.write_bytes(out)
        read_complete_glb(candidate)
        os.replace(candidate, out_path)
    print("wrote", out_path, "channels", len(channels), "size", len(out))


def main(argv=None):
    glb, out, selections, options = parse_args(argv)
    try:
        build(glb, out, resolve_jobs(selections), options)
    except (OSError, ValueError, KeyError, IndexError, struct.error) as exc:
        raise SystemExit(f"动作导出失败：{exc}") from None


if __name__ == "__main__":
    main()
