#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把多 clip glb 拼成**一条**连续动画。

输入是 `mot_glb.py convert-mix` 的产物（一个 glb 里 N 个独立 animation），
输出是一个只剩一条 animation 的 glb：各段按顺序排列，段与段之间按
`--fade` 秒交叉淡入淡出。

为什么要自己拼：glTF 的 animation 是「多个 channel 各自一条时间轴」，
没有"播放列表"的概念。要连续播放只能把时间轴真正接起来。

做法：
  1. 每段的时长 = 该段 channel 时间的最大值
  2. 段与段按有效重叠时长交叉淡化，短段保留可采样区间
  3. 以 --fps 均匀采样整条时间轴，每个采样点上按权重混合覆盖它的各段
       rotation 用 slerp，translation / scale 用线性
  4. 某段缺某通道时不参与混合。本通道全无贡献时保持最近有效值，起始使用节点姿势。

用法：
  python tools/re_rise/concat_anim.py <多clip.glb> <out.glb>
      [--clips name1,name2,... | --clip-indices 0,1] [--fade 0.2] [--fps 60] [--name concat]
"""
import argparse
import json
import os
import struct
from pathlib import Path

import numpy as np

from mot_glb import _quat_from_mat3
from artifact_output import read_complete_glb, staging_dir

COMP = {"rotation": 4, "translation": 3, "scale": 3}
REST_TRS = {"rotation": (0, 0, 0, 1), "translation": (0, 0, 0), "scale": (1, 1, 1)}
EPS = 1e-9


def read_glb(path):
    d = Path(path).read_bytes()
    ln = struct.unpack_from("<I", d, 12)[0]
    g = json.loads(d[20:20 + ln])
    bd = d[20 + ln + 8:]
    return g, bytearray(bd)


def acc_data(g, bd, idx, ncomp):
    a = g["accessors"][idx]
    bv = g["bufferViews"][a["bufferView"]]
    off = bv.get("byteOffset", 0) + a.get("byteOffset", 0)
    n = a["count"]
    dt = np.dtype("<f4")
    return np.frombuffer(bytes(bd[off:off + n * ncomp * 4]), dtype=dt).reshape(-1, ncomp).copy()


def slerp(q0, q1, t):
    """q0/q1: (...,4)；t: (...,1) 或标量。"""
    t = np.asarray(t, dtype=np.float64)
    if t.ndim == q0.ndim - 1:
        t = t[..., None]
    d = np.sum(q0 * q1, axis=-1, keepdims=True)
    q1 = np.where(d < 0, -q1, q1)
    d = np.clip(np.abs(d), -1.0, 1.0)
    theta = np.arccos(d)
    sin_t = np.sin(theta)
    small = sin_t < 1e-6
    safe = np.maximum(sin_t, 1e-8)
    w0 = np.where(small, 1.0 - t, np.sin((1.0 - t) * theta) / safe)
    w1 = np.where(small, t, np.sin(t * theta) / safe)
    out = w0 * q0 + w1 * q1
    n = np.linalg.norm(out, axis=-1, keepdims=True)
    return out / np.maximum(n, 1e-8)


def sample(times, values, q, is_quat, interpolation):
    """在查询时刻 q（数组）上采样一条通道。"""
    n = len(times)
    if n == 1:
        return np.repeat(values[:1], len(q), axis=0)
    idx = np.searchsorted(times, q, side="right") - 1
    if interpolation == "STEP":
        return values[np.clip(idx, 0, n - 1)]
    idx = np.clip(idx, 0, n - 2)
    t0, t1 = times[idx], times[idx + 1]
    a = np.clip((q - t0) / np.maximum(t1 - t0, 1e-9), 0.0, 1.0)
    if is_quat:
        return slerp(values[idx], values[idx + 1], a)
    return values[idx] * (1.0 - a)[..., None] + values[idx + 1] * a[..., None]


def select_animations(animations, names, indices):
    if indices is not None:
        try:
            order = [int(value) for value in indices.split(",")]
        except ValueError:
            raise ValueError("--clip-indices 需要逗号分隔的动画索引") from None
        if any(not 0 <= index < len(animations) for index in order):
            raise ValueError("串联片段索引越界")
        return [animations[index] for index in order]
    if names:
        by_name = {animation.get("name", ""): animation for animation in animations}
        order = [name.strip() for name in names.split(",") if name.strip()]
        missing = [name for name in order if name not in by_name]
        if missing:
            raise ValueError(f"找不到 clip：{', '.join(missing)}")
        return [by_name[name] for name in order]
    return animations


def read_segment(g, bd, animation):
    tracks = {}
    end = 0.0
    name = animation.get("name", "")
    for channel in animation.get("channels", []):
        target = channel["target"]
        path = target["path"]
        if path not in COMP:
            continue
        key = (target["node"], path)
        sampler = animation["samplers"][channel["sampler"]]
        interpolation = sampler.get("interpolation", "LINEAR")
        if interpolation not in ("LINEAR", "STEP"):
            raise ValueError(f"片段 {name} 的 {path} 使用未支持的插值 {interpolation}")
        times = acc_data(g, bd, sampler["input"], 1)[:, 0].astype(np.float64)
        values = acc_data(g, bd, sampler["output"], COMP[path]).astype(np.float64)
        if (not len(times) or len(times) != len(values) or not np.isfinite(times).all()
                or not np.isfinite(values).all() or times[0] < 0 or np.any(np.diff(times) <= 0)):
            raise ValueError(f"片段 {name} 的 {path} 采样无效")
        if key in tracks:
            raise ValueError(f"片段 {name} 含重复通道 {key}")
        if path == "rotation":
            norms = np.linalg.norm(values, axis=1, keepdims=True)
            if np.any(norms <= EPS):
                raise ValueError(f"片段 {name} 含无效旋转")
            values = values / norms
        tracks[key] = (times, values, interpolation)
        end = max(end, float(times[-1]))
    if not tracks:
        raise ValueError(f"片段 {name} 没有可串联的位移、旋转或缩放通道")
    return tracks, max(end, 1e-3)


def initial_value(node, path):
    if "matrix" not in node:
        value = np.asarray(node.get(path, REST_TRS[path]), dtype=np.float64)
    else:
        matrix = np.asarray(node["matrix"], dtype=np.float64).reshape(4, 4).T
        if path == "translation":
            return matrix[:3, 3]
        basis = matrix[:3, :3]
        scale = np.linalg.norm(basis, axis=0)
        if np.linalg.det(basis) < 0:
            scale[0] *= -1
        if path == "scale":
            return scale
        if np.any(np.abs(scale) <= EPS):
            return np.asarray(REST_TRS[path])
        value = np.asarray(_quat_from_mat3(basis / scale))
    if path == "rotation":
        length = np.linalg.norm(value)
        return value / length if length > EPS else np.asarray(REST_TRS[path])
    return value


def segment_weights(durations, fade, fps):
    # 重叠不能把相邻任一短段吞掉。每个淡入和淡出使用其实际重叠长度。
    shortest = np.minimum(durations[:-1], durations[1:])
    overlaps = np.where(fade < shortest, fade, shortest * 0.5)
    starts = np.r_[0.0, np.cumsum(durations[:-1] - overlaps)]
    total = starts[-1] + durations[-1]
    times = np.linspace(0, total, max(2, int(round(total * fps)) + 1))
    locals_ = times[None, :] - starts[:, None]
    weights = ((locals_ >= -EPS) & (locals_ <= durations[:, None] + EPS)).astype(np.float64)
    for i, overlap in enumerate(overlaps):
        if overlap > 0:
            weights[i] = np.minimum(weights[i], np.clip((durations[i] - locals_[i]) / overlap, 0.0, 1.0))
            weights[i + 1] = np.minimum(weights[i + 1], np.clip(locals_[i + 1] / overlap, 0.0, 1.0))
    return times, locals_, weights


def blend_channel(key, segments, locals_, weights, node, hard_cut):
    path = key[1]
    is_quat = path == "rotation"
    count = weights.shape[1]
    sums = np.zeros((count, COMP[path]), dtype=np.float64)
    totals = np.zeros(count, dtype=np.float64)
    if is_quat:
        first = sums.copy()
    for tracks, local, weight in zip(segments, locals_, weights):
        track = tracks.get(key)
        active = weight > EPS
        if track is None or not active.any():
            continue
        times, values, interpolation = track
        v = sample(times, values, local[active], is_quat, interpolation)
        if hard_cut:
            # 在零重叠边界选后一个有贡献的片段。
            sums[active] = v
            totals[active] = 1.0
            if is_quat:
                first[active] = v
            continue
        if is_quat:
            fresh = totals[active] <= EPS
            slots = np.flatnonzero(active)
            first[slots[fresh]] = v[fresh]
            aligned = np.sum(v * sums[active], axis=1) < 0
            v[aligned] *= -1
        sums[active] += v * weight[active, None]
        totals[active] += weight[active]

    covered = totals > EPS
    if is_quat:
        norms = np.linalg.norm(sums, axis=1, keepdims=True)
        values = np.where(norms > EPS, sums / np.maximum(norms, EPS), first)
    else:
        values = sums / np.maximum(totals, EPS)[:, None]
    last = np.maximum.accumulate(np.where(covered, np.arange(count), -1))
    values = values[np.maximum(last, 0)]
    if last[0] < 0:
        values[last < 0] = initial_value(node, path)
    if is_quat:
        dots = np.sum(values[:-1] * values[1:], axis=1)
        values[1:] *= np.cumprod(np.where(dots < 0, -1.0, 1.0))[:, None]
    return values


def concatenate(g, bd, sequence, fade, fps, name):
    if not sequence:
        raise ValueError("没有可串联的动画")
    print("拼接 %d 段：" % len(sequence))
    segments = []
    durations = []
    for animation in sequence:
        tracks, duration = read_segment(g, bd, animation)
        print("    %s：%.2fs / %d 通道" % (animation.get("name", ""), duration, len(tracks)))
        segments.append(tracks)
        durations.append(duration)

    times, locals_, weights = segment_weights(np.asarray(durations), fade, fps)
    times = times.astype("<f4")
    if not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError("串联采样时间超出 float32 精度")
    print("总时长 %.2fs，采样 %d 帧 @ %.2ffps" % (times[-1], len(times), fps))
    keys = sorted({key for tracks in segments for key in tracks})
    samplers, channels = [], []
    t_acc = add_acc(g, bd, times, 1, "SCALAR")
    for key in keys:
        node, path = key
        values = blend_channel(key, segments, locals_, weights, g["nodes"][node], fade == 0)
        ncomp = COMP[path]
        v_acc = add_acc(g, bd, values, ncomp, "VEC%d" % ncomp)
        samplers.append({"input": t_acc, "output": v_acc, "interpolation": "LINEAR"})
        channels.append({"sampler": len(samplers) - 1, "target": {"node": node, "path": path}})
    g["animations"] = [{"name": name, "channels": channels, "samplers": samplers}]
    print("输出通道 %d" % len(channels))


def main():
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("src")
    ap.add_argument("out")
    selection = ap.add_mutually_exclusive_group()
    selection.add_argument("--clips", default="", help="按顺序指定 clip 名（逗号分隔），默认全部")
    selection.add_argument("--clip-indices", help="按顺序指定动画索引（从 0 开始，逗号分隔）")
    ap.add_argument("--fade", type=float, default=0.2, help="段间交叉淡化秒数")
    ap.add_argument("--fps", type=float, default=60.0)
    ap.add_argument("--name", default="concat")
    args = ap.parse_args()
    if not np.isfinite(args.fade) or args.fade < 0 or not np.isfinite(args.fps) or args.fps <= 0:
        ap.error("需要有限且非负的淡化秒数，以及有限且为正的帧率")
    try:
        g, bd = read_glb(args.src)
        sequence = select_animations(g.get("animations", []), args.clips, args.clip_indices)
        concatenate(g, bd, sequence, args.fade, args.fps, args.name)
        with staging_dir(Path(args.out).absolute().parent) as work:
            candidate = work / "concat.glb"
            write_glb(candidate, g, bd)
            read_complete_glb(candidate)
            os.replace(candidate, args.out)
    except (OSError, ValueError, KeyError, IndexError, struct.error) as exc:
        raise SystemExit(f"串联失败：{exc}") from None
    print("已写 %s" % args.out)


def add_acc(g, bd, arr, ncomp, atype):
    """把数组追加进 bin，登记 bufferView / accessor，返回 accessor 下标。"""
    arr = np.asarray(arr, dtype="<f4")
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    while len(bd) % 4:
        bd.append(0)
    off = len(bd)
    raw = arr.astype("<f4").tobytes()
    bd.extend(raw)
    g.setdefault("bufferViews", []).append({
        "buffer": 0, "byteOffset": off, "byteLength": len(raw)})
    bv = len(g["bufferViews"]) - 1
    acc = {"bufferView": bv, "componentType": 5126, "count": int(arr.shape[0]),
           "type": atype}
    if atype == "SCALAR":
        acc["min"] = [float(arr[:, 0].min())]
        acc["max"] = [float(arr[:, 0].max())]
    g.setdefault("accessors", []).append(acc)
    return len(g["accessors"]) - 1


def write_glb(path, g, bd):
    while len(bd) % 4:
        bd.append(0)
    g["buffers"] = [{"byteLength": len(bd)}]
    js = json.dumps(g, separators=(",", ":")).encode("utf-8")
    while len(js) % 4:
        js += b" "
    total = 12 + 8 + len(js) + 8 + len(bd)
    with open(path, "wb") as f:
        f.write(struct.pack("<III", 0x46546C67, 2, total))
        f.write(struct.pack("<II", len(js), 0x4E4F534A))
        f.write(js)
        f.write(struct.pack("<II", len(bd), 0x004E4942))
        f.write(bytes(bd))


if __name__ == "__main__":
    main()

