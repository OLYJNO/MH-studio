"""Pose-driven offline bake shared by the legacy CTC and Rise chain tools."""

from collections import deque
from dataclasses import dataclass
import math
import os
from pathlib import Path

import numpy as np

from mot_glb import _mat3_from_q, _quat_from_mat3, add_acc, qmul, read_glb, slerp_q
from artifact_output import read_complete_glb, same_output, staging_dir
from concat_anim import write_glb
from verlet import PosedVerletChain


EPS = 1e-9
TRS = {'translation': 0, 'rotation': 1, 'scale': 2}
_BAKED_NAMES = ('phys_ctc', 'physics_chain')


def unit_quaternion(value):
    value = np.asarray(value, dtype=np.float64)
    length = float(np.linalg.norm(value))
    if not np.isfinite(length) or length <= EPS:
        raise ValueError('骨骼旋转不是有限四元数')
    return value / length


def read_trs(node):
    if 'matrix' not in node:
        return (node.get('translation', (0, 0, 0)), unit_quaternion(node.get('rotation', (0, 0, 0, 1))),
                node.get('scale', (1, 1, 1)))
    matrix = np.asarray(node['matrix'], dtype=np.float64).reshape(4, 4).T
    basis = matrix[:3, :3]
    scale = np.linalg.norm(basis, axis=0)
    if np.linalg.det(basis) < 0:
        scale[0] *= -1
    rotation = basis / np.where(np.abs(scale) > EPS, scale, 1.0)
    quat = unit_quaternion(_quat_from_mat3(rotation))
    if not np.allclose(_mat3_from_q(quat) * scale, basis, rtol=1e-5, atol=1e-5):
        raise ValueError(f"骨骼 {node.get('name', '')} 的矩阵不能无损转换为 TRS")
    return matrix[:3, 3], quat, scale


def local_matrix(translation, rotation, scale):
    matrix = np.eye(4)
    matrix[:3, :3] = _mat3_from_q(rotation) * scale
    matrix[:3, 3] = translation
    return matrix


class Rig:
    def __init__(self, nodes):
        self.nodes = nodes
        self.parents = [-1] * len(nodes)
        self.names = {}
        for i, node in enumerate(nodes):
            if node.get('name'):
                self.names.setdefault(node['name'], []).append(i)
            for child in node.get('children', []):
                if not 0 <= child < len(nodes) or self.parents[child] >= 0:
                    raise ValueError('GLB 骨骼应为单父层级')
                self.parents[child] = i
        pending = deque(i for i, parent in enumerate(self.parents) if parent < 0)
        self.order = []
        while pending:
            i = pending.popleft()
            self.order.append(i)
            pending.extend(nodes[i].get('children', []))
        if len(self.order) != len(nodes):
            raise ValueError('GLB 骨骼层级存在循环')
        self.rest = [np.array(part, dtype=np.float64) for part in zip(*(read_trs(node) for node in nodes))]

    def world_pose(self, pose):
        translation, rotation, scale = pose
        world = np.empty((len(self.nodes), 4, 4))
        for i in self.order:
            local = local_matrix(translation[i], rotation[i], scale[i])
            parent = self.parents[i]
            world[i] = world[parent] @ local if parent >= 0 else local
        return world


@dataclass(frozen=True)
class Binding:
    # Each edge rotates the parent to point toward the sampled child. A named
    # CTC leaf may have an implicit tip on its local -Y axis.
    nodes: tuple[int, ...]
    damping: float
    spring: float
    virtual_tip: bool = False
    limits: tuple[float, ...] = ()

    def edges(self):
        children = self.nodes[1:] + ((None,) if self.virtual_tip else ())
        return zip(self.nodes, children)

    def points(self, world):
        points = world[list(self.nodes), :3, 3]
        if self.virtual_tip:
            tip = world[self.nodes[-1]] @ [0, -0.1, 0, 1]
            points = np.vstack((points, tip[:3]))
        return points


def source_animation(g, clip):
    animations = g.get('animations', [])
    if clip == 'static':
        return None, None
    if clip is not None:
        if type(clip) is not int or not 0 <= clip < len(animations):
            raise ValueError(f'基础动作索引 {clip} 越界（共 {len(animations)} 段）')
        return clip, animations[clip]
    for i, animation in enumerate(animations):
        name = animation.get('name', '')
        extras = animation.get('extras')
        if name not in _BAKED_NAMES and not (isinstance(extras, dict) and 'legacyPhysics' in extras):
            return i, animation
    return None, None


def accessor(g, binary, index, width):
    acc = g['accessors'][index]
    if acc.get('componentType') != 5126 or 'sparse' in acc or acc['type'] != ('SCALAR' if width == 1 else f'VEC{width}'):
        raise ValueError('烘焙需要内嵌的 FLOAT32 动画采样')
    view = g['bufferViews'][acc['bufferView']]
    offset = acc.get('byteOffset', 0)
    stride = view.get('byteStride', width * 4)
    count = acc['count']
    if count < 1 or stride < width * 4 or offset < 0 or offset + (count - 1) * stride + width * 4 > view['byteLength']:
        raise ValueError('动画采样访问器越界')
    return np.ndarray((count, width), dtype='<f4', buffer=binary,
                      offset=view.get('byteOffset', 0) + offset, strides=(stride, 4)).astype(np.float64)


def base_tracks(g, binary, animation):
    transforms = []
    duration = 0.0
    if animation is None:
        return transforms, duration
    for channel in animation['channels']:
        sampler = animation['samplers'][channel['sampler']]
        times = accessor(g, binary, sampler['input'], 1)[:, 0]
        if not np.isfinite(times).all() or times[0] < 0 or np.any(np.diff(times) <= 0):
            raise ValueError('基础动作时间必须有限、非负且严格递增')
        duration = max(duration, float(times[-1]))
        node, path = channel['target'].get('node'), channel['target']['path']
        if path not in TRS:
            continue
        is_rotation = path == 'rotation'
        values = accessor(g, binary, sampler['output'], 4 if is_rotation else 3)
        interpolation = sampler.get('interpolation', 'LINEAR')
        if (interpolation not in ('STEP', 'LINEAR', 'CUBICSPLINE') or not np.isfinite(values).all()
                or len(values) != len(times) * (3 if interpolation == 'CUBICSPLINE' else 1)):
            raise ValueError(f'基础动作 {path} 通道采样无效')
        transforms.append((node, TRS[path], times, values, interpolation, is_rotation))
    return transforms, duration


def sample_track(times, values, kind, is_rotation, time):
    j = int(np.searchsorted(times, time, side='right'))
    if j == 0 or j == len(times) or kind == 'STEP':
        i = max(0, j - 1)
        value = values[3 * i + 1] if kind == 'CUBICSPLINE' else values[i]
    else:
        i = j - 1
        dt = times[j] - times[i]
        t = (time - times[i]) / dt
        if kind == 'CUBICSPLINE':
            value = ((2*t**3 - 3*t**2 + 1) * values[3*i+1] + (t**3 - 2*t**2 + t) * dt * values[3*i+2]
                     + (-2*t**3 + 3*t**2) * values[3*j+1] + (t**3 - t**2) * dt * values[3*j])
        elif is_rotation:
            value = slerp_q(unit_quaternion(values[i]), unit_quaternion(values[j]), t)
        else:
            value = (1 - t) * values[i] + t * values[j]
    return unit_quaternion(value) if is_rotation else value


def sample_pose(rig, tracks, time):
    pose = [part.copy() for part in rig.rest]
    for node, channel, times, values, kind, is_rotation in tracks:
        pose[channel][node] = sample_track(times, values, kind, is_rotation, time)
    return pose


def rotation_between(a, b):
    a_len, b_len = np.linalg.norm(a), np.linalg.norm(b)
    if min(a_len, b_len) <= EPS:
        return np.array([0., 0., 0., 1.])
    a, b = a / a_len, b / b_len
    dot = np.clip(a @ b, -1, 1)
    if dot < -1 + EPS:
        axis = np.cross(a, np.eye(3)[np.argmin(np.abs(a))])
        return unit_quaternion([*axis, 0])
    return unit_quaternion([*np.cross(a, b), 1 + dot])


def solve_rotations(rig, tracks, timeline, bindings, gravity):
    edges = {}
    for slot, binding in enumerate(bindings):
        for i, (node, child) in enumerate(binding.edges()):
            if node in edges:
                raise ValueError(f"物理链对骨骼 {rig.nodes[node].get('name', node)} 的绑定重复")
            edges[node] = (slot, i, child)
    if not edges:
        raise ValueError('没有匹配到可烘焙的骨骼链')
    output = {node: [] for node in edges}
    previous_time = 0.0
    chains, old_guides = [], []
    for time in timeline:
        pose = sample_pose(rig, tracks, time)
        original = rig.world_pose(pose)
        guides = [binding.points(original) for binding in bindings]
        if not chains:
            chains = [PosedVerletChain(guide, binding.damping, gravity, binding.spring)
                      for binding, guide in zip(bindings, guides)]
        else:
            elapsed = time - previous_time
            substeps = max(1, math.ceil(elapsed * 60))
            for chain, previous, guide in zip(chains, old_guides, guides):
                for step in range(1, substeps + 1):
                    chain.step(elapsed / substeps, previous + (guide - previous) * (step / substeps))
        translation, rotation, scale = pose
        world = np.empty_like(original)
        for i in rig.order:
            parent = rig.parents[i]
            parent_matrix = world[parent] if parent >= 0 else np.eye(4)
            quat = rotation[i]
            if i in edges:
                slot, edge, child = edges[i]
                chain = chains[slot]
                tip = translation[child] if child is not None else np.array([0., -0.1, 0.])
                authored = _mat3_from_q(quat) @ (scale[i] * tip)
                solved = np.linalg.solve(parent_matrix[:3, :3], chain.pos[edge+1] - chain.pos[edge])
                delta = rotation_between(authored, solved)
                limits = bindings[slot].limits
                limit = limits[edge] if limits else 0.
                angle = 2 * math.acos(float(np.clip(delta[3], 0, 1)))
                if 0 < limit < angle:
                    delta = slerp_q((0., 0., 0., 1.), delta, limit / angle)
                quat = unit_quaternion(qmul(delta, quat))
                values = output[i]
                values.append(-quat if values and quat @ values[-1] < 0 else quat)
            world[i] = parent_matrix @ local_matrix(translation[i], quat, scale[i])
        old_guides, previous_time = guides, time
    return output


def bake_glb(model, out, bind, name, *, frames=None, fps=30., clip=None, gravity=9.8):
    if same_output(model, out):
        raise ValueError('烘焙输出不能覆盖源模型')
    if not math.isfinite(fps) or fps <= 0 or (frames is not None and (type(frames) is not int or frames < 1)):
        raise ValueError('需要正帧率和正整数帧数')
    if not math.isfinite(gravity) or gravity < 0:
        raise ValueError('重力需要是非负有限数值')
    read_complete_glb(model)
    g, binary = read_glb(model)
    rig = Rig(g['nodes'])
    index, animation = source_animation(g, clip)
    tracks, duration = base_tracks(g, binary, animation)
    if animation is None:
        times = np.arange(frames if frames is not None else 120, dtype=np.float64) / fps
    elif duration > 0:
        count = max(2, frames if frames is not None else math.ceil(duration * fps - 1e-5) + 1)
        times = np.linspace(0, duration, count)
    else:
        times = np.array([0.0])
    bindings, unbound = bind(rig)
    baked = solve_rotations(rig, tracks, times, bindings, (0, -gravity, 0))
    accessors, views = g.setdefault('accessors', []), g.setdefault('bufferViews', [])
    binary.extend(b'\0' * (-len(binary) % 4))
    time_index = add_acc(accessors, views, binary, times, 'SCALAR')
    channels, samplers = [], []
    for channel in animation['channels'] if animation is not None else ():
        target = channel['target']
        if target.get('node') in baked and target['path'] == 'rotation':
            continue
        channels.append({**channel, 'sampler': len(samplers)})
        samplers.append(animation['samplers'][channel['sampler']])
    for node, rotations in baked.items():
        values = add_acc(accessors, views, binary, rotations, 'VEC4')
        channels.append({'sampler': len(samplers), 'target': {'node': node, 'path': 'rotation'}})
        samplers.append({'input': time_index, 'output': values, 'interpolation': 'LINEAR'})
        if 'matrix' in g['nodes'][node]:
            del g['nodes'][node]['matrix']
            for key, component in zip(TRS, rig.rest):
                g['nodes'][node][key] = component[node].tolist()
    animations = g.setdefault('animations', [])
    names = {a.get('name') for a in animations}
    result_name = name
    serial = 2
    while result_name in names:
        result_name = f'{name}_{serial}'
        serial += 1
    info = {'sourceClip': index, 'sourceName': animation.get('name') if animation is not None else None,
            'frameCount': len(times), 'durationSeconds': float(times[-1]), 'rotationTracks': len(baked),
            'boundGroups': len(bindings), 'unboundGroups': unbound}
    animations.append({'name': result_name, 'channels': channels, 'samplers': samplers,
                       'extras': {'legacyPhysics': info}})
    with staging_dir(Path(out).absolute().parent) as work:
        candidate = work / 'baked.glb'
        write_glb(candidate, g, binary)
        read_complete_glb(candidate, animations=[result_name])
        os.replace(candidate, out)
    print(f"烘焙 {len(baked)} 条旋转轨道，{len(times)} 帧，{times[-1]:.3f} 秒；{out}")
    return True
