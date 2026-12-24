"""Verlet 物理链（完整版）：粒子 + 段长约束 + 重力 + 阻尼。

用于 Rise 的 chain 与 MHW 的 ctc：
  每段骨骼 = 一个粒子；段长 = 约束；重力 + 惯性 + 阻尼 = 运动。
  输出每段的旋转（从段方向算出）→ glb 动画。

用法（库）：
  from verlet import VerletChain
  ch = VerletChain(n=6, seg_len=0.3, damping=0.9, gravity=(0,-9.8,0))
  ch.step(dt, root=(0,0,0))
  rots = ch.rotations()   # [(angle_x, axis), ...]
"""

import math


def _add(a, b): return (a[0] + b[0], a[1] + b[1], a[2] + b[2])
def _sub(a, b): return (a[0] - b[0], a[1] - b[1], a[2] - b[2])
def _mul(a, s): return (a[0] * s, a[1] * s, a[2] * s)
def _len(a): return math.sqrt(a[0] ** 2 + a[1] ** 2 + a[2] ** 2)
def _norm(a):
    l = _len(a)
    return (a[0] / l, a[1] / l, a[2] / l) if l > 1e-9 else (0.0, 1.0, 0.0)


class VerletChain:
    def __init__(self, n, seg_len=0.3, damping=0.9, gravity=(0.0, -9.8, 0.0),
                 stiffness=1.0, iterations=4):
        self.n = n
        self.seg_len = seg_len
        self.damping = damping
        self.gravity = gravity
        self.stiffness = stiffness
        self.iterations = iterations
        # 粒子位置（初始竖直下垂）
        self.pos = [(0.0, -seg_len * i, 0.0) for i in range(n)]
        self.prev = list(self.pos)
        self.root = (0.0, 0.0, 0.0)
        self.axis_hist = []  # 每段最近一次的方向（用于旋转）

    def step(self, dt, root=(0.0, 0.0, 0.0)):
        self.root = root
        # 1) verlet 积分（惯性 + 重力）
        new_pos = []
        for i in range(self.n):
            if i == 0:
                new_pos.append(root)
                continue
            p = self.pos[i]
            v = _sub(p, self.prev[i])
            v = _mul(v, self.damping)
            acc = _mul(self.gravity, dt * dt)
            np_ = _add(_add(p, v), acc)
            new_pos.append(np_)
        # 2) 约束求解（段长）
        for _ in range(self.iterations):
            for i in range(1, self.n):
                a = new_pos[i - 1]
                b = new_pos[i]
                d = _sub(b, a)
                l = _len(d)
                if l < 1e-9:
                    continue
                diff = (l - self.seg_len) * 0.5 * self.stiffness
                d = _norm(d)
                new_pos[i - 1] = _add(a, _mul(d, diff))
                new_pos[i] = _sub(b, _mul(d, diff))
        # 3) 保存历史 + 更新
        self.prev = list(self.pos)
        self.pos = new_pos

    def rotations(self):
        """每段相对上一段的旋转角（绕 X 轴，简化）。"""
        out = []
        rest_dir = (0.0, -1.0, 0.0)
        prev_dir = rest_dir
        for i in range(1, self.n):
            d = _norm(_sub(self.pos[i], self.pos[i - 1]))
            # 与竖直（向下）方向的夹角：下垂=0
            dot = max(-1.0, min(1.0, -d[1]))
            ang = math.acos(dot)
            # 方向：向 +X 弯为正
            side = d[0]
            if side < 0:
                ang = -ang
            out.append((i, ang))
            prev_dir = d
        return out


class PosedVerletChain:
    """World-space points whose first point stays attached to the source pose."""

    def __init__(self, points, damping, gravity, spring):
        import numpy as np

        self.pos = np.array(points, dtype=np.float64)
        self.prev = self.pos.copy()
        self.damping = damping
        self.gravity = np.asarray(gravity, dtype=np.float64)
        self.spring = spring

    def step(self, dt, guide):
        import numpy as np

        edges = np.diff(guide, axis=0)
        lengths = np.linalg.norm(edges, axis=1)
        direction = edges / np.maximum(lengths[:, None], 1e-9)
        current = np.diff(self.pos, axis=0)
        current /= np.maximum(np.linalg.norm(current, axis=1)[:, None], 1e-9)
        # The guide is the equilibrium pose. Gravity acts on the extra bend.
        gravity = (direction * (direction @ self.gravity)[:, None]
                   - current * (current @ self.gravity)[:, None])
        force = self.spring * (guide[1:] - self.pos[1:]) + gravity
        positions = self.pos.copy()
        positions[0] = guide[0]
        positions[1:] += (self.pos[1:] - self.prev[1:]) * self.damping ** (dt * 30) + force * dt ** 2
        for _ in range(6):
            for i, length in enumerate(lengths, 1):
                delta = positions[i] - positions[i - 1]
                distance = np.linalg.norm(delta)
                if distance <= 1e-9:
                    positions[i] = positions[i - 1] + edges[i - 1]
                    continue
                correction = delta * (1 - length / distance)
                if i == 1:
                    positions[i] -= correction
                else:
                    positions[i - 1] += correction * 0.5
                    positions[i] -= correction * 0.5
        self.prev, self.pos = self.pos, positions


if __name__ == "__main__":
    ch = VerletChain(6, seg_len=0.3, damping=0.9)
    for k in range(60):
        ch.step(1 / 60, root=(0.0, 0.0, 0.0))
    print("rotations", [(i, round(a, 3)) for i, a in ch.rotations()])
