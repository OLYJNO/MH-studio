#!/usr/bin/env python3
"""RE Engine `.chain`（Rise 物理链）解析 —— P3 起点。

对照 RE-Chain-Editor 的 `file_re_chain.py`（GPL，仅参考字段布局，独立实现）。

已实现：header + chainGroup 列表（组名/节点数/setting）。
用法：
  python tools/re_rise/chain.py inspect <chain.48>
"""

from __future__ import annotations

import json
import struct
import sys

from chain_tables import incomplete_message, readable_count

HEADER_SIZE = 112
GROUP_SIZE = 112
NODE_SIZE = 80
SETTING_SIZE = 168


def _u8(b, o): return b[o]
def _i8(b, o): return struct.unpack_from("<b", b, o)[0]
def _u16(b, o): return struct.unpack_from("<H", b, o)[0]
def _u32(b, o): return struct.unpack_from("<I", b, o)[0]
def _i32(b, o): return struct.unpack_from("<i", b, o)[0]
def _u64(b, o): return struct.unpack_from("<Q", b, o)[0]
def _f32(b, o): return struct.unpack_from("<f", b, o)[0]


def _utf16(b, off):
    if not off or off >= len(b):
        return ""
    end = off
    while end + 1 < len(b) and b[end:end + 2] != b"\x00\x00":
        end += 2
    return b[off:end].decode("utf-16le", errors="replace")


class Group:
    __slots__ = ("name", "node_count", "setting_id", "node_offset", "sub_group_count", "nodes", "bone_chain")


class Node:
    __slots__ = ("radius", "gravity", "wind_coef", "hash", "angle_limit", "angle_mode")


class Setting:
    __slots__ = ("id", "damping", "spring_force", "gravity", "friction", "hardness")


class Chain:
    def __init__(self, path, *, allow_partial=False):
        with open(path, "rb") as f:
            self.data = f.read()
        self.path = str(path)
        self.diagnostics = []
        self._read_header()
        self._read_groups()
        if self.diagnostics and not allow_partial:
            raise ValueError(incomplete_message(self.diagnostics))

    def _table(self, offset, count, stride, name):
        return readable_count(len(self.data), HEADER_SIZE, offset, count, stride, name, self.diagnostics)

    def _read_header(self):
        b = self.data
        if len(b) < HEADER_SIZE:
            raise ValueError(f"Rise chain 文件头截断：需要 {HEADER_SIZE} 字节，实读 {len(b)}")
        p = 0
        self.version = _u32(b, p); p += 4
        self.magic = _u32(b, p); p += 4
        if self.magic != 1851877475 or self.version != 48:
            raise ValueError(f"需要 Rise chain v48（读取版本 {self.version}，magic={self.magic:#x}）")
        self.err_flags = _u32(b, p); p += 4
        self.master_size = _u32(b, p); p += 4
        self.collision_attr_offs = _u64(b, p); p += 8
        self.model_collision_offs = _u64(b, p); p += 8
        self.extra_data_offs = _u64(b, p); p += 8
        self.group_offs = _u64(b, p); p += 8
        self.link_offs = _u64(b, p); p += 8
        if self.version >= 53:
            self.ver53_offs = _u64(b, p); p += 8
        self.settings_offs = _u64(b, p); p += 8
        self.wind_offs = _u64(b, p); p += 8
        self.group_count = _u8(b, p); p += 1
        self.settings_count = _u8(b, p); p += 1
        self.model_collision_count = _u8(b, p); p += 1
        self.wind_count = _u8(b, p); p += 1
        self.link_count = _u8(b, p); p += 1
        self.rotation_order = _u8(b, p); p += 1
        self.default_setting_idx = _u8(b, p); p += 1
        self.calculate_mode = _u8(b, p); p += 1
        self.attr_flags = _u32(b, p); p += 4
        self.parameter_flag = _u32(b, p); p += 4
        self.step_time = _f32(b, p); p += 4
        self.model_collision_search = _u8(b, p); p += 1
        self.legacy_version = _u8(b, p); p += 1
        self.collision_filters = [_u8(b, p + i) for i in range(8)]

    def _read_groups(self):
        b = self.data
        self.groups = []
        p = self.group_offs
        for _ in range(self._table(p, self.group_count, GROUP_SIZE, "组表")):
            g = Group()
            name_offs = _u64(b, p); p += 8
            g.name = _utf16(b, name_offs)
            g.node_offset = _u64(b, p); p += 8
            g.setting_id = _i32(b, p); p += 4
            g.node_count = _u8(b, p); p += 1
            p += 1   # rotationOrder
            p += 1   # autoBlendCheckNodeNo
            p += 1   # windID
            p += 4   # terminateNodeNameHash
            p += 4   # attrFlags
            p += 4   # collisionFilterFlags
            p += 12  # extraNodeLocalPos xyz
            p += 16  # tag0..3
            p += 16  # hierarchyHash0..3 (v>=48)
            p += 8   # dampingNoise0/1
            p += 4   # endRotConstMax
            p += 1   # tagCount
            p += 1   # angleLimitDirectionMode
            g.sub_group_count = _u16(b, p); p += 2
            p += 4   # colliderQualityLevel (v>=48)
            p += 4   # padding
            p += 8   # subGroupDataOffset (v>=44)
            self.groups.append(g)
        # 链节点（每组 nodeCount 个，80 字节/个）
        for i, g in enumerate(self.groups):
            g.nodes = []
            np_ = g.node_offset
            for _ in range(self._table(np_, g.node_count, NODE_SIZE, f"组 {i} 节点表")):
                n = Node()
                np_ += 16  # angleLimit quat
                n.angle_limit = _f32(b, np_)
                np_ += 16  # rad/distance/restitution/restituteStopSpeed
                n.radius = _f32(b, np_); np_ += 4
                np_ += 4   # collisionFilterFlags
                np_ += 8   # capsuleStretchRate0/1
                np_ += 4   # attrFlags
                n.hash = _u32(b, np_); np_ += 4
                n.wind_coef = _f32(b, np_); np_ += 4
                n.angle_mode = _u8(b, np_)
                np_ += 4   # angleMode/collisionShape/attachType/rotationType
                np_ += 8   # jiggleDataOffset
                n.gravity = _f32(b, np_); np_ += 4
                np_ += 4   # padding
                g.nodes.append(n)
        self._read_settings()

    def _read_settings(self):
        b = self.data
        self.settings = []
        p = self.settings_offs
        for _ in range(self._table(p, self.settings_count, SETTING_SIZE, "设置表")):
            s = Setting()
            p += 8   # colliderFilterInfoPathOffset
            p += 16  # spray 4f
            s.id = _u32(b, p); p += 4
            p += 4   # chainType/attrFlags/muzzleDirection/windID
            p += 12  # gravity xyz（下面读）
            gx = _f32(b, p - 12) if False else 0.0
            p += 12  # muzzleVelocity xyz
            s.damping = _f32(b, p); p += 4
            p += 4   # secondDamping
            p += 4   # secondDampingSpeed
            p += 20  # v>=24 五个
            s.spring_force = _f32(b, p); p += 4
            p += 8   # springLimitRate/springMaxVelocity
            p += 2   # calcType/windDelayType
            p += 2   # padding
            p += 12  # reduce*3（v48 无 v52 字段）
            s.friction = _f32(b, p); p += 4
            p += 4   # shockAbsorptionRate
            p += 4   # coefOfElasticity
            p += 4   # coefOfExternalForces
            p += 12  # 3 ratios
            p += 4   # groupDefaultAttr
            p += 4   # windEffectCoef
            p += 4   # velocityLimit
            s.hardness = _f32(b, p); p += 4
            p += 8   # v>=46 windDelaySpeed/envWindEffectCoef
            self.settings.append(s)

    def bind(self, bone_names, bone_parents):
        """把每个链组绑定到「组名骨骼 + 沿父链的 node_count 个骨骼」。

        bone_names: list[str]（mesh 骨骼名，顺序与 bone_parents 一致）
        bone_parents: list[int]（父索引，-1 为根）
        返回 {组名: [骨骼名...]}（末端在前）。
        """
        index = {n: i for i, n in enumerate(bone_names)}
        result = {}
        for g in self.groups:
            chain = []
            idx = index.get(g.name)
            while idx is not None and idx >= 0 and len(chain) < max(1, g.node_count):
                chain.append(bone_names[idx])
                idx = bone_parents[idx]
            g.bone_chain = chain
            result[g.name] = chain
        return result

    def to_extras(self):
        """导出成 glTF extras 结构（组/骨骼链/节点参数/弹簧参数）。"""
        return {
            "chainGroups": [{
                "name": g.name,
                "bones": list(getattr(g, "bone_chain", []) or []),
                "setting": g.setting_id,
                "nodes": [{"radius": round(n.radius, 4), "gravity": round(n.gravity, 4),
                           "wind": round(n.wind_coef, 4)} for n in g.nodes],
            } for g in self.groups],
            "chainSettings": [{
                "id": s.id, "damping": round(s.damping, 4),
                "springForce": round(s.spring_force, 4),
                "friction": round(s.friction, 4), "hardness": round(s.hardness, 4),
            } for s in self.settings],
        }

    def inspect(self):
        return {
            "file": self.path,
            "version": self.version,
            "magic": "chan" if self.magic == 1851877475 else hex(self.magic),
            "groups": self.group_count,
            "settings": self.settings_count,
            "readGroups": len(self.groups),
            "readSettings": len(self.settings),
            "readNodes": sum(len(group.nodes) for group in self.groups),
            "complete": not self.diagnostics,
            "diagnostics": self.diagnostics,
            "links": self.link_count,
            "wind": self.wind_count,
            "groupList": [{
                "name": g.name, "nodeCount": g.node_count, "setting": g.setting_id,
                "nodes": [{"radius": round(n.radius, 3), "gravity": round(n.gravity, 3)} for n in g.nodes],
            } for g in self.groups],
            "settingList": [{"id": s.id, "damping": round(s.damping, 3),
                             "springForce": round(s.spring_force, 3),
                             "friction": round(s.friction, 3), "hardness": round(s.hardness, 3)}
                            for s in self.settings],
        }


def main():
    if len(sys.argv) < 3:
        print(__doc__)
        return 1
    try:
        c = Chain(sys.argv[2], allow_partial=True)
    except (OSError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    info = c.inspect()
    if "--json" in sys.argv:
        print(json.dumps(info, ensure_ascii=False, indent=2))
        return 0 if info["complete"] else 1
    print(f"file    : {info['file']}")
    print(f"version : {info['version']}  magic={info['magic']}  groups={info['groups']} links={info['links']} settings={info['settings']} wind={info['wind']}")
    for g in info["groupList"]:
        print(f"  group {g['name']!r} nodes={g['nodeCount']} setting={g['setting']}")
    if c.diagnostics:
        print(incomplete_message(c.diagnostics), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
