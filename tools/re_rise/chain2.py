"""RE Engine `.chain2`（MH Wilds 物理链）解析器。

对照 RE-Chain-Editor 的 `modules/file_re_chain2.py`（作者 NSA Cloud，GPL；
这里仅按字段布局独立实现，不复制代码）。

检查的完整设置表布局为 Wilds v12–15。v4 / v9 保留无设置表的基本读取。

结构：
  Header（version>=12 时 128 字节）
    version u32, magic u32(846096483='chn2'), errFlags u32, masterSize u32,
    collisionAttrAssetOffset u64, chainModelCollisionOffset u64,
    extraDataOffset u64, chainGroupOffset u64, chainLinkOffset u64,
    chainFreeLinkOffset u64, chainSettingsOffset u64, chainWindSettingsOffset u64,
    chainGroupCount u8, chainSettingsCount u8, chainModelCollisionCount u8,
    chainWindSettingsCount u8, chainLinkCount u8, rotationOrder u8,
    defaultSettingIdx u8, calculateMode u8, chainAttrFlags u32,
    parameterFlag u32, calculateStepTime f32,
    modelCollisionSearch u8, taperedCollideMethod u8, freeLinkCount u8,
    freeLinkJoint u8, collisionFilterHit0..7 (8×u8),
    [version>=12] wilds_unkn0 u16, highFPSCalculateMode u16,
                  wilds_unkn1 u8, wilds_unkn2 u8, padding0 u16,
                  padding1 u32, padding2 u32
  Chain2Group（104 字节）
    nodeOffset u64, settingID i32, nodeCount u8, rotationOrder u8,
    autoBlendCheckNodeNo u8, windID i8, tag0..3 i32×4, hierarchyHash0..3 i32×4,
    dampingNoise0 f32, dampingNoise1 f32, endRotConstMax f32,
    tagCount u8, angleLimitDirectionMode u8, subGroupCount u16,
    colliderQualityLevel u32, attrFlags i32, clspFlags0 i32, clspFlags1 i32,
    subGroupDataOffset u64, terminateNodeNameHash u32, interpCount u32,
    nodeInterpolationMode u32, padding u32
  Chain2Node（96 字节 + 对齐 16）
    angleLimitDirectionXYZW f32×4, angleLimitRad f32, angleLimitDistance f32,
    angleLimitRestitution f32, angleLimitRestituteStopSpeed f32,
    collisionRadius f32, collisionFilterFlags i32,
    capsuleStretchRate0/1 f32, attrFlags u32, constraintJntNameHash u32,
    windCoef f32, angleMode u8, collisionShape u8, attachType u8, rotationType u8,
    jiggleDataOffset u64, gravityCoef f32, jointHash u32, basePos f32×3,
    padding u32

用法：
  python chain2.py inspect <file.chain2.14> [--json]
  python chain2.py dump <file.chain2.14> <out.json>
"""
import json
from pathlib import Path
import struct
import sys

from chain_tables import incomplete_message, readable_count

CHAIN2_MAGIC = 846096483
VERSION_MHWILDS = 12
HEADER_SIZE_WILDS = 128
GROUP_SIZE = 104
NODE_SIZE = 96


def _u8(b, o): return b[o]
def _i8(b, o): return struct.unpack_from("<b", b, o)[0]
def _u16(b, o): return struct.unpack_from("<H", b, o)[0]
def _u32(b, o): return struct.unpack_from("<I", b, o)[0]
def _i32(b, o): return struct.unpack_from("<i", b, o)[0]
def _u64(b, o): return struct.unpack_from("<Q", b, o)[0]
def _f32(b, o): return struct.unpack_from("<f", b, o)[0]


def _utf16le_z(b, o):
    """读 UTF-16LE、NUL 结尾的字符串（RE 的 read_unicode_string 语义）。

    用于 chainSettings.colliderFilterInfoPath：记录里存的是 u64 偏移，
    指向文件里一段（不成对的）UTF-16 字符串，例如
    "System/Collision/Filter/Character/Character_Chain.cfil"。
    """
    if not o or o + 2 > len(b):
        return ""
    end = o
    while end + 2 <= len(b) and b[end:end + 2] != b"\x00\x00":
        end += 2
    return b[o:end].decode("utf-16-le", "replace")


def pad16(n):
    return (n + 15) // 16 * 16


class Chain2:
    def __init__(self, path, *, allow_partial=False):
        self.data = Path(path).read_bytes()
        self.path = str(path)
        self.diagnostics = []
        self._read_header()
        if not allow_partial:
            self._read_tables()
            if self.diagnostics:
                raise ValueError(incomplete_message(self.diagnostics))

    def _read_tables(self):
        self.read_model_collisions()
        self.read_settings()
        return self.read_groups()

    def _table(self, offset, count, stride, label):
        return readable_count(len(self.data), self.header_end, offset, count, stride, label, self.diagnostics)

    def _read_header(self):
        b = self.data
        if len(b) < 112:
            raise ValueError(f"chain2 文件头截断：至少需要 112 字节，实读 {len(b)}")
        self.version = _u32(b, 0)
        self.magic = _u32(b, 4)
        if self.magic != CHAIN2_MAGIC:
            raise ValueError("不是 chain2 文件（magic=%#x）" % self.magic)
        if self.version not in (4, 9, 12, 13, 14, 15):
            raise ValueError(f"未支持的 chain2 版本 {self.version}")
        if self.version >= VERSION_MHWILDS and len(b) < HEADER_SIZE_WILDS:
            raise ValueError(f"chain2 文件头截断：需要 {HEADER_SIZE_WILDS} 字节，实读 {len(b)}")
        self.err_flags = _u32(b, 8)
        self.master_size = _u32(b, 12)
        o = 16
        self.collision_attr_asset_offset = _u64(b, o); o += 8
        self.chain_model_collision_offset = _u64(b, o); o += 8
        self.extra_data_offset = _u64(b, o); o += 8
        self.chain_group_offset = _u64(b, o); o += 8
        self.chain_link_offset = _u64(b, o); o += 8
        self.chain_free_link_offset = _u64(b, o); o += 8
        self.chain_settings_offset = _u64(b, o); o += 8
        self.chain_wind_settings_offset = _u64(b, o); o += 8
        self.chain_group_count = _u8(b, o); o += 1
        self.chain_settings_count = _u8(b, o); o += 1
        self.chain_model_collision_count = _u8(b, o); o += 1
        self.chain_wind_settings_count = _u8(b, o); o += 1
        self.chain_link_count = _u8(b, o); o += 1
        self.rotation_order = _u8(b, o); o += 1
        self.default_setting_idx = _u8(b, o); o += 1
        self.calculate_mode = _u8(b, o); o += 1
        self.chain_attr_flags = _u32(b, o); o += 4
        self.parameter_flag = _u32(b, o); o += 4
        self.calculate_step_time = _f32(b, o); o += 4
        self.model_collision_search = _u8(b, o); o += 1
        self.tapered_collide_method = _u8(b, o); o += 1
        self.free_link_count = _u8(b, o); o += 1
        self.free_link_joint = _u8(b, o); o += 1
        self.collision_filter_hit = [_u8(b, o + i) for i in range(8)]
        o += 8
        if self.version >= VERSION_MHWILDS:
            self.wilds_unkn0 = _u16(b, o); o += 2
            self.high_fps_calculate_mode = _u16(b, o); o += 2
            self.wilds_unkn1 = _u8(b, o); o += 1
            self.wilds_unkn2 = _u8(b, o); o += 1
            self.padding0 = _u16(b, o); o += 2
            self.padding1 = _u32(b, o); o += 4
            self.padding2 = _u32(b, o); o += 4
        self.header_end = o

    def read_model_collisions(self):
        """解析 chainModelCollision（身体碰撞体）。

        这是「鳍/毛穿过身体」的解法：chain2 里有一个 model-level 碰撞体，
        位置挂在某根骨骼上，带 radius / endRadius（胶囊两端）。
        之前完全没解析，所以工坊里没有任何身体碰撞。

        布局（RE-Chain-Editor Chain2CollisionData.read，COLLISION_SIZE=80）：
          +0   u64 subDataOffset
          +8   f32 x3 pos        ← 中心
          +20  f32 x3 pairPos    ← 胶囊另一端
          +32  f32 x4 rotOffset
          +48  u32 rotationOrder
          +52  u32 jointNameHash
          +56  u32 pairJointNameHash
          +60  f32 radius
          +64  f32 endRadius
          +68  f32 lerp
          +72  u8  chainCollisionShape
          +73  u8  div
          +74  u8  subDataCount
          +76  i32 collisionFilterFlags
        """
        if hasattr(self, "model_collisions"):
            return self.model_collisions
        b = self.data
        out = []
        off = getattr(self, "chain_model_collision_offset", 0)
        cnt = getattr(self, "chain_model_collision_count", 0)
        for i in range(self._table(off, cnt, 80, "碰撞表")):
            q = off + i * 80
            out.append({
                "pos": [round(_f32(b, q + 8 + 4 * k), 4) for k in range(3)],
                "pairPos": [round(_f32(b, q + 20 + 4 * k), 4) for k in range(3)],
                "rotOffset": [round(_f32(b, q + 32 + 4 * k), 4) for k in range(4)],
                "rotationOrder": _u32(b, q + 48),
                "jointNameHash": _u32(b, q + 52),
                "pairJointNameHash": _u32(b, q + 56),
                "radius": round(_f32(b, q + 60), 4),
                "endRadius": round(_f32(b, q + 64), 4),
                "lerp": round(_f32(b, q + 68), 4),
                "shape": _u8(b, q + 72),
                "div": _u8(b, q + 73),
                "subDataCount": _u8(b, q + 74),
                "collisionFilterFlags": _i32(b, q + 76),
            })
        self.model_collisions = out
        return out

    def read_settings(self):
        """解析全部 chainSettings（真实物理参数）。

        **仅适用于 Wilds（version 12~15）**：下面所有偏移/步长都按 184 字节/条。

        **布局（实测确定）**：多条记录的固定部分连续排列，每条 184 字节，
        subData 块统一堆在尾部。

        证据：
          settings 区 = 128 ~ 1840，7 条
          7 * 184 = 1288，128 + 1288 = **1416**
          而第 0 条自己记录的 subDataOffset 恰好是 **1416** —— 完全吻合
          按 184 步进时 7 条 damping = [0.12, 0.3, 0.25, 0.01, 0.15, 0.15, 0.01]
          全部落在合理区；按 176 步进只有 1/7 合理。

        184 = 176（+0~+175 的字段）+ 4（+176 motionForceCalcType）+ 4（+180 padding）。
        注：早前版本把 +176~+183 当作 8 字节 padding，是因为照抄插件注释
        （它把 motionForceCalcType 标成「DR 专属」）。实际安装版 RE-Chain-Editor
        的 Chain2SettingsData.read 里该字段的版本条件是 `version >= VERSION_DR`，
        而 VERSION_DR=9、VERSION_MHWILDS=12 ~ 15 —— Wilds 的记录全都会读到它。

        字段偏移（相对每条起点）依据 RE-Chain-Editor 的 Chain2SettingsData.read：
          +0   u64 colliderFilterInfoPathOffset
          +8   u32 id
          +12  u8  settingsAttrFlags
          +13  u8  springCalcType
          +14  i8  windID
          +15  u8  windDelayType
          +16  f32 x3 gravity
          +28  f32 springMaxVelocity
          +32  f32 damping
          +36  f32 secondDamping
          +40  f32 secondDampingSpeed
          +44  f32 minDamping
          +48  f32 secondMinDamping
          +52  f32 dampingPow
          +56  f32 secondDampingPow
          +60  f32 collideMaxVelocity
          +64  f32 springForce
          +68  f32 springLimitRate
          +72  f32 reduceSelfDistanceRate
          +76  f32 secondReduceDistanceRate
          +80  f32 secondReduceDistanceSpeed
          +84  f32 friction
          +88  f32 shockAbsorptionRate
          +92  f32 coefOfElasticity
          +96  f32 coefOfExternalForces
          +100 f32 stretchInteractionRatio
          +104 f32 angleLimitInteractionRatio
          +108 f32 motionForce
          +112 u32 groupDefaultAttr
          +116 f32 windEffectCoef
          +120 f32 velocityLimit
          +124 f32 hardness
          +128 f32 windDelaySpeed
          +132 f32 envWindEffectCoef
          +136 u32 subDataCount
          +140 f32 x4 unknQuaternion  （语义待定：插件注释「Quaternion Maybe」，
                                        实测恒为 (0,0,0,1)，字段名沿用插件 PropertyGroup）
          +156 f32 x3 unknPos         （语义待定：插件注释「Position Maybe」，
                                        实测恒为 (0,0,0)）
          +168 u64 subDataOffset
          +176 u32 motionForceCalcType（0=MotionForce 1=InitShapeForce；
                                        名字/枚举取自插件 PropertyGroup，但插件自己
                                        在 description 里写「might not be motion force
                                        calc type」，故语义只能算「语义待定」）
          +180 u32 padding
        """
        if hasattr(self, "chain_settings"):
            return self.chain_settings
        b = self.data
        out = []
        if self.version < VERSION_MHWILDS and self.chain_settings_count:
            self.diagnostics.append({"table": f"v{self.version} 未实现的设置表",
                                     "offset": self.chain_settings_offset, "stride": None,
                                     "declared": self.chain_settings_count, "read": 0})
            self.chain_settings = out
            return out
        STEP = 184
        F = [("gravityX", 16), ("gravityY", 20), ("gravityZ", 24),
             ("springMaxVelocity", 28), ("damping", 32), ("secondDamping", 36),
             ("secondDampingSpeed", 40), ("minDamping", 44),
             ("secondMinDamping", 48), ("dampingPow", 52),
             ("secondDampingPow", 56), ("collideMaxVelocity", 60),
             ("springForce", 64), ("springLimitRate", 68),
             ("reduceSelfDistanceRate", 72), ("secondReduceDistanceRate", 76),
             ("secondReduceDistanceSpeed", 80), ("friction", 84),
             ("shockAbsorptionRate", 88), ("coefOfElasticity", 92),
             ("coefOfExternalForces", 96), ("stretchInteractionRatio", 100),
             ("angleLimitInteractionRatio", 104), ("motionForce", 108),
             ("windEffectCoef", 116), ("velocityLimit", 120), ("hardness", 124),
             ("windDelaySpeed", 128), ("envWindEffectCoef", 132)]
        count = self._table(self.chain_settings_offset, self.chain_settings_count, STEP, "设置表")
        for i in range(count):
            p = self.chain_settings_offset + i * STEP
            _pf_off = _u64(b, p)
            d = {
                "index": i,
                "colliderFilterInfoPathOffset": _pf_off,
                # 记录里只有偏移，真正的路径字符串在文件别处（UTF-16LE）
                "colliderFilterInfoPath": _utf16le_z(b, _pf_off),
                "id": _u32(b, p + 8),
                "settingsAttrFlags": _u8(b, p + 12),
                "springCalcType": _u8(b, p + 13),
                "windID": _i8(b, p + 14),
                "windDelayType": _u8(b, p + 15),
            }
            for k, off in F:
                d[k] = round(_f32(b, p + off), 5)
            d["groupDefaultAttr"] = _u32(b, p + 112)
            d["subDataCount"] = _u32(b, p + 136)
            # +140~+167 的 7 个 float：插件 PropertyGroup 里的 unknQuaternion /
            # unknPos。语义待定（插件注释只是「Quaternion Maybe / Position Maybe」），
            # 名字与拆分方式沿用插件，不臆测成具体物理量。
            d["unknQuaternion"] = [round(_f32(b, p + 140 + 4 * k), 5) for k in range(4)]
            d["unknPos"] = [round(_f32(b, p + 156 + 4 * k), 5) for k in range(3)]
            d["subDataOffset"] = _u64(b, p + 168)
            # Wilds(version>=12) 记录同样是 184 字节：+176 是插件标为
            # motionForceCalcType 的 u32，+180 是 padding（见函数 docstring）。
            d["motionForceCalcType"] = _u32(b, p + 176)
            d["padding"] = _u32(b, p + 180)
            out.append(d)
        self.chain_settings = out
        return out


    def read_groups(self):
        """读 chainGroup 数组（104 字节/个）。"""
        if hasattr(self, "chain_groups"):
            return self.chain_groups
        b = self.data
        groups = []
        base = self.chain_group_offset
        for i in range(self._table(base, self.chain_group_count, GROUP_SIZE, "组表")):
            o = base + i * GROUP_SIZE
            g = {
                "index": i,
                "nodeOffset": _u64(b, o),
                "settingID": _i32(b, o + 8),
                "nodeCount": _u8(b, o + 12),
                "rotationOrder": _u8(b, o + 13),
                "autoBlendCheckNodeNo": _u8(b, o + 14),
                "windID": _i8(b, o + 15),
                "tag": [_i32(b, o + 16 + k * 4) for k in range(4)],
                "hierarchyHash": [_i32(b, o + 32 + k * 4) for k in range(4)],
                "dampingNoise": [_f32(b, o + 48), _f32(b, o + 52)],
                "endRotConstMax": _f32(b, o + 56),
                "tagCount": _u8(b, o + 60),
                "angleLimitDirectionMode": _u8(b, o + 61),
                "subGroupCount": _u16(b, o + 62),
                "colliderQualityLevel": _u32(b, o + 64),
                "attrFlags": _i32(b, o + 68),
                "clspFlags": [_i32(b, o + 72), _i32(b, o + 76)],
                "subGroupDataOffset": _u64(b, o + 80),
                "terminateNodeNameHash": _u32(b, o + 88),
                "interpCount": _u32(b, o + 92),
                "nodeInterpolationMode": _u32(b, o + 96),
                "padding": _u32(b, o + 100),
            }
            g["nodes"] = self.read_nodes(g["nodeOffset"], g["nodeCount"], f"组 {i} 节点表")
            groups.append(g)
        self.chain_groups = groups
        return groups

    def read_nodes(self, off, count, label="节点表"):
        """读 chainNode 数组（96 字节 + 对齐 16）。"""
        b = self.data
        nodes = []
        p = off
        for i in range(self._table(off, count, pad16(NODE_SIZE), label)):
            n = {
                "index": i,
                "angleLimitDirection": [_f32(b, p + k * 4) for k in range(4)],
                "angleLimitRad": _f32(b, p + 16),
                "angleLimitDistance": _f32(b, p + 20),
                "angleLimitRestitution": _f32(b, p + 24),
                "angleLimitRestituteStopSpeed": _f32(b, p + 28),
                "collisionRadius": _f32(b, p + 32),
                "collisionFilterFlags": _i32(b, p + 36),
                "capsuleStretchRate": [_f32(b, p + 40), _f32(b, p + 44)],
                "attrFlags": _u32(b, p + 48),
                "constraintJntNameHash": _u32(b, p + 52),
                "windCoef": _f32(b, p + 56),
                "angleMode": _u8(b, p + 60),
                "collisionShape": _u8(b, p + 61),
                "attachType": _u8(b, p + 62),
                "rotationType": _u8(b, p + 63),
                "jiggleDataOffset": _u64(b, p + 64),
                "gravityCoef": _f32(b, p + 72),
                "jointHash": _u32(b, p + 76),
                "basePos": [_f32(b, p + 80 + k * 4) for k in range(3)],
                "padding": _u32(b, p + 92),
            }
            nodes.append(n)
            p += pad16(NODE_SIZE)
        return nodes

    def summary(self):
        groups = self._read_tables()
        total_nodes = sum(g["nodeCount"] for g in groups)
        return {
            "file": self.path,
            "version": self.version,
            "headerSize": self.header_end,
            "groupCount": self.chain_group_count,
            "settingsCount": self.chain_settings_count,
            "readSettings": len(self.chain_settings),
            "collisionCount": self.chain_model_collision_count,
            "readCollisions": len(self.model_collisions),
            "readGroups": len(groups),
            "readNodes": sum(len(g["nodes"]) for g in groups),
            "complete": not self.diagnostics,
            "diagnostics": self.diagnostics,
            "windSettingsCount": self.chain_wind_settings_count,
            "linkCount": self.chain_link_count,
            "totalNodes": total_nodes,
            "rotationOrder": self.rotation_order,
            "defaultSettingIdx": self.default_setting_idx,
            "calculateMode": self.calculate_mode,
            "calculateStepTime": round(self.calculate_step_time, 4),
            "groups": [
                {
                    "index": g["index"],
                    "nodeCount": g["nodeCount"],
                    "settingID": g["settingID"],
                    "windID": g["windID"],
                    "subGroupCount": g["subGroupCount"],
                    "tag": g["tag"],
                    "hierarchyHash": g["hierarchyHash"],
                    "nodeOffset": g["nodeOffset"],
                    "nodes": [
                        {
                            "jointHash": n["jointHash"],
                            "basePos": [round(v, 4) for v in n["basePos"]],
                            "collisionRadius": round(n["collisionRadius"], 4),
                            "angleLimitRad": round(n["angleLimitRad"], 4),
                            "gravityCoef": round(n["gravityCoef"], 4),
                            "windCoef": round(n["windCoef"], 4),
                            "collisionShape": n["collisionShape"],
                            "attachType": n["attachType"],
                        }
                        for n in g["nodes"]
                    ],
                }
                for g in groups
            ],
        }


def main():
    argv = sys.argv[1:]
    if len(argv) < 2 or argv[0] not in ("inspect", "dump") or (argv[0] == "dump" and len(argv) < 3):
        print(__doc__)
        return 1
    cmd = argv[0]
    try:
        c = Chain2(argv[1], allow_partial=True)
        s = c.summary()
    except (OSError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    if cmd == "inspect":
        if "--json" in argv[2:]:
            print(json.dumps(s, ensure_ascii=False, indent=1))
            return 0 if s["complete"] else 1
        print("file      :", s["file"])
        print("version   : %d   headerSize=%d   fileSize=%d"
              % (s["version"], s["headerSize"], len(c.data)))
        print("groups    : %d   totalNodes=%d" % (s["groupCount"], s["totalNodes"]))
        print("settings  : %d   wind=%d   links=%d"
              % (s["settingsCount"], s["windSettingsCount"], s["linkCount"]))
        print("rotationOrder=%d defaultSettingIdx=%d calculateMode=%d stepTime=%.4f"
              % (s["rotationOrder"], s["defaultSettingIdx"],
                 s["calculateMode"], s["calculateStepTime"]))
        for g in s["groups"]:
            print("  group[%2d] nodes=%-3d setting=%-3d wind=%-3d subGroups=%-2d tag=%s"
                  % (g["index"], g["nodeCount"], g["settingID"], g["windID"],
                     g["subGroupCount"], g["tag"]))
            for n in g["nodes"][:6]:
                print("      node jointHash=0x%08x basePos=%s radius=%.3f angleLimit=%.2f"
                      % (n["jointHash"], n["basePos"], n["collisionRadius"],
                         n["angleLimitRad"]))
            if len(g["nodes"]) > 6:
                print("      ... (%d 个节点)" % len(g["nodes"]))
    elif s["complete"] or "--partial" in argv[3:]:
        if Path(argv[1]).resolve() == Path(argv[2]).resolve():
            print("转储输出不能覆盖物理链输入", file=sys.stderr)
            return 1
        Path(argv[2]).write_text(json.dumps(s, ensure_ascii=False, indent=1), encoding="utf-8")
        print("WROTE" if s["complete"] else "WROTE PARTIAL", argv[2],
              "| groups:", s["readGroups"], "nodes:", s["readNodes"])
    if not s["complete"]:
        print(incomplete_message(c.diagnostics), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
