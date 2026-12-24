"""Read MHW `.mrl3` material parameters (the game's own render config).

为什么需要它
-----------
同一个 `.mod3` 里的材质，游戏是靠 `.mrl3` 里每个材质的**属性块**决定外观的：
`fBaseMapFactor`（基础色乘数）、`fMetalic` / `fRoughness` / `fSpecular`、
`fTranslucency`（半透明度）、`fRefraction` / `fRefractionBlend`（折射）、
`fAlphaTestControl`（alpha test 阈值）、`fEmissiveMapFactor` + `bEmissive` 等等。

以前转换器只读了 56 字节头里的 `alpha_coef`，其余靠"看贴图猜"，于是每个模型都要
手工加 `--force-alpha ice:mask:0.02` 这种参数。这里把属性块按游戏原始的字段表
（`refdict/property_dict.json`，来自 MIT 许可的 blender-mhworld-tools-suite）解出来，
转换时就能自动按游戏配置决定材质。

结构（与参考实现 mrl3_parser.py 一致）
------------------------------------
头 0x00: magic(u32)=5001805, 3×u32, mat_count(u32), tex_count(u32),
         tex_offset(u64), mat_offset(u64)
贴图表: 每条 256+16 字节，+16 起是路径字符串
材质表: 每材质 56 字节头（alpha_coef 在 +28、alpha_flag_1 在 +30、data_offset 在 +52）
属性区: 从 data_offset 起，每条 16 字节
        type(u8) u8 u8 u8 | hash(u32) | id(u32) | unk(u32)
        type & 0xF == 2 → 贴图，槽名 = texture_dict[hash>>12]，文件 = 贴图表[id-1]
        type & 0xF == 0 → 属性块，紧接着按 property_dict[hash>>12]["fields"] 顺序读值
"""

import json
import os
import struct

from preview_inputs import record_file

DICT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "refdict")
MRL3_MAGIC = 5001805

_props = None
_texnames = None


def _dicts():
    global _props, _texnames
    props_path = os.path.join(DICT_DIR, "property_dict.json")
    textures_path = os.path.join(DICT_DIR, "texture_dict.json")
    record_file(props_path)
    record_file(textures_path)
    if _props is None:
        with open(props_path, encoding="utf-8") as f:
            _props = json.load(f)
        with open(textures_path, encoding="utf-8") as f:
            _texnames = json.load(f)
    return _props, _texnames


def clean_name(name):
    """`fTranslucency__uiUNorm` -> `fTranslucency`；`CBMhMaterialEM124Local__disclosure` -> 去尾。"""
    if "__" in name:
        return name.split("__", 1)[0]
    return name


class _Reader:
    def __init__(self, data):
        self.d = data
        self.o = 0

    def u8(self):
        v = self.d[self.o]
        self.o += 1
        return v

    def u16(self):
        v = struct.unpack_from("<H", self.d, self.o)[0]
        self.o += 2
        return v

    def u32(self):
        v = struct.unpack_from("<I", self.d, self.o)[0]
        self.o += 4
        return v

    def u64(self):
        v = struct.unpack_from("<Q", self.d, self.o)[0]
        self.o += 8
        return v

    def f32(self):
        v = struct.unpack_from("<f", self.d, self.o)[0]
        self.o += 4
        return v

    def i32(self):
        v = struct.unpack_from("<i", self.d, self.o)[0]
        self.o += 4
        return v

    def cstr(self):
        end = self.d.index(b"\x00", self.o)
        s = self.d[self.o:end].decode("utf-8", "replace")
        self.o = end + 1
        return s


_FIELD_READ = {
    "float": ("f32", 4), "uint": ("u32", 4), "int": ("i32", 4),
    "ubyte": ("u8", 1), "byte": ("u8", 1), "bbool": ("u32", 4),
}


def _read_field(r, ftype):
    """读一个字段；数组类型返回 list，标量直接返回数值。"""
    if "[" in ftype:
        base, rest = ftype.split("[", 1)
        n = int(rest.split("]", 1)[0])
        if base == "bbool":
            return [bool(r.u32() >> 30) for _ in range(n)]
        getter, _size = _FIELD_READ[base]
        return [getattr(r, getter)() for _ in range(n)]
    if ftype == "bbool":
        return bool(r.u32() >> 30)
    getter, _size = _FIELD_READ[ftype]
    return getattr(r, getter)()


def parse(mrl3_path):
    """解析 .mrl3，返回 {material_name_hash: {...}}。

    每项字段：
      shader        着色器名（属性块里第一个 CBMhMaterial*）
      alpha_coef    材质级 alpha 系数 0..1（4/255 = 0.016 这种）
      alpha_flag    [alpha_flag_1, alpha_flag_2]（原样，未解析语义）
      properties    {clean_name: 数值 或 list}
      textures      {clean_slot: 贴图文件基名（不含扩展名）}
      texture_paths 原始路径（调试用）
    """
    props, texnames = _dicts()
    record_file(mrl3_path)
    with open(mrl3_path, "rb") as f:
        data = f.read()
    r = _Reader(data)
    if r.u32() != MRL3_MAGIC:
        raise ValueError("not an mrl3: %s" % mrl3_path)
    r.u32(), r.u32(), r.u32()
    mat_count = r.u32()
    tex_count = r.u32()
    tex_offset = r.u64()
    mat_offset = r.u64()
    if ((tex_count and (tex_offset < 40 or tex_offset + 272 * tex_count > len(data)))
            or (mat_count and (mat_offset < 40 or mat_offset + 56 * mat_count > len(data)))):
        raise ValueError("MRL3 贴图或材质头表截断")

    tex_paths = []
    for i in range(tex_count):
        r.o = tex_offset + (256 + 16) * i + 16
        entry_end = r.o + 256
        stop = data.find(b"\0", r.o, entry_end)
        tex_paths.append(data[r.o:stop if stop >= 0 else entry_end].decode("utf-8", "replace"))

    headers = []
    r.o = mat_offset
    for _ in range(mat_count):
        h = {}
        h["_0"] = r.u32()
        h["name_hash"] = r.u32()
        h["shader_hash"] = r.u32()
        r.u32()                       # skin_id
        r.u32()                       # mat_size
        h["_1"] = r.u16()
        h["data_size"] = r.u8()
        r.u8()
        h["alpha_coef"] = r.u8() / 255.0
        r.u8()
        h["alpha_flag"] = [r.u8(), r.u8()]
        for _k in range(4):
            r.u8()
        r.u64(), r.u64()
        h["data_offset"] = r.u32()
        r.u32()
        headers.append(h)

    starts = sorted({h["data_offset"] for h in headers if 40 <= h["data_offset"] < len(data)})
    limits = dict(zip(starts, starts[1:] + [len(data)]))
    out = {}
    for h in headers:
        # 第一遍：16 字节一条，只收贴图和属性块 hash（游标按条目自然前进）
        r.o = h["data_offset"]
        count = h["data_size"] // 2
        limit = limits.get(r.o, r.o)
        if r.o not in limits:
            entries_status = "missing"
        else:
            entries_status = "complete" if r.o + count * 16 <= limit and h["data_size"] % 2 == 0 else "truncated"
        blocks = []
        tex = {}
        raw_tex = {}
        for _ in range(count):
            if r.o + 16 > limit:
                break
            rtype = r.u8()
            r.u8(), r.u8(), r.u8()
            rhash = r.u32()
            rid = r.u32()
            r.u32()                    # unkn
            kind = rtype & 0xF
            key = rhash >> 12
            if kind == 2:
                slot = texnames.get(str(key), "tex_%d" % key)
                if 0 < rid <= len(tex_paths):
                    p = tex_paths[rid - 1].replace("\\", "/")
                    base = os.path.splitext(os.path.basename(p))[0]
                    tex[clean_name(slot)] = base
                    raw_tex[slot] = p
            elif kind == 0:
                blocks.append(key)

        # 第二遍：属性值紧跟在**整张条目表之后**，按块出现顺序连续存放
        prop = {}
        shader = ""
        properties_status = "complete" if entries_status == "complete" and blocks else "missing"
        for key in blocks if entries_status == "complete" else ():
            block = props.get(str(key))
            if not block:
                properties_status = "unknown_layout"
                break
            name = block.get("name", "")
            if name.startswith("CBMhMaterial") and not shader:
                shader = clean_name(name)
            for fname, ftype in (block.get("fields") or {}).items():
                try:
                    value = _read_field(r, ftype)
                    if r.o > limit:
                        raise struct.error("property exceeds material block")
                    prop[clean_name(fname)] = value
                except (IndexError, struct.error):
                    properties_status = "truncated"
                    break
                except (ValueError, KeyError, TypeError):
                    properties_status = "unknown_layout"
                    break
            if properties_status != "complete":
                break
        out[h["name_hash"] & 0xFFFFFFFF] = {
            "shader": shader,
            "alpha_coef": h["alpha_coef"],
            "alpha_flag": h["alpha_flag"],
            "properties": prop,
            "textures": tex,
            "texture_paths": raw_tex,
            "entries_status": entries_status,
            "properties_status": properties_status,
        }
    return out


def _scalar(v, default=None):
    if isinstance(v, list):
        return v[0] if v else default
    return v if v is not None else default


def master_defaults(start_dir):
    """读 `chunk/Master_MtList.mrl3`，返回 {shader 名: render_params}。

    这个文件是游戏的**材质模板表**：每种 CBMhMaterial* 各有一条默认实例（贴图全是
    `null_*` 占位），所以它的参数就是该着色器的默认值。模型自己的 mrl3 万一缺块
    （或字段表对不上被标 suspect）时，可以退回这里，而不是瞎猜。
    """
    d = os.path.abspath(start_dir)
    for _ in range(8):
        cand = os.path.join(d, "Master_MtList.mrl3")
        if record_file(cand):
            out = {}
            try:
                for info in parse(cand).values():
                    rp = render_params(info)
                    if rp["shader"] and not rp["suspect"]:
                        out.setdefault(rp["shader"], rp)
            except Exception:
                out = {}
            return out
        parent = os.path.dirname(d)
        if parent == d:
            break
        d = parent
    return {}


def render_params(info):
    """把属性块里与 glTF 材质相关的字段抽成扁平结构（缺省值按游戏默认）。

    字段含义按 MHW 的 CBMhMaterial* 参数命名推断，能对上实测的地方都写在注释里。

    ⚠️ 字段表（property_dict）是社区整理的全量字典，个别版本/变体的块顺序可能
    对不上，一旦错位后面全是垃圾浮点。所以这里做**量纲校验**：uiUNorm 字段必须
    落在 0~1，超出就标 `suspect`，调用方据此退回贴图启发式，而不是把 140 这种
    数字当金属度写进 glTF。
    """
    p = info.get("properties") or {}
    base = p.get("fBaseMapFactor") or [1.0, 1.0, 1.0, 1.0]
    emis = p.get("fEmissiveMapFactor") or [0.0, 0.0, 0.0]

    def unit(key, default):
        v = _scalar(p.get(key), default)
        try:
            v = float(v)
        except (TypeError, ValueError):
            return default, False
        return v, (-0.001 <= v <= 1.001)

    metallic, ok_m = unit("fMetalic", 1.0)
    roughness, ok_r = unit("fRoughness", 1.0)
    specular, ok_s = unit("fSpecular", 1.0)
    translucency, ok_t = unit("fTranslucency", 0.0)
    refraction, ok_rf = unit("fRefraction", 0.0)
    alpha_test, ok_a = unit("fAlphaTestControl", 0.0)
    ok_base = all(-0.001 <= float(x) <= 4.0 for x in base[:4])
    entries_status = info.get("entries_status", "complete")
    properties_status = info.get("properties_status", "complete")
    suspect = (entries_status != "complete" or properties_status != "complete"
               or not (ok_m and ok_r and ok_s and ok_t and ok_rf and ok_a and ok_base))

    return {
        "base_color": [round(float(x), 4) for x in base[:4]],
        "emissive": [round(float(x), 4) for x in emis[:3]] if p.get("bEmissive") else [0.0, 0.0, 0.0],
        "metallic": metallic,
        "roughness": roughness,
        "specular": specular,
        "translucency": translucency,
        "refraction": refraction,
        "refraction_blend": _scalar(p.get("fRefractionBlend"), 0.0),
        "refract_blend": _scalar(p.get("fRefractBlend"), 0.0),
        "alpha_test": alpha_test,
        "film_blend": _scalar(p.get("fFilmBlend"), 0.0),
        "subsurface_blend": _scalar(p.get("fSubSurfaceBlend"), 0.0),
        "blend_mat_factor": [round(float(x), 3) for x in (p.get("fBlendMatFactor") or [0, 0, 0, 0])],
        "back_face_shading": bool(_scalar(p.get("bBackFaceShading"), False)),
        "shader": info.get("shader", ""),
        "alpha_coef": info.get("alpha_coef"),
        "alpha_flag": info.get("alpha_flag"),
        "entries_status": entries_status,
        "properties_status": properties_status,
        "suspect": suspect,     # True = 字段错位，别信这些数字
    }


if __name__ == "__main__":
    import sys
    info = parse(sys.argv[1])
    for h, m in info.items():
        rp = render_params(m)
        print("0x%08x %-28s coef=%.3f flag=%s" % (h, rp["shader"], rp["alpha_coef"], rp["alpha_flag"]))
        print("   ", {k: v for k, v in rp.items() if k not in ("shader", "alpha_coef", "alpha_flag")})
        print("   tex", m["textures"])
