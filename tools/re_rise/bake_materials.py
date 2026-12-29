"""Wilds 材质通解：纯 CPU 逐像素计算 baseColor（对所有模型通用，无需逐模型调参）。

设计原则（保证通解性）：
1. **只用 mdf2 声明的贴图槽**，按槽名（type）驱动，不依赖任何模型专属常量。
2. **所有乘法都在同一 UV 空间**（ALBD / ColL_MSK4 / ATOS / NRRO 共享同一套 UV，
   已用叠图验证 mask 精确贴合 ALBD 鳞片轮廓），因此**不会出现 UV 岛屿接缝/串色**。
3. **不乘 ATOS.B / NRRO.B 作为 AO**：这两个通道是高对比细节纹理（std≈77），
   乘进 baseColor 会把鳞片纹「印」进颜色（表现为锯齿）。屏幕空间 AO 交给渲染器。
4. **不做 Blender bake**：bake 按 UV 岛屿输出，岛屿边界/重叠会导致方块状拼接。
5. **材质变体（ALP）不需要特殊处理**：它和 Body 共用贴图但 UV 不同，
   逐像素计算时各按自己的 UV 采样，天然一致，无需任何压暗系数。

节点链（来自 Blender 节点树实测）：
  base = ALBD
       × ColorLayer_R (0.604,0.275,0.396)  mask = ColL_MSK4.R
       × ColorLayer_G (0.863,0.820,0.596)  mask = ColL_MSK4.G
       × ColorLayer_B (0.557,0.475,0.784)  mask = ColL_MSK4.B
       × ColorLayer_A (0.678,0.569,0.412)  mask = ColL_MSK4.A
  HairOver 在第二套 UV 上采样，以线性顶点色与 UV0 底色相乘
  alpha = ATOS.R（Fur 用二值遮罩 GREATER_THAN(ATOS.R, 0.5)）
  metallic = 0（MetalParam=0）
  roughness = NRRO.R

用法：
  python bake_materials.py <in.glb> <mdf.json> <tex_dir> <out.glb> [--clean]
    --clean  跳过 ColorLayer（无脏污层）
"""

import io
import json
import os
import struct
import sys
from mdf2json import hair_over_color, is_hair_card, is_volume_emit
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image
from tex import Tex
from artifact_output import same_output, write_aligned_glb
from texture_decode import decoder_identity, png_cache

_THIS = os.path.dirname(os.path.abspath(__file__))


# Blender 里各材质的 VALUE 参数（MetalParam / Emissive_Intensity / Use_R..A）。
# 这些值在 mdf2 的 props 里没有（插件按 mmtr 填的），但不同材质取值不同，属真实数据：
#   Body_100x / ALP  -> MetalParam 0.0
#   Fin / Fur / shellfur / PB -> MetalParam 1.0（=> metallic 0.5）
_PARAMS_JSON = os.path.join(_THIS, "material_params.json")
try:
    MATERIAL_PARAMS = json.load(open(_PARAMS_JSON, encoding="utf-8"))
except Exception:
    MATERIAL_PARAMS = {}

# ---- 壳毛 .sfur 支持 ----
# 壳毛材质（*_shellfur_*）没有 BaseDielectricMap，它们在 .sfur 里声明自己的
# FM 贴图（实测 ch90_082 全是 512x512，与主材质 ALBD 的 1024x2048 不同）。
# 这里建一张「材质名 -> FM 贴图路径」的表，供 baseColor 兜底时优先使用。
_SFUR_TEX = {}
SFUR_CACHE_ROOT = Path(tempfile.gettempdir()) / "MH-studio-sfur-cache"


def _load_sfur(model_dir, tex_root):
    """登记壳毛自有贴图。

    两条路，先易后难：
      1. 直接扫 tex_root 里的 *_FM.png —— 壳毛贴图命名规律是
         <前缀>_shellfur_<编号>_FM.png，解包时已经转成 png
      2. 如果给了 model_dir 且有 .sfur 文件，按其声明的资源名精确匹配
    """
    import glob

    # 路径 1：扫 tex_root（含 PartsBreak 等子目录）下的壳毛贴图。
    #   Body 侧命名 <前缀>_shellfur_<编号>_FM.png
    #   PB 侧命名   <前缀>_PB_shellfur_<编号>.png（没有 _FM 后缀，在 PartsBreak/ 下）
    for p in glob.glob(os.path.join(tex_root, "**", "*.png"), recursive=True):
        stem = os.path.basename(p)[:-len(".png")]
        if stem.endswith("_FM"):
            stem = stem[: -len("_FM")]
        if "shellfur" not in stem.lower():
            continue
        # 材质名可能带 Body_ 前缀（ch90_082_0000_Body_shellfur_1002）
        for cand in (stem, stem.replace("_shellfur_", "_Body_shellfur_")):
            _SFUR_TEX.setdefault(cand, p)

    # 路径 2：解析 .sfur（如果有模型目录）
    if not model_dir or not os.path.isdir(model_dir):
        return
    try:
        # sfur.py 与 bake_materials 同在 tools/re_rise；源码运行和打包后都在此。
        sys.path.insert(0, _THIS)
        from sfur import parse as _parse_sfur
    except Exception:
        return
    for sp in glob.glob(os.path.join(model_dir, "*.sfur.*")):
        try:
            r = _parse_sfur(sp)
        except Exception:
            continue
        for e in r.get("entries", []):
            name, res = e.get("name") or "", e.get("resource") or ""
            if not name or not res:
                continue
            if name in _SFUR_TEX:
                continue
            stem = os.path.basename(res).rsplit(".", 1)[0]
            cands = []
            for sub in ("", "PartsBreak"):
                d = os.path.join(tex_root, sub) if sub else tex_root
                cands += [os.path.join(d, stem + ".dds"), os.path.join(d, stem + ".png")]
            for c in cands:
                if os.path.exists(c):
                    _SFUR_TEX[name] = c
                    break
            else:
                tp = None
                for sub in ("", "PartsBreak"):
                    d = os.path.join(tex_root, sub) if sub else tex_root
                    hits = glob.glob(os.path.join(d, stem + ".tex.*"))
                    if hits:
                        tp = hits[0]
                        break
                if tp:
                    png = _decode_tex_to_png(tp)
                    if png:
                        _SFUR_TEX[name] = png


def _decode_tex_to_png(tex_path):
    """用 tex.py 把 .tex 解成 PNG（放临时目录），返回 png 路径或 None。"""
    try:
        data = Path(tex_path).read_bytes()

        def render(candidate):
            decoded = Tex(tex_path, data=data).decode()
            if not decoded:
                raise ValueError("TEX 格式没有可用解码器")
            w, h, pixels = decoded
            Image.frombytes("RGBA", (w, h), pixels).save(candidate)

        return png_cache(tex_path, data, SFUR_CACHE_ROOT, render, identity=decoder_identity(),
                         stem=Path(tex_path).name.split(".tex")[0])
    except (OSError, ValueError) as exc:
        print(f"  ! 壳毛纹理 {tex_path} 解码失败：{exc}")
        return None


def sfur_texture_for(mat_name):
    """壳毛材质对应的自有贴图路径；没有则 None。"""
    if not mat_name:
        return None
    v = _SFUR_TEX.get(mat_name)
    if not v:
        return None
    return v if os.path.exists(v) else None


# 四层 ColorLayer 的颜色（Blender 节点树实测值，全模型通用）
# 备注：这组值已被 chunk 原数据验证 —— ch90/082 的 common_mmi.user.3 里
# ColorLayer_R/G/B/A（cConditionInfo 5dabda52 那一组，即默认条件）为
#   R [0.6039,0.2745,0.3961]  G [0.8627,0.8196,0.5961]
#   B [0.5569,0.4745,0.7843]  A [0.6784,0.5686,0.4118]
# 与下表误差 < 0.002。如果模型有特殊条件配色，用 --user-params 传入覆盖值。
LAYERS = [
    (0, (0.604, 0.275, 0.396)),   # R
    (1, (0.863, 0.820, 0.596)),   # G
    (2, (0.557, 0.475, 0.784)),   # B
    (3, (0.678, 0.569, 0.412)),   # A
]

# baseColor 的亮度增益（经验值，来自与 Blender 的逐模型对比，不逐模型调参）。
# 分档看 ALBD 转线性后的整图均值；eye 不看均值、单独处理。
BRIGHTNESS_GAIN = {
    "eye": 1.20,    # 眼球：ALBD 极暗，亮部靠金属反射
    "dark": 1.45,   # ALBD 线性均值 < BRIGHTNESS_DARK_MEAN（ch90 装备极暗档）
    "mid": 1.12,    # ALBD 线性均值 < BRIGHTNESS_MID_MEAN
    "base": 0.74,   # 中等亮度 ALBD，实测比 Blender 略亮 -> 轻压
}
BRIGHTNESS_DARK_MEAN = 0.05
BRIGHTNESS_MID_MEAN = 0.12

# metallic 系数（原始公式与视觉补偿拆开，见主循环里的来源说明）：
#   METAL_PLUGIN_SCALE         = 0.5  ← Blender 插件的做法：clamp(MetalParam*0.5)
#   METAL_NON_EYE_COMPENSATION = 0.4  ← 非 eye 材质的视觉补偿（合计 0.5*0.4=0.2，
#                                      避免 Fin 高光过强）；eye 不乘这一项
METAL_PLUGIN_SCALE = 0.5
METAL_NON_EYE_COMPENSATION = 0.4

# chunk 原数据里的材质参数覆盖（.user.3 的 RSZ 解析结果）
# 由解包流程从游戏数据提取：{材质名: {参数名: 值}}
# 目前用到的键：ColorLayer_R/G/B/A（[r,g,b,a]）、Emissive_Intensity、Emissive_Power
USER_PARAMS = {}
for _i, _a in enumerate(sys.argv):
    if _a == "--user-params" and _i + 1 < len(sys.argv):
        try:
            USER_PARAMS = json.load(open(sys.argv[_i + 1], encoding="utf-8"))
            print("[bake] user params: %d 个材质 <- %s"
                  % (len(USER_PARAMS), sys.argv[_i + 1]), flush=True)
        except Exception as e:
            print("[bake] 读 --user-params 失败:", e, flush=True)

# ColorLayer 的配色方案
#   color : 上面的 LAYERS（ch90/082 泡狐的四层彩色，chunk 原数据验证过）
#   gray  : 中灰 0.502 —— ch90/001、005、008 的 Blender 节点实测值
#           （它们的 mdf 里 ColorLayer_MaskMap 多是 NullBlack，
#            但 008 的 body_1001/1002 有真实的 ColL_MSK4（B/A 通道 45~48% 非零），
#            此时若用 082 的彩色会被染成 082 的配色，必须用中灰）
# 默认 auto：有 --user-params 且该材质有 ColorLayer_* 就用它，否则用 color（082 那套）
# 需要显式指定时用 --layers gray 或 --layers color
LAYER_MODE = "auto"
for _i, _a in enumerate(sys.argv):
    if _a == "--layers" and _i + 1 < len(sys.argv):
        LAYER_MODE = sys.argv[_i + 1].lower()

GRAY_LAYERS = [
    (0, (0.502, 0.502, 0.502)),
    (1, (0.502, 0.502, 0.502)),
    (2, (0.502, 0.502, 0.502)),
    (3, (0.502, 0.502, 0.502)),
]
ACTIVE_LAYERS = GRAY_LAYERS if LAYER_MODE == "gray" else LAYERS
print("[bake] ColorLayer 模式: %s" % LAYER_MODE, flush=True)


def read_glb(p):
    d = open(p, "rb").read()
    ln = struct.unpack_from("<I", d, 12)[0]
    return json.loads(d[20:20 + ln]), bytearray(d[20 + ln + 8:])


# ---------------------------------------------------------------- 色彩空间
# 这是 Wilds 材质最关键的一点（Blender 里实测的 colorspace）：
#   BaseDielectricMap (ALBD)  -> sRGB      （颜色贴图）
#   HairOverMap               -> sRGB
#   ColL_MSK4 (ColorLayerMask)-> Non-Color（遮罩数据，raw/255 即线性）
#   ATOS / NRRO / EMI / detail_MSK4 -> Non-Color
# 节点乘法发生在**线性空间**，所以必须：
#   ALBD 先 sRGB->线性，mask 直接用 raw/255，算完再 线性->sRGB 输出。
# 若把 mask 也当 sRGB 解码（或把 ALBD 当线性），染色强度会错得很离谱。
def srgb_to_linear(c):
    x = np.clip(np.asarray(c, dtype=np.float32) / 255.0, 0.0, 1.0)
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(x):
    x = np.clip(np.asarray(x, dtype=np.float32), 0.0, 1.0)
    s = np.where(x <= 0.0031308, x * 12.92, 1.055 * (x ** (1 / 2.4)) - 0.055)
    return np.clip(s * 255.0, 0, 255)


def bentnormal_to_normal(nrro_rgba):
    """按 Blender 的 BentNormalNodeGroup 从 NRRO 重建切线空间法线贴图。

    Blender 节点链（实测参数）：
      Separate RGB
        .Green -> Map Range [0,1]->[-1,1]  -> Math 级联 -> Combine XYZ.X
        .Alpha -> Map Range [0,1]->[1,-1]  -> Math 级联 -> Combine XYZ.Y
        Z = SQRT(1 - X^2 - Y^2)                        -> Combine XYZ.Z
      Combine XYZ -> Vector Rotate (AXIS_ANGLE, Axis=(0,0,1), Angle=45°)
                  -> Map Range [-1,1]->[0,1] -> Normal Map.Color

    注意：X/Y 用的是 **G 和 A**（不是常见的 G/B），且 Z 是球面重建而非半八面体。
    """
    g = nrro_rgba[:, :, 1] / 255.0
    a = nrro_rgba[:, :, 3] / 255.0
    x = g * 2.0 - 1.0            # Map Range [0,1]->[-1,1]
    y = 1.0 - a * 2.0            # Map Range [0,1]->[1,-1]（反向）
    r2 = x * x + y * y
    z = np.sqrt(np.clip(1.0 - r2, 0.0, 1.0))
    # Vector Rotate：绕 Z 轴 45°
    ang = 0.7853981633974483
    c, s = np.cos(ang), np.sin(ang)
    xr = x * c - y * s
    yr = x * s + y * c
    # [-1,1] -> [0,1]
    n = np.dstack([(xr + 1.0) * 0.5, (yr + 1.0) * 0.5, (z + 1.0) * 0.5])
    return np.clip(n * 255.0, 0, 255).astype(np.uint8)

def octahedral_to_normal(nrro_rgba, rotate45=False):
    """NRRO -> 切线空间法线（实测用户确认正确的映射，无 45° 旋转）。

        X = A（Alpha）, [0,1] -> [-1,1]
        Y = G（Green）, [0,1] -> [-1,1]
        Z = sqrt(1 - X^2 - Y^2)
        输出 = (X+1)/2, (1-Y)/2, (Z+1)/2      # Y 反向

    注意：这条与插件 getBentNormalNodeGroup 的写法（G->X, A->Y反向, 再绕 Z 转 45°）
    不一致；但实测这套「A=X, G=Y, Y 翻转、不旋转」的效果才对，以观感为准。
    """
    x = nrro_rgba[:, :, 3] / 255.0 * 2.0 - 1.0      # A -> X
    y = nrro_rgba[:, :, 1] / 255.0 * 2.0 - 1.0      # G -> Y
    z = np.sqrt(np.clip(1.0 - x * x - y * y, 0.0, 1.0))
    if rotate45:
        ang = 0.7853981633974483
        c, sn = np.cos(ang), np.sin(ang)
        x, y = x * c - y * sn, x * sn + y * c
    out = np.stack([(x + 1.0) * 0.5, (1.0 - y) * 0.5, (z + 1.0) * 0.5], -1)
    return (np.clip(out, 0.0, 1.0) * 255.0).astype(np.uint8)



def write_glb(g, bd, p):
    write_aligned_glb(g, bd, p)


def add_png(g, bd, name, arr, mode="RGB", *, limit=0):
    buf = io.BytesIO()
    image = Image.fromarray(arr, mode)
    # Filter the finished maps, never the packed source channels. RGBA here
    # carries real coverage, so Pillow's premultiplied filtering is appropriate.
    if limit and max(image.size) > limit:
        image.thumbnail((limit, limit), Image.Resampling.LANCZOS)
    image.save(buf, "PNG")
    data = buf.getvalue()
    off = len(bd)
    if off % 4:
        bd += b"\x00" * (4 - off % 4)
        off = len(bd)
    bd += data
    g.setdefault("bufferViews", []).append(
        {"buffer": 0, "byteOffset": off, "byteLength": len(data)})
    g.setdefault("images", []).append(
        {"name": name, "mimeType": "image/png",
         "bufferView": len(g["bufferViews"]) - 1})
    return len(g["images"]) - 1


def apply_hair_over(g, bd, material, path):
    """保留 UV0 的底色和透明度，用标准 glTF 顶点色近似 UV1 的低频染色。"""
    with Image.open(path) as image:
        tex = srgb_to_linear(image.convert("RGB"))
    h, w = tex.shape[:2]
    for mesh in g.get("meshes", []):
        for prim in mesh["primitives"]:
            attrs = prim["attributes"]
            if prim.get("material") != material or "TEXCOORD_1" not in attrs or "COLOR_0" in attrs:
                continue
            acc = g["accessors"][attrs["TEXCOORD_1"]]
            if acc["componentType"] != 5126 or acc["type"] != "VEC2" or "sparse" in acc:
                continue
            view = g["bufferViews"][acc["bufferView"]]
            n = acc["count"]
            if n != g["accessors"][attrs["POSITION"]]["count"]:
                continue
            offset = view.get("byteOffset", 0) + acc.get("byteOffset", 0)
            uv = np.ndarray((n, 2), "<f4", buffer=bd, offset=offset,
                            strides=(view.get("byteStride", 8), 4)).copy()
            if not np.isfinite(uv).all():
                continue
            xy = (uv % 1) * [w, h] - .5
            ij = np.floor(xy).astype(int)
            x, y = ij.T
            u, v = (xy - ij).T[..., None]
            top = tex[y % h, x % w] * (1-u) + tex[y % h, (x+1) % w] * u
            bot = tex[(y+1) % h, x % w] * (1-u) + tex[(y+1) % h, (x+1) % w] * u
            colors = (top * (1-v) + bot * v).astype("<f4")
            bd.extend(bytes(-len(bd) % 4))
            g["bufferViews"].append({"buffer": 0, "byteOffset": len(bd),
                                     "byteLength": colors.nbytes, "target": 34962})
            bd.extend(colors.tobytes())
            attrs["COLOR_0"] = len(g["accessors"])
            g["accessors"].append({"bufferView": len(g["bufferViews"]) - 1,
                                   "componentType": 5126, "count": n, "type": "VEC3"})


COLOR_SLOTS = ("BaseDielectricMap", "BaseAlphaMap", "FakeSphere_ALBAMap",
               "MultiBlend_ALBDMap")


def missing_color_fallback(mat, cfg, tex, find):
    """Return a neutral image only when a real cutout mask needs baking."""
    refs = {slot: tex[slot] for slot in COLOR_SLOTS if tex.get(slot)
            and not os.path.basename(tex[slot]).lower().startswith("null")}
    name = mat["name"].lower()
    overlay = is_volume_emit(cfg) or any(s in name for s in (
        "eye_lens", "eyelens", "eye_cover", "eyecover", "eyeline", "eye_line",
        "cornea", "tear", "inneremit", "_wet"))
    pbr = mat["pbrMetallicRoughness"]
    pbr.pop("baseColorTexture", None)
    mat.pop("alphaCutoff", None)
    if refs:
        mat.setdefault("extras", {})["mhwsMissingBaseColor"] = refs
        print("[missing base color]", mat["name"], *refs.values())
    # Preserve the existing untextured effects and lenses. A missing file
    # for a declared surface texture is not evidence of transparency.
    if not refs or overlay:
        pbr.update(baseColorFactor=[1., 1., 1., 0.06], metallicFactor=0., roughnessFactor=0.1)
        mat["alphaMode"] = "BLEND"
        return None
    mat.pop("alphaMode", None)
    pbr.pop("baseColorFactor", None)
    mask = find(tex.get("AlphaTranslucentOcclusionSSSMap"))
    if mask and mask.lower().endswith("_atos.png") and (is_hair_card(cfg) or "fur" in name):
        with Image.open(mask) as image:
            return Image.new("RGB", image.size, (128, 128, 128))
    pbr.update(baseColorFactor=[0.22, 0.22, 0.22, 1.], metallicFactor=0., roughnessFactor=1.)
    return None


def main():
    if len(sys.argv) < 5:
        print(__doc__)
        return
    src, mdf_json, tex_dir, out = sys.argv[1:5]
    if same_output(src, out) or same_output(mdf_json, out):
        raise ValueError("材质输出不能覆盖源文件")
    with_dirty = "--clean" not in sys.argv
    limit = int(sys.argv[sys.argv.index("--tex-size")+1]) if "--tex-size" in sys.argv else 0
    if not 0 <= limit <= 4096:
        raise ValueError("贴图长边上限应为 0 至 4096")

    g, bd = read_glb(src)
    # 有些 base glb 没有 samplers 数组，但 texture 会引用 sampler:0
    # -> Blender 的 glTF 导入器会在 samplers[0] 上崩溃
    if not g.get("samplers"):
        g["samplers"] = [{"magFilter": 9729, "minFilter": 9987,
                          "wrapS": 10497, "wrapT": 10497}]
    mats = {m.get("materialName") or m.get("name"): m
            for m in json.load(open(mdf_json, encoding="utf-8"))}
    # 贴图索引：递归子目录（PartsBreak 等分组目录），根目录优先。
    # 贴图准备阶段会把 PartsBreak/ 下的图保留分层，这里也要找得到。
    files = {}
    for root, _dirs, fs in os.walk(tex_dir):
        for f in sorted(fs):
            if f.endswith(".png"):
                files.setdefault(f[:-4].lower(), os.path.join(root, f))

    # 登记壳毛自有贴图（.sfur 指向的 FM 图，尺寸与主材质 ALBD 不同）
    # model_dir 取 tex_dir 往上两级（tex_dir 通常是 .../0000/textures）
    _SFUR_TEX.clear()
    _load_sfur(os.path.dirname(os.path.dirname(tex_dir)), tex_dir)
    _load_sfur(os.path.dirname(tex_dir), tex_dir)
    if _SFUR_TEX:
        print("  [sfur] 登记 %d 个壳毛材质" % len(_SFUR_TEX))

    def find(slot_path):
        if not slot_path:
            return None
        key = slot_path.split("/")[-1].replace(".tex", "").lower()
        return files.get(key)

    def load(p, w, h, mode="RGBA"):
        # ATOS and NRRO store independent channels, including alpha.
        with Image.open(p) as src:
            im = src.convert(mode)
            # Older texconv caches tagged hair data maps as sRGB. Invert
            # just RGB before filtering. The independent alpha was linear.
            stem = Path(p).stem.lower()
            if ("srgb" in src.info and stem.endswith(("_atos", "_nrro"))
                    and ("hair" in stem or "_ho_" in stem)):
                lut = np.rint(255 * srgb_to_linear(np.arange(256))).astype(int).tolist()
                im = im.point(lut * 3 + list(range(256)))
        if im.size != (w, h):
            im = Image.merge(mode, [band.resize((w, h), Image.BILINEAR)
                                    for band in im.split()])
        return np.array(im.convert(mode), dtype=np.float32)

    # 材质名 -> ColL_MSK4（去掉 _ALP 后找同族；找不到就用自己的前缀）
    colls = {k: v for k, v in files.items() if "coll_msk4" in k}

    def find_coll(mn):
        """按材质名严格匹配自己的 ColL_MSK4（键名形如 <材质名>_coll_msk4）。

        只做精确匹配，**不做任何兜底**：
        eye / eyeline / eye_cornea / PB / shellfur 这些材质本身没有
        ColorLayer_MaskMap（绑定 NullBlack），若兜底去拿别的材质的 mask，
        会把不相关的染色糊到它们身上（表现为颜色错乱 + 白色斑点）。
        """
        base = mn.replace("_ALP", "").lower()
        return colls.get(base + "_coll_msk4")

    done = 0
    for material_index, mat in enumerate(g.get("materials", [])):
        mn = mat.get("name") or ""
        cfg = mats.get(mn)
        if not cfg:
            continue
        # 先清掉从 base glb 继承的旧数据（否则 eye 会带着上一个模型的 AO/emissive）
        for k in ("occlusionTexture", "emissiveTexture", "emissiveFactor",
                  "metalnessMap", "aoMap", "extras"):
            mat.pop(k, None)

        tex = {t["type"]: t["path"] for t in cfg["tex"]}
        pbr = mat.setdefault("pbrMetallicRoughness", {})

        # baseColor 兜底：eye_lens / eye_line / Mat_eyecover / Mat_wet 没有
        # BaseDielectricMap，它们用 FakeSphere_ALBAMap（眼球球面贴图）或
        # BaseAlphaMap。不兜底就会变成白模。
        alb_p = None
        for slot in COLOR_SLOTS:
            cand = find(tex.get(slot))
            if cand and "nullgray" not in os.path.basename(cand).lower():
                alb_p = cand
                if slot != "BaseDielectricMap":
                    print("  [fallback] %s 用 %s 作 baseColor" % (mn.split("_")[-1], slot))
                break
        if not alb_p:
            # shellfur / PB_shellfur 没有 BaseDielectricMap（它们是 FurFlow 材质）。
            #
            # 优先用 .sfur 里声明的 FM 贴图 —— 壳毛有自己的一套（512x512），
            # 和主材质的 ALBD（1024x2048）不是一回事。实测 ch90_082 的 .sfur
            # 有三条记录，其中 PB_shellfur_1001 走 PartsBreak 目录。
            #
            # 之前这里直接兜底借同族 Body 的 ALBD，导致壳毛贴图被套成 1024x2048，
            # 渲染时被拉伸。（2026-11-14 实测原图全是 512x512）
            sfur_p = sfur_texture_for(mn)
            if sfur_p:
                alb_p = sfur_p
                print("  [sfur] %s 用壳毛自有贴图 %s" % (mn, os.path.basename(sfur_p)))
        if not alb_p:
            fam = mn.replace("_shellfur", "").replace("_PB", "_Body")
            for k in (fam, mn.replace("_PB_", "_")):
                fc = mats.get(k)
                if fc:
                    ft = {t["type"]: t["path"] for t in fc["tex"]}
                    alb_p = find(ft.get("BaseDielectricMap"))
                    if alb_p:
                        tex.setdefault("AlphaTranslucentOcclusionSSSMap",
                                       ft.get("AlphaTranslucentOcclusionSSSMap", ""))
                        tex.setdefault("NormalRoughnessOcclusionMap",
                                       ft.get("NormalRoughnessOcclusionMap", ""))
                        break
        base_img = Image.open(alb_p) if alb_p else missing_color_fallback(mat, cfg, tex, find)
        if base_img is None:
            done += 1
            continue
        # ⚠️ 2026-11-17 修：壳毛（shellfur）**不要**用 FurFlowMap 当 baseColor。
        # FurFlowMap 是「毛发流动方向」的向量图（RGB 编码方向），不是颜色 ——
        # 拿它当 baseColor 烘焙出来就是一张彩虹渐变（用户截图：整个壳毛网格红/绿/紫）。
        # mdf 里壳毛的 BaseDielectricMap 指向 Body 的 ALBD（与壳毛同 UV 布局），
        # 那才是正确颜色；FM 只用于流动效果（我们没实现）。
        # 旧逻辑：
        #   if "shellfur" in mn.lower():
        #       sfur_p = sfur_texture_for(mn) or find(FurFlowMap)
        #       if sfur_p: base_img = Image.open(sfur_p)   # ← 彩虹 bug
        W, H = base_img.size
        # ALBD 是 sRGB -> 转到线性空间后再参与乘法
        base = srgb_to_linear(np.array(base_img.convert("RGB"), dtype=np.float32))

        # 1) 四层 ColorLayer（UV 与 ALBD 同空间，逐像素）
        #    ColL_MSK4 是 Non-Color -> raw/255 已经是线性，不能再做 sRGB 解码
        #    注意：暂不乘 ColorLayer_DetailMaskMap（那张 128x128 噪声更像「细节层」
        #    的 mask；乘进 ColorLayer 会把染色削弱到几乎看不出，导致整体偏白）
        if with_dirty:
            col_p = find_coll(mn)
            if col_p:
                # ColL_MSK4 是 256x512（ALBD 的 1/4）。直接放大到 1024x2048 会产生
                # **4 像素宽的台阶**，在模型表面表现为锯齿（已用 pure_albd 对照验证：
                # 不乘 mask 就无锯齿）。所以要在放大前先做与放大倍数匹配的模糊。
                ci = Image.open(col_p).convert("RGBA")
                cw, chh = ci.size
                scale = max(W / cw, H / chh)          # 通常 4
                sigma = max(1.0, scale * 0.75)        # 4x -> sigma 3
                chan = [np.array(ci.getchannel(i), dtype=np.float32) / 255.0
                        for i in range(4)]
                # 可分离高斯（在 **低分辨率** 上做，成本很低）
                r = int(np.ceil(sigma * 3))
                xs = np.arange(-r, r + 1, dtype=np.float32)
                k1 = np.exp(-(xs ** 2) / (2 * sigma * sigma))
                k1 /= k1.sum()
                for idx in range(4):
                    a = chan[idx]
                    a = np.apply_along_axis(lambda v: np.convolve(v, k1, mode="same"), 1, a)
                    a = np.apply_along_axis(lambda v: np.convolve(v, k1, mode="same"), 0, a)
                    chan[idx] = a
                # 放大到 ALBD 尺寸（BICUBIC 比 BILINEAR 更平滑）
                masks = []
                for idx in range(4):
                    mi_img = Image.fromarray((np.clip(chan[idx], 0, 1) * 255).astype(np.uint8))
                    mi_img = mi_img.resize((W, H), Image.BICUBIC)
                    masks.append(np.array(mi_img, dtype=np.float32) / 255.0)
                for ch, color in ACTIVE_LAYERS:
                    # Use_R / Use_G / Use_B / Use_A 是 mdf 里控制该 ColorLayer 是否启用的
                    # 节点参数（Blender 里是 Math 节点乘上去的）。为 0 时必须跳过，
                    # 否则会多染一层色（如 ch90_005 的 body 材质 Use_A=0）。
                    _mp = MATERIAL_PARAMS.get(mn) or {}
                    if float(_mp.get("Use_" + "RGBA"[ch], 1.0)) < 0.5:
                        continue
                    # 优先用 chunk 原数据（.user.3）里该材质的 ColorLayer_<ch>
                    _up = (USER_PARAMS.get(mn) or {}).get("ColorLayer_" + "RGBA"[ch])
                    if isinstance(_up, (list, tuple)) and len(_up) >= 3:
                        color = tuple(float(x) for x in _up[:3])
                    m = masks[ch][:, :, None]
                    cf = np.array(color, np.float32)[None, None, :]
                    base = base * (1.0 - m + m * cf)

        # 2) 旧缓存缺少开关时，只识别实际的 HO 颜色贴图，排除占位纹理。
        ho = find(tex.get("HairOverMap"))
        use_ho = (cfg.get("props") or {}).get("UseHairOverMap")
        # HairOver colours use UV1. Coverage comes separately from ATOS on UV0.
        card = is_hair_card(cfg)
        ho_name = os.path.basename(ho).lower() if ho else ""
        legacy_fur = "fur" in mn.lower() and "_ho_alba" in ho_name and use_ho in (None, 1)
        card_tint = hair_over_color(cfg, ho_name)
        if ho and (legacy_fur or card_tint):
            apply_hair_over(g, bd, material_index, ho)
        # 线性 -> sRGB 输出（glTF 的 baseColorTexture 是 sRGB）
        # 亮度自适应（通解，不逐模型调参；增益见模块级 BRIGHTNESS_GAIN，经验值）：
        #   eye：单独处理（ALBD 极暗，亮部靠金属反射）
        #   dark/mid：ch90 装备的 ALBD 极暗（001 = 36/30/19，线性均值 ~0.016），
        #             不提亮在工坊里就是一片黑
        #   base：中等亮度 ALBD 实测比 Blender 略亮 -> 轻压
        low = mn.lower()
        m0 = float(base.mean())
        # 贴图已按正确色彩空间转换（ALBD 用 SRGB），亮度与 Blender 一致，
        # 因此这里只需要很小的校正，不再是之前的 2.6~6.0 倍提亮。
        if "eye" in low:
            gain = BRIGHTNESS_GAIN["eye"]
        elif m0 < BRIGHTNESS_DARK_MEAN:
            gain = BRIGHTNESS_GAIN["dark"]
        elif m0 < BRIGHTNESS_MID_MEAN:
            gain = BRIGHTNESS_GAIN["mid"]
        else:
            gain = BRIGHTNESS_GAIN["base"]
        base = base * gain
        rgb = linear_to_srgb(base).astype(np.uint8)

        # 3) alpha
        atos_p = find(tex.get("AlphaTranslucentOcclusionSSSMap"))
        alba_p = find(tex.get("BaseAlphaMap"))
        if not atos_p and alba_p:
            # Mat_eyecover 这类贴花：透明来自 BaseAlphaMap 的 A 通道
            # （eyecover_ALBA 的 alpha 是 0~255 有变化的）
            atos_p = alba_p
        # 透明材质判定：优先看 mdf 的 flags，其次看材质名。
        flags = cfg.get("flags") or {}
        # RE 的 bool flag：1=开，0=关，-1=未设置（按 shader 默认，保守当作关）
        alpha_test = int(flags.get("AlphaTestEnable", 0) or 0) == 1
        base_alpha_test = int(flags.get("BaseAlphaTestEnable", 0) or 0) == 1
        name_l = mn.lower()
        # Wilds bake JSON deliberately omits unreliable MDF flags. Only
        # restore cutouts on cards with a real ATOS map, never placeholder maps.
        card_mask = (card and atos_p and tex.get("AlphaTranslucentOcclusionSSSMap")
                     and os.path.basename(atos_p).lower().endswith("_atos.png"))
        if card_mask:
            alpha_mode = "MASK"
        elif "fur" in name_l:
            alpha_mode = "MASK"          # Blender: GREATER_THAN(ATOS.R,0.5)
        elif "cornea" in name_l or "eyeline" in name_l:
            alpha_mode = "BLEND"
        elif "eyecover" in name_l or "wet" in name_l:
            # 贴花类（Decal_BaseAlpha_Emit）：透明来自 BaseAlphaMap 的 A 通道
            # eyecover_ALBA 的 alpha 是 0~255 有变化的，必须 BLEND
            alpha_mode = "BLEND"
        elif alpha_test or base_alpha_test:
            alpha_mode = "MASK"
        else:
            alpha_mode = "OPAQUE"        # ALP / shellfur 等：mdf 明确不要 alpha test

        if alpha_mode != "OPAQUE" and atos_p:
            a0 = load(atos_p, W, H)[:, :, 0] / 255.0
            if card_mask:
                # Retain fractional coverage through mip generation. Let the
                # renderer apply the per-material threshold, not a baked 0.5.
                ref = (cfg.get("props") or {}).get("AlphaTest_Ref")
                mat["alphaCutoff"] = float(ref) if isinstance(ref, (int, float)) and 0 < ref < 1 else 0.5
            elif alpha_mode == "MASK":
                a0 = np.where(a0 > 0.5, 1.0, 0.0)
                mat["alphaCutoff"] = 0.5
            mat["alphaMode"] = alpha_mode
            arr = np.dstack([rgb, (np.clip(a0, 0, 1) * 255).astype(np.uint8)])
            idx = add_png(g, bd, mn + "_baked", arr, "RGBA", limit=limit)
        else:
            idx = add_png(g, bd, mn + "_baked", rgb, "RGB", limit=limit)
            mat.pop("alphaMode", None)
            mat.pop("alphaCutoff", None)

        # 4) roughness = NRRO.R、metallic = clamp(MetalParam * 系数, 0, 1)
        #    MetalParam 在 mdf2 的 props 里没有，但 Blender 里每个材质取值不同：
        #      Body_100x / ALP = 0.0
        #      Fin / Fur / shellfur / PB = 1.0  -> metallic 0.5（插件公式）
        #    这是真实数据（金属度会显著影响亮度和颜色表现），不能一律当 0。
        props = cfg.get("props") or {}
        mat_params = MATERIAL_PARAMS.get(mn, {})
        metal_param = mat_params.get("MetalParam")
        if metal_param is None:
            mp = props.get("MetalParam")
            if mp is not None:
                try:
                    metal_param = float(str(mp).strip("[]").split(",")[0])
                except Exception:
                    metal_param = 0.0
        # 系数来源（数值见模块级 METAL_PLUGIN_SCALE / METAL_NON_EYE_COMPENSATION）：
        #   ×0.5 是 Blender 插件的做法：metallic = clamp(MetalParam*0.5)；
        #   ×0.4 是视觉补偿：Fin 直接照搬 0.5 高光过强，所以非 eye 材质再乘 0.4
        #   （合计 0.5*0.4 = 0.2；旧注释写的「0.5*0.6 / 压到 0.3」从未生效过）。
        #   eye 必须保留插件原值（0.2 会让虹膜发黑）：eye 的 ALBD 极暗
        #   （79.6% 像素亮度<50），虹膜的高光完全依赖 metallic 反射。
        base_metal = float(metal_param or 0.0) * METAL_PLUGIN_SCALE
        if "eye" in mn.lower():
            metallic = min(max(base_metal, 0.0), 1.0)
        else:
            metallic = min(max(base_metal * METAL_NON_EYE_COMPENSATION, 0.0), 1.0)

        nrro_p = find(tex.get("NormalRoughnessOcclusionMap"))
        if nrro_p:
            nrro_rgba = load(nrro_p, W, H)      # 0-255 RGBA
            rough = nrro_rgba[:, :, 0] * float(
                (MATERIAL_PARAMS.get(mn) or {}).get("RoughnessParam", 1.0))
            mr = np.dstack([np.zeros((H, W), np.uint8),
                            rough.astype(np.uint8),
                            np.zeros((H, W), np.uint8)])
            mi = add_png(g, bd, mn + "_mr", mr, "RGB", limit=limit)
            g.setdefault("textures", []).append({"source": mi, "sampler": 0})
            pbr["metallicRoughnessTexture"] = {"index": len(g["textures"]) - 1}

            # 法线：eye 用 BentNormalNodeGroup 重建（实测细节明显更好），
            # 其他材质保留 base_g.glb 里的半八面体解码结果（BentNormal 用在全模型上
            # 会出现细密锯齿，只在 eye 这种小面积高细节处收益为正）。
            # 法线：所有材质都要有（之前误把这段放进 if "eye" 里，
            # 导致 11/13 个材质完全没有法线 -> 看起来"无法线"）
            # 法线解码模式（NORMAL_MODE 环境变量，默认 octa）
            #   octa  = 半八面体 A=X, G=Y（文档推导）
            #   rgb   = NRRO 的 RGB 直接当切线法线（插件 Blender 里的做法）
            #   ag    = 半八面体但用 G=X, A=Y（通道互换）
            nmode = os.environ.get("NORMAL_MODE", "octa").lower()
            if "eye" in mn.lower() and nmode in ("octa", "bent"):
                nrm = bentnormal_to_normal(nrro_rgba)   # eye 用 BentNormal（带 45°）
            elif nmode == "bent":
                nrm = octahedral_to_normal(nrro_rgba, rotate45=True)
            elif nmode == "rgb":
                nrm = np.clip(nrro_rgba[:, :, :3], 0, 255).astype(np.uint8)
            elif nmode == "ag":
                tmp = nrro_rgba.copy()
                tmp[:, :, 3] = nrro_rgba[:, :, 1]   # Y 来自 G
                tmp[:, :, 1] = nrro_rgba[:, :, 3]   # X 来自 A
                nrm = octahedral_to_normal(tmp)
            else:
                nrm = octahedral_to_normal(nrro_rgba)   # 其他用半八面体
            # 降采样：法线原尺寸 1024x2048 时每张 3.8~4.4MB，是 glb 体积主因。
            # 法线以低频信息为主，缩一半几乎无观感损失，体积降到 ~1/4。
            nrm_img = Image.fromarray(nrm)
            halve = nrm_img.width > 512 and "--full-normal" not in sys.argv
            if limit and max(nrm_img.size) > limit and (not halve or limit <= max(nrm_img.size) // 2):
                # One filter pass, then restore unit vectors after averaging.
                nrm_img.thumbnail((limit, limit), Image.Resampling.LANCZOS)
                vectors = np.asarray(nrm_img, dtype=np.float32) / 127.5 - 1
                lengths = np.linalg.norm(vectors, axis=2, keepdims=True)
                vectors /= np.maximum(lengths, 1e-6)
                nrm = np.rint((vectors + 1) * 127.5).clip(0, 255).astype(np.uint8)
            elif halve:
                nrm_img = nrm_img.resize(
                    (nrm_img.width // 2, max(1, nrm_img.height // 2)), Image.LANCZOS)
                nrm = np.array(nrm_img, dtype=np.uint8)
            ni = add_png(g, bd, mn + "_nrm", nrm, "RGB", limit=limit)
            g.setdefault("textures", []).append({"source": ni, "sampler": 0})
            mat["normalTexture"] = {"index": len(g["textures"]) - 1}
            mat["normalTexture"]["scale"] = 1.0 if "eye" in mn.lower() else 0.5

            # AO：Blender 的 AmbientOcclusion 节点是**屏幕空间**遮蔽（压暗鳍片/缝隙），
            # glTF 没有等价物 -> 用 NRRO 的 B 通道做**大半径模糊**得到低频遮蔽图，
            # 接到 occlusionTexture。直接用心跳般的 B 通道会带鳞片噪点，必须模糊。
            ao_src = nrro_rgba
            ao = ao_src[:, :, 2] / 255.0
            # 降采样 -> 模糊 -> 放回（等价大半径模糊，速度快）
            sw = max(8, W // 64)
            sh = max(8, H // 64)
            small = np.array(Image.fromarray((ao * 255).astype(np.uint8)).resize(
                (sw, sh), Image.BILINEAR), dtype=np.float32) / 255.0
            r = 3
            kk = np.exp(-(np.arange(-r, r + 1) ** 2) / (2 * 2.0 ** 2))
            kk /= kk.sum()
            for _ in range(2):
                small = np.apply_along_axis(
                    lambda v: np.convolve(v, kk, mode="same"), 1, small)
                small = np.apply_along_axis(
                    lambda v: np.convolve(v, kk, mode="same"), 0, small)
            ao_small = Image.fromarray((np.clip(small, 0, 1) * 255).astype(np.uint8))
            ao_full = np.array(ao_small.resize((W, H), Image.BICUBIC), dtype=np.uint8)
            ao_rgb = np.dstack([ao_full, ao_full, ao_full])
            if "eye" not in mn.lower():
                ai = add_png(g, bd, mn + "_ao", ao_rgb, "RGB", limit=limit)
                g.setdefault("textures", []).append({"source": ai, "sampler": 0})
                mat["occlusionTexture"] = {"index": len(g["textures"]) - 1}
                mat["occlusionTexture"]["strength"] = 0.6
        pbr["metallicFactor"] = metallic
        pbr["roughnessFactor"] = 1.0

        # 法线强度：实测 normalScale 越大 -> 表面越亮越橙（Fin 尤其明显）。
        # 0.5 时最接近 Blender 原模型的明暗与色相（0 太平、1.0 过亮）。
        # 根因是半八面体解码与 Blender 的 BentNormal 重建不完全等价，
        # 强度折中可以在不改解码的前提下把观感拉回。
        if "normalTexture" in mat:
            # eye 需要锐利细节，用原强度；其他材质用 0.5 压暗（Fin 不压会过亮）
            mat["normalTexture"]["scale"] = 1.0 if "eye" in mn.lower() else 0.5

        # 5) 自发光：用户实测对比（两边都已关掉自发光）仍有差异 -> 差异不在 emissive，
        #    因此这里不写自发光，只清掉从 base glb 继承的旧 emissive 字段，
        #    避免引入额外亮部干扰判断。
        #    （原实现按 EMI 贴图 + Emissive_Intensity 写 emissiveTexture/Factor，
        #    该功能整体禁用后已作为死代码删除；eye 需要时可重新加回。）
        mat.pop("emissiveTexture", None)
        mat.pop("emissiveFactor", None)

        # 清掉旧 hack 留下的槽位。
        # 注意：不要删刚刚设好的 occlusionTexture / emissiveTexture / emissiveFactor
        for k in ("metalnessMap", "aoMap", "extras"):
            mat.pop(k, None)
        pbr.pop("metalnessMap", None)
        g.setdefault("textures", []).append({"source": idx, "sampler": 0})
        pbr["baseColorTexture"] = {"index": len(g["textures"]) - 1}
        done += 1

    # After both normal baking and the no-albedo fallback, keep effect data
    # separate from PBR parameters. Visibility belongs to the preview only.
    for mat in g.get("materials", []):
        cfg = mats.get(mat.get("name"))
        if cfg and is_volume_emit(cfg):
            mat.setdefault("extras", {})["mhwsVolumeEmission"] = cfg.get("mhwsVolumeEmission", cfg)
    g["buffers"] = [{"byteLength": len(bd)}]
    write_glb(g, bd, out)
    print("materials processed: %d (%s) -> %s"
          % (done, "dirty" if with_dirty else "clean", out))


if __name__ == "__main__":
    main()
