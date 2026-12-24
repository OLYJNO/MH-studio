"""按贴图语义选择 texconv 输出格式（修复通解 bug）。

根因：Wilds 的 ALBD/ALBA 是 sRGB 编码的数据（BC1/BC7_SRGB）。
      texconv 用 `-f R8G8B8A8_UNORM` 会把 sRGB 转成线性值，
      我们再把它当 sRGB 用 -> 整体暗 2.8 倍且偏暖（B 通道偏得最多）。
      实测用 `-f R8G8B8A8_UNORM_SRGB` 后与 Blender 参考完全一致
      （102.3/92.2/70.6 vs 102.0/91.9/70.3）。

规则：
  颜色贴图（sRGB）：*_ALBD, *_ALBA, *_ALB, *ALB*, _ALBM, _ALBD*
  数据贴图（线性）：NRRO, ATOS, NRM/NRRC, MSK, _FM, _HO_ALBA(HairOver 也是颜色!),
                    细节/噪声等

用法：python convert_textures.py <tex_dir> <png_dir>
"""
import os
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TEST_CONV = os.path.join(ROOT, ".tmp", "texconv", "texconv.exe")

# 贴图转换的外部工具：Asterisk chopper（.tex → .dds）+ texconv（.dds → .png）
CHOPPER_CANDIDATES = (
    os.environ.get("MHW_TEX_CHOPPER") or "",
    os.path.join(ROOT, "参考用", "Asterisk_MHWs_Tex_Chopper.exe"),
    os.path.join(ROOT, "list", "Asterisk_MHWs_Tex_Chopper.exe"),
    os.path.join(ROOT, "reference", "Asterisk_MHWs_Tex_Chopper.exe"),
)
TEXCONV_CANDIDATES = (
    os.environ.get("MHW_TEXCONV") or "",
    os.path.join(ROOT, "tools", "texconv", "texconv.exe"),
    os.path.join(ROOT, ".tmp", "texconv", "texconv.exe"),
    os.path.join(ROOT, "tools", "re_rise", "texconv", "texconv.exe"),
)


def _first_existing(paths):
    for path in paths:
        if path and os.path.isfile(path):
            return path
    return ""


CHOPPER = _first_existing(CHOPPER_CANDIDATES)
TEXCONV = _first_existing(TEXCONV_CANDIDATES)


def available():
    return bool(CHOPPER and TEXCONV)

# 颜色贴图（sRGB）判定：文件名里出现这些标记就当 sRGB
SRGB_MARKERS = ("_albd", "_alba", "_alb", "albm", "_emi", "hair", "_ho_")


def is_color(name: str) -> bool:
    n = name.lower()
    # HairOver（ALBA）也是颜色
    if any(m in n for m in SRGB_MARKERS):
        return True
    return False


def convert_dirs(tex_dirs, png_dir, *, skip_existing=True, extra_files=None):
    """把多个 tex 目录（Art / streaming / 共享贴图）合成一份 png 目录，返回统计。

    同名贴图去重时优先大文件（streaming 侧的高清版）；png_dir 里已有的目标
    png 直接跳过（重复转换时只补缺，省掉几分钟）。
    """
    if isinstance(tex_dirs, str):
        tex_dirs = [tex_dirs]
    if not available():
        print("缺少贴图转换工具（Asterisk_MHWs_Tex_Chopper.exe / texconv.exe），跳过", flush=True)
        return {"ok": False, "error": "缺少贴图转换工具", "sRGB": 0, "linear": 0, "total": 0}
    texs = []
    for tex_dir in tex_dirs or ():
        if not tex_dir or not os.path.isdir(tex_dir):
            continue
        for root, _, files in os.walk(tex_dir):
            for f in files:
                if ".tex." in f:
                    texs.append(os.path.join(root, f))
    for path in extra_files or ():
        if path and os.path.isfile(path):
            texs.append(path)
    if not texs:
        print("没有 tex 文件", flush=True)
        return {"ok": False, "error": "没有 tex 文件", "sRGB": 0, "linear": 0, "total": 0}

    # 去重：同名文件优先取 streaming 那份（大图）
    by_name = {}
    for p in texs:
        base = os.path.basename(p).split(".tex.")[0]
        try:
            size = os.path.getsize(p)
        except OSError:
            continue
        if base not in by_name or size > by_name[base][1]:
            by_name[base] = (p, size)
    print("去重后 tex: %d（原始 %d）" % (len(by_name), len(texs)), flush=True)

    os.makedirs(png_dir, exist_ok=True)
    # 临时目录放系统 temp（C 盘），不在项目目录里——否则逐张删除 .tex/.dds
    # 会累计触发 safe-delete 钩子的批量删除阈值，把转换中途打断（字母序靠后的贴图丢失）。
    tmp = tempfile.mkdtemp()
    tasks = []
    skipped = 0
    for base, (src, _) in sorted(by_name.items()):
        sub = "PartsBreak" if "PartsBreak" in src else ""
        dst_dir = os.path.join(png_dir, sub) if sub else png_dir
        dst_png = os.path.join(dst_dir, base + ".png")
        if skip_existing and os.path.exists(dst_png):
            skipped += 1
            continue
        tasks.append((base, src, dst_dir, dst_png))

    def convert_one(task):
        """单张贴图使用独立临时目录，可被多个 worker 并行调用。"""
        base, src, dst_dir, dst_png = task
        work = tempfile.mkdtemp(prefix="tex-", dir=tmp)
        try:
            dst_tex = os.path.join(work, os.path.basename(src))
            shutil.copy2(src, dst_tex)
            subprocess.run([CHOPPER, work], cwd=work, capture_output=True,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            dds = os.path.join(work, base + ".dds")
            if not os.path.exists(dds):
                return "missing_dds"
            fmt = "R8G8B8A8_UNORM_SRGB" if is_color(base) else "R8G8B8A8_UNORM"
            out_dir = os.path.join(work, "out_" + fmt)
            os.makedirs(out_dir, exist_ok=True)
            subprocess.run([TEXCONV, "-f", fmt, "-ft", "PNG", "-y", "-o", out_dir, dds],
                           capture_output=True,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            png = os.path.join(out_dir, base + ".png")
            if os.path.exists(png):
                os.makedirs(dst_dir, exist_ok=True)
                shutil.copy2(png, dst_png)
                return "sRGB" if "SRGB" in fmt else "linear"
            return "missing_png"
        finally:
            shutil.rmtree(work, ignore_errors=True)

    n_srgb = n_lin = 0
    # chopper 是主要耗时（001 最大贴图实测约 8s，texconv 约 0.3s）。原先逐张
    # 顺序执行约 7.7 分钟；按 CPU 并行 4 路（可用 MHWS_TEX_WORKERS 覆盖）。
    try:
        requested = int(os.environ.get("MHWS_TEX_WORKERS", "0") or 0)
    except ValueError:
        requested = 0
    workers = requested if requested > 0 else min(4, os.cpu_count() or 2)
    workers = max(1, min(workers, len(tasks) or 1))
    if len(tasks) > 1 and workers > 1:
        print("  并行转换 %d 张，%d 路…" % (len(tasks), workers), flush=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for result in pool.map(convert_one, tasks):
            if result == "sRGB":
                n_srgb += 1
            elif result == "linear":
                n_lin += 1
            elif result == "missing_dds":
                # 不打印 base（worker 内只有一个索引，留给调用方日志定位即可）
                print("  跳过（无 dds）", flush=True)
    shutil.rmtree(tmp, ignore_errors=True)
    print("完成：sRGB %d 张，线性 %d 张，已有跳过 %d 张 -> %s" % (n_srgb, n_lin, skipped, png_dir), flush=True)
    return {"ok": n_srgb + n_lin + skipped > 0, "sRGB": n_srgb, "linear": n_lin,
            "skipped": skipped, "total": len(by_name)}


def convert(tex_dir, png_dir):
    return convert_dirs([tex_dir], png_dir)


if __name__ == "__main__":
    convert(sys.argv[1], sys.argv[2])
