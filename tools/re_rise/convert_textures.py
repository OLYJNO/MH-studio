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
from pathlib import Path
from wilds_layout import collect_textures, cached_texture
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
    # Packed maps stay linear even for e.g. hair_ATOS.
    if n.endswith(("_atos", "_nrro")):
        return False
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
    plan = collect_textures(tex_dirs or (), extra_files or ())
    return convert_plan(plan, Path(png_dir), skip_existing=skip_existing)


def convert_plan(plan, png_dir, *, skip_existing=True):
    tasks = [(rel, src) for rel, src in plan.items()
             if not (skip_existing and cached_texture(png_dir / rel))]
    skipped = len(plan) - len(tasks)
    stats = {"ok": False, "sRGB": 0, "linear": 0, "skipped": skipped, "total": len(plan)}
    if not plan:
        return dict(stats, error="没有 tex 文件")
    if not tasks:
        return dict(stats, ok=True)
    if not available():
        return dict(stats, error="缺少贴图转换工具（Asterisk_MHWs_Tex_Chopper.exe / texconv.exe）")

    def convert_one(task):
        """单张贴图使用独立临时目录，可被多个 worker 并行调用。"""
        rel, src = task
        base = rel.stem
        dst_png = png_dir / rel
        dst_dir = dst_png.parent
        work = tempfile.mkdtemp(prefix="tex-", dir=tmp)
        try:
            dst_tex = os.path.join(work, os.path.basename(src))
            shutil.copy2(src, dst_tex)
            result = subprocess.run([CHOPPER, work], cwd=work, capture_output=True,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            dds = os.path.join(work, base + ".dds")
            if result.returncode or not os.path.exists(dds):
                return "missing_dds"
            fmt = "R8G8B8A8_UNORM_SRGB" if is_color(base) else "R8G8B8A8_UNORM"
            out_dir = os.path.join(work, "out_" + fmt)
            os.makedirs(out_dir, exist_ok=True)
            result = subprocess.run([TEXCONV, "-f", fmt, "-ft", "PNG", "-y", "-o", out_dir, dds],
                           capture_output=True,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            png = os.path.join(out_dir, base + ".png")
            if not result.returncode and cached_texture(Path(png)):
                os.makedirs(dst_dir, exist_ok=True)
                # Stage beside the destination so interruption cannot publish a short PNG.
                with tempfile.TemporaryDirectory(dir=dst_dir, prefix=".png-") as stage:
                    staged = Path(stage) / dst_png.name
                    shutil.copy2(png, staged)
                    staged.replace(dst_png)
                return "sRGB" if "SRGB" in fmt else "linear"
            return "missing_png"
        except OSError as exc:
            return str(exc)
        finally:
            shutil.rmtree(work, ignore_errors=True)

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
    failed = []
    with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(max_workers=workers) as pool:
        for (rel, _), result in zip(tasks, pool.map(convert_one, tasks)):
            if result in ("sRGB", "linear"):
                stats[result] += 1
            else:
                failed.append(str(rel))
                print(f"  {rel} 转换失败（{result}）", flush=True)
    stats["ok"] = not failed
    if failed:
        stats["failed"] = failed
        stats["error"] = f"贴图转换失败 {len(failed)}/{len(plan)}，请重试补齐 " + "、".join(failed[:4])
    return stats


def convert(tex_dir, png_dir):
    return convert_dirs([tex_dir], png_dir)


if __name__ == "__main__":
    convert(sys.argv[1], sys.argv[2])
