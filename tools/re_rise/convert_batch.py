"""批量转换 ch90 模型（几何+骨骼+蒙皮 → 材质 → 去重 → 物理），并做蒙皮校验。

权重修复后（`Weight` u64 位域 + `boneRemapList` 映射），之前生成的 001/005/008
都需要重新跑一遍。

用法：
  python convert_batch.py <id> [<id> ...] [--no-physics]
                          [--out-suffix xxx] [--data-root DIR]
例：
  python convert_batch.py 001
  python convert_batch.py 001 005 008
  python convert_batch.py 001 --out-suffix _v2
"""
import os
import subprocess
import sys
import traceback
from pathlib import Path

# Windows 管道下 Python 默认使用系统代码页（GBK），中文输出会与 UTF-8 解码不一致；
# 统一强制 UTF-8，避免 mojibake 和 UnicodeEncodeError。
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

def _utf8_env():
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    return env

PY = sys.executable
# 项目根目录：本文件在 <root>/tools/re_rise/ 下，按 __file__ 推导而不是写死盘符。
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TOOLS = os.path.join(ROOT, "tools", "re_rise")
sys.path.insert(0, os.path.join(ROOT, "tools", "re_convert"))
from artifact_output import publish_models, read_complete_glb, staging_dir
from wilds_layout import ch90_inputs, missing_ch90_inputs, normalize_char_class, resolve_stm_root
# 游戏数据根：Wilds 解包目录（Art/streaming 两棵树在它下面）。换机器/换版本用
# --data-root 覆盖；默认仍是原来的硬编码值。
DATA_ROOT_DEFAULT = os.environ.get("MH_STUDIO_WILDS_DATA_ROOT", "")
# 游戏版本号：换成别的游戏版本时要改这里（文件名后缀随版本变）。
MESH_VERSION = "241111606"     # <name>.mesh.<MESH_VERSION>
CHAIN_VERSION = "chain2.14"    # <name>.chain2.14
MDF_VERSION = "v66"            # .tmp/mdf_<cid>_<MDF_VERSION>.json
TMP = os.path.join(ROOT, ".tmp")
MODELDIR = os.path.join(ROOT, "模型")


def data_roots(data_root=DATA_ROOT_DEFAULT, char_cls="ch90"):
    """数据根 → (Art 侧 mesh 目录, streaming 侧 mesh 目录)。"""
    char_cls = normalize_char_class(char_cls)
    return (os.path.join(data_root, "Art", "Model", "Character", char_cls),
            os.path.join(data_root, "streaming", "Art", "Model", "Character", char_cls))


ART, STREAM = data_roots()


def run(desc, args):
    print("\n[%s]" % desc, flush=True)
    script = args[0]
    params = [str(p) for p in args[1:]]
    if getattr(sys, "frozen", False):
        # 打包版里没有独立 Python：子脚本（build_geometry_glb / bake_materials /
        # dedupe_textures / physics2）直接在当前进程 runpy 内嵌运行，日志走本进程
        # stdout（worker 已把 stdout 重定向到文件）。
        import runpy as _runpy
        previous = sys.argv
        sys.argv = [script] + params
        try:
            _runpy.run_path(script, run_name="__main__")
            code = 0
        except SystemExit as exc:
            code = 0 if exc.code in (None, 0) else (exc.code if isinstance(exc.code, int) else 1)
        except Exception:
            traceback.print_exc()
            code = 1
        finally:
            sys.argv = previous
        if code != 0:
            print("   !!! 退出码 %d" % code, flush=True)
        return code == 0
    r = subprocess.run([PY, "-X", "utf8", script] + params, capture_output=True, text=True,
                       encoding="utf-8", errors="replace", env=_utf8_env(),
                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    out = (r.stdout or "") + (r.stderr or "")
    for ln in out.splitlines():
        if any(k in ln for k in ("WROTE", "materials processed", "bufferView", "spring spec",
                                 "wrote", "ERROR", "Traceback", "Error", "no chain")):
            print("   " + ln.strip(), flush=True)
    if r.returncode != 0:
        print("   !!! 退出码 %d" % r.returncode, flush=True)
        print(out[-1500:], flush=True)
    return r.returncode == 0


def _volume_metadata(mdf, work, stm_root, cid, subdir, char_cls):
    """Upgrade legacy bake data in staging without changing the user's cache."""
    import json
    import mdf2json
    from wilds_layout import find_mdf2

    rows = json.loads(Path(mdf).read_text(encoding="utf-8"))
    missing = [r for r in rows if mdf2json.is_volume_emit(r) and not r.get("mhwsVolumeEmission")]
    if not missing:
        return mdf
    try:
        source = find_mdf2(stm_root, cid, subdir, char_cls)
        originals = {r["name"]: r for r in mdf2json.read_mdf2(str(source))
                     if mdf2json.is_volume_emit(r)} if source else {}
    except (OSError, ValueError, IndexError) as exc:
        print(f"[prep] 无法补全体积发光参数，保留已有缓存数据：{exc}", flush=True)
        return mdf
    for row in missing:
        name = row.get("materialName") or row.get("name")
        if name in originals:
            row["mhwsVolumeEmission"] = originals[name]
        else:
            print(f"[prep] {name} 缺少原始体积发光参数，仅保留已有缓存数据", flush=True)
    staged = work / "volume-mdf.json"
    staged.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    return staged


def convert(cid, physics=True, suffix="", data_root=DATA_ROOT_DEFAULT, *, workspace=ROOT, output_dir=None,
            subdir="0000", char_cls="ch90", tex_size=0, full_normal=False):
    """转换一个 Wilds 角色模型（ch90 / ch91 / ch07 …）→ 成功返回最终 glb 路径，失败返回 None。"""
    if not cid.isascii() or not cid.isdigit() or any(char in suffix for char in '/\\:'):
        raise ValueError(f"无效模型 ID 或输出后缀：{cid!r}, {suffix!r}")
    subdir = str(subdir or "0000")
    if not subdir.isdigit() or len(subdir) != 4:
        raise ValueError(f"无效模型变体：{subdir!r}")
    char_cls = normalize_char_class(char_cls)
    try:
        stm_root = resolve_stm_root(data_root)
    except ValueError:
        # 平铺与 natives/STM 同时存在：Wilds 解包标准布局是 natives/STM，优先它
        cand = Path(data_root) / "natives" / "STM"
        stm_root = cand if cand.is_dir() else Path(data_root)
    inputs = ch90_inputs(cid, stm_root, workspace, subdir, char_cls)
    missing = missing_ch90_inputs(inputs, stm_root)
    if missing:
        # 首次转换某只怪：从解包目录现场生成材质 JSON / 贴图 PNG（缓存后下次秒过）
        try:
            import prep_ch90
            report = prep_ch90.prepare(cid, stm_root, workspace, subdir, char_cls=char_cls)
            for warning in report.get("warnings") or ():
                print("   [prep] %s" % warning, flush=True)
            if not report.get("ok"):
                return None
        except (OSError, ValueError, ImportError, KeyError) as exc:
            print("   [prep] 自动准备失败：%s" % exc, flush=True)
            return None
        inputs = ch90_inputs(cid, stm_root, workspace, subdir, char_cls)
        missing = missing_ch90_inputs(inputs, stm_root)
    if missing:
        print("!! 缺少：" + "、".join(missing), flush=True)
        return None
    parent = Path(output_dir or Path(workspace) / "模型").absolute()
    stem = f"{char_cls}_{cid}" if subdir == "0000" else f"{char_cls}_{cid}_{subdir}"
    out_final = parent / f"{stem}{suffix}.glb"
    out_phys = parent / f"{stem}{suffix}_物理.glb"
    with staging_dir(parent) as work:
        geo, baked = work / "geometry.glb", work / "baked.glb"
        final, physical = work / "model.glb", work / "physical.glb"
        bake_mdf = _volume_metadata(inputs["mdf"], work, stm_root, cid, subdir, char_cls)
        material = ["bake_materials.py", geo, bake_mdf, inputs["textures"], baked]
        if tex_size:
            material += ["--tex-size", str(tex_size)]
        if full_normal:
            material.append("--full-normal")
        if inputs["params"].is_file():
            material += ["--user-params", inputs["params"]]
        steps = [
            ("几何+骨骼+蒙皮", ["build_geometry_glb.py", inputs["art"], inputs["stream"], geo, "--mdf", inputs["mdf"]]),
            ("材质烘焙", material),
            ("去重", ["dedupe_textures.py", baked, final]),
        ]
        for label, args in steps:
            if not run(label, [os.path.join(TOOLS, args[0]), *args[1:]]):
                return None
        read_complete_glb(final, mesh=True)
        pairs = [(final, out_final)]
        if physics and inputs["chain"].is_file():
            if not run("物理（chain2）", [os.path.join(TOOLS, "physics2.py"), "bake", final,
                                          inputs["art"], inputs["chain"], physical]):
                return None
            read_complete_glb(physical, mesh=True)
            pairs.append((physical, out_phys))
        publish_models(pairs, work)
    for _, output in pairs:
        print(f"   => {output} ({output.stat().st_size / 1048576:.1f} MB)", flush=True)
    return str(out_final)


def check(cid, out_path):
    """蒙皮校验：权重分布 + 退化三角形。out_path 是 convert() 返回的产物路径。"""
    out = out_path
    if not out or not os.path.exists(out):
        return
    print("\n[校验 %s]" % cid, flush=True)
    script = r'''
import json, struct, collections
import numpy as np
p = r"__GLB__"
d = open(p, "rb").read(); ln = struct.unpack_from("<I", d, 12)[0]
g = json.loads(d[20:20+ln]); bd = d[20+ln+8:]
def acc(idx, n, dt):
    a = g["accessors"][idx]; bv = g["bufferViews"][a["bufferView"]]
    off = bv.get("byteOffset", 0)
    e = np.dtype(dt).itemsize
    return np.frombuffer(bd[off:off+a["count"]*n*e], dtype=dt).reshape(-1, n)
names = [g["nodes"][i].get("name","?") for i in g["skins"][0]["joints"]] if g.get("skins") else []
total = 0; infl = collections.Counter(); tris = 0; degen = 0
for m in g["meshes"]:
    for pr in m["primitives"]:
        pa = g["accessors"][pr["attributes"]["POSITION"]]
        if "JOINTS_0" in pr["attributes"]:
            ja = g["accessors"][pr["attributes"]["JOINTS_0"]]
            dt = "<u2" if ja["componentType"]==5123 else "<u1"
            j = acc(pr["attributes"]["JOINTS_0"], 4, dt)
            w = acc(pr["attributes"]["WEIGHTS_0"], 4, "<f4")
            total += j.shape[0]
            for k in range(4):
                mask = w[:, k] > 0.001
                for bi, c in collections.Counter(j[mask,k].tolist()).items():
                    nm = names[bi] if 0 <= bi < len(names) else "?"
                    infl[nm] += c
        if "indices" in pr:
            ia = g["accessors"][pr["indices"]]
            dt = "<u2" if ia["componentType"]==5123 else "<u4"
            idx = acc(pr["indices"], 1, dt).reshape(-1,3).astype(np.int64)
            pos = acc(pr["attributes"]["POSITION"], 3, "<f4")
            v = pos[idx]
            a2 = 0.5*np.linalg.norm(np.cross(v[:,1]-v[:,0], v[:,2]-v[:,0]), axis=1)
            tris += len(idx); degen += int((a2 < 1e-12).sum())
print("  顶点 %d  三角 %d  退化 %.2f%%" % (total, tris, 100*degen/max(tris,1)))
top = infl.most_common(6)
print("  权重前 6: " + ", ".join("%s %.1f%%" % (n[:18], 100*c/max(total,1)) for n,c in top))
spineish = sum(c for n,c in infl.items() if n.startswith(("Spine","Hip","Head","Tail","Neck","root")))
print("  脊椎/髋/头/尾/颈 合计 %.1f%%  %s" % (100*spineish/max(total,1),
      "OK" if spineish/max(total,1) > 0.5 else "<<< 可能绑错!"))
'''.replace("__GLB__", out)
    if getattr(sys, "frozen", False):
        # 冻结版里 PY 是带界面的 MH-studio.exe，不能当作 python -c 使用。
        # 直接在 worker 进程内执行校验，避免额外拉起（及闪现）主程序窗口。
        try:
            exec(compile(script, "<skin-check>", "exec"), {})
        except Exception:
            traceback.print_exc()
        return
    r = subprocess.run([PY, "-X", "utf8", "-c", script], capture_output=True, text=True,
                       encoding="utf-8", errors="replace",
                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    print((r.stdout or "") + (r.stderr or ""), flush=True)


def parse_args(argv):
    """解析命令行 → (ids, physics, suffix)。

    纯函数（不读 sys.argv、不改全局），方便单测。
    - 位置参数：模型 id（如 001）
    - --no-physics：跳过物理烘焙
    - --out-suffix VALUE：产物名后缀（ch90_<cid><suffix>.glb / ..._物理.glb）
    - --data-root VALUE：游戏数据根；这里只跳过它的值（由 parse_data_root 取）
    - 其他 --x：报错退出
    """
    ids, physics, suffix = [], True, ""
    i = 0
    while i < len(argv):
        a = argv[i]
        if a == "--no-physics":
            physics = False
        elif a == "--out-suffix":
            if i + 1 >= len(argv):
                raise SystemExit("--out-suffix 需要一个值")
            suffix = argv[i + 1]
            i += 1
        elif a == "--full-normal":
            pass
        elif a in ("--data-root", "--workspace-root", "--output-dir", "--subdir", "--char", "--tex-size"):
            if i + 1 >= len(argv):
                raise SystemExit(f"{a} 需要一个值")
            i += 1
        elif a.startswith("--"):
            raise SystemExit("未知参数：%s" % a)
        else:
            ids.append(a)
        i += 1
    return ids, physics, suffix


def parse_data_root(argv, default=DATA_ROOT_DEFAULT):
    """从命令行取 --data-root（纯函数；没给就用 default）。"""
    for i, a in enumerate(argv):
        if a == "--data-root":
            if i + 1 >= len(argv):
                raise SystemExit("--data-root 需要一个值")
            return argv[i + 1]
    return default


def parse_subdir(argv, default="0000"):
    for i, a in enumerate(argv):
        if a == "--subdir":
            if i + 1 >= len(argv):
                raise SystemExit("--subdir 需要一个值")
            return argv[i + 1]
    return default


def parse_char(argv, default="ch90"):
    for i, a in enumerate(argv):
        if a == "--char":
            if i + 1 >= len(argv):
                raise SystemExit("--char 需要一个值")
            return normalize_char_class(argv[i + 1])
    return default


def main(argv):
    ids, physics, suffix = parse_args(argv)
    if not ids:
        print("请提供至少一个模型 ID", file=sys.stderr)
        return 2
    data_root = parse_data_root(argv)
    workspace = argv[argv.index("--workspace-root") + 1] if "--workspace-root" in argv else ROOT
    output_dir = argv[argv.index("--output-dir") + 1] if "--output-dir" in argv else None
    subdir = parse_subdir(argv)
    char_cls = parse_char(argv)
    failed = []
    for cid in ids:
        print("=" * 70)
        print("转换 %s_%s" % (char_cls, cid))
        print("=" * 70)
        try:
            out_final = convert(cid, physics=physics, suffix=suffix, data_root=data_root,
                                workspace=workspace, output_dir=output_dir, subdir=subdir, char_cls=char_cls,
                                tex_size=int(argv[argv.index("--tex-size")+1]) if "--tex-size" in argv else 0,
                                full_normal="--full-normal" in argv)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            print(f"!! {char_cls}_{cid} 转换失败：{exc}", file=sys.stderr, flush=True)
            out_final = None
        if out_final:
            check(cid, out_final)
        else:
            failed.append(cid)
    print(f"完成 {len(ids) - len(failed)}/{len(ids)}，失败：{', '.join(failed) or '无'}", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
