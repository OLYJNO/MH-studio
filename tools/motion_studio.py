#!/usr/bin/env python3
"""动作工坊 · 模型转换（独立桌面程序）

双击 / 命令行运行：
    python tools/motion_studio.py            # 打开原生窗口
    python tools/motion_studio.py --no-window   # 只起本地服务（调试）

功能：
  1. 预览动作库、给动作起名字（界面由 motion.html 提供）
  2. **导入原模型 → 输出可预览的 .glb**：
     选一个含 .mod3 / .mrl3 / .tex 的原模型文件夹 → 调 convert.py 转成
     测试用模型/<模型名>/<模型名>.glb；还能导出动作库、载入预览。
  3. **浏览目录**：没有 pywebview 时用 /api/browse 在页面里选目录，代替原生对话框
  4. **预览选择的 GLB**：/api/file 读取授权范围内的模型和预览资源，
     /api/glb-info 只读 GLB 头，给出「部件数 / primitive / 贴图 / 动作 / 体积」

它只在 127.0.0.1 上起一个本地 HTTP 服务，再用 pywebview（WebView2）包一个
原生窗口，前端通过 /api/* 调后端，后端在进程内直接跑 convert.py。
没有 pywebview 时自动退化成「本地服务 + 系统浏览器」。
无窗口模式从终端显示的启动地址建立会话，自动化请求使用同一地址片段中的 Bearer 值。
"""

import argparse
import contextlib
import errno
import fnmatch
import glob
import hashlib
import hmac
import http.server
import io
import json
import math
import os
import re
import secrets
import shutil
import socket
import socketserver
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
from pathlib import Path
from studio_access import RequestError, StudioAccess, WorkshopRequest, dev_origin, local_path, static_path
import studio_legacy_worker

_SUBPROCESS_HIDDEN = ({"creationflags": subprocess.CREATE_NO_WINDOW}
                      if os.name == "nt" else {})

FROZEN = bool(getattr(sys, "frozen", False))
# 只读资源（dist / convert.py）：打包后位于 PyInstaller 的解压目录
BUNDLE = getattr(sys, "_MEIPASS", None) if FROZEN else os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
def _read_app_version():
    """程序版本只有一个来源：MH-studio/package.json（打包时一起嵌入 EXE）。"""
    here = Path(__file__).resolve()
    candidates = [here.parents[1] / "MH-studio" / "package.json", Path(BUNDLE) / "MH-studio" / "package.json",
                  Path(BUNDLE) / "package.json"]
    for path in candidates:
        try:
            value = str(json.loads(path.read_text(encoding="utf-8")).get("version") or "").strip()
            if value:
                return value
        except (OSError, ValueError, AttributeError):
            continue
    return "0.0.0"


APP_VERSION = _read_app_version()
# 构建标记：/api/ping 会带出来，用来确认浏览器/客户端连到的是不是刚打包的版本
BUILD_TAG = "v" + APP_VERSION


def _pick_data_dir():
    """可写数据目录（模型 / 解包 / 动作库）。

    开发时是项目根。打包后就是 exe 同级目录（MH-studio 自包含文件夹），
    模型、解包目录（MH/MHW 等）都落在这一层，便于整包拷走。
    """
    if not FROZEN:
        return BUNDLE
    return os.path.dirname(sys.executable)


DATA = _pick_data_dir()
ROOT = DATA
CONVERT = os.path.join(BUNDLE, "tools", "re_convert", "convert.py")
DIST = os.path.join(BUNDLE, "dist")


def _asset_dir(packaged_name, *source_parts):
    """交付包资源用新目录名（list/icons），源码工作区沿用历史目录名。"""
    if FROZEN:
        return os.path.join(DATA, packaged_name)
    packaged = os.path.join(DATA, packaged_name)
    return packaged if os.path.isdir(packaged) else os.path.join(DATA, *source_parts)


def _seed_tool_env():
    """把 Wilds 贴图转换的外部工具（chopper / texconv）路径写进环境变量。

    这两个是外部 exe，不在工坊 EXE 里，而是随工作区提供（源码为 参考用/，
    交付包为 list/；以及 .tmp/texconv/）。
    打包版里 __file__ 落在只读的 _MEIPASS，按 __file__ 推导找不到它们；这里在
    模块加载时把工作区里的路径塞进环境变量，子进程（内嵌 worker）继承即可。
    """
    chopper_dirs = ("list", "参考用") if FROZEN else ("参考用", "list")
    for var, rels in (
        ("MHW_TEX_CHOPPER", tuple(os.path.join(d, "Asterisk_MHWs_Tex_Chopper.exe")
                                  for d in chopper_dirs)),
        ("MHW_TEXCONV", (os.path.join("tools", "texconv", "texconv.exe"),
                         os.path.join(".tmp", "texconv", "texconv.exe"))),
    ):
        if os.environ.get(var):
            continue
        for rel in rels:
            candidate = os.path.join(DATA, rel)
            if os.path.isfile(candidate):
                os.environ[var] = candidate
                break


_seed_tool_env()
sys.path.insert(0, os.path.dirname(CONVERT))
from artifact_output import StateBusy, claim_output, file_lock as state_lock, publish_models, read_complete_glb, same_output, staging_dir
from preview_inputs import file_sha256, manifest_matches

# tools/re_rise 下的 pakx / pak_service —— 开发版直接用，打包版若没带就降级
RISE_TOOLS = os.path.join(BUNDLE, "tools", "re_rise")
if os.path.isdir(RISE_TOOLS) and RISE_TOOLS not in sys.path:
    sys.path.insert(0, RISE_TOOLS)
try:
    import pak_service
except Exception:      # noqa: BLE001
    pak_service = None
from wilds_layout import (ch90_inputs, ch90_source_dirs, find_mdf2,
                          has_cached_png, legacy_textures, missing_ch90_inputs,
                          normalize_char_class, resolve_stm_root)

try:
    import wwise_bank
except Exception:      # noqa: BLE001
    wwise_bank = None

# MHW chunk（chunkG*.bin）解包：tools/re_convert/mhw_chunk.py
try:
    import mhw_chunk
    mhw_chunk.set_search_dirs([DATA, BUNDLE, os.path.dirname(sys.executable)])
except Exception:      # noqa: BLE001
    mhw_chunk = None

APP_DATA = os.path.join(os.environ.get("APPDATA", os.path.expanduser("~")),
                        "MH-studio", "app_data")
NAMES_FILE = os.path.join(APP_DATA, "motion-names.json")
CONFIG_FILE = os.path.join(APP_DATA, "motion-studio.json")
PATH_FIELDS = {"game": "game-dir", "extract": "extract-dir", "model": "model-dir", "list": "list-path"}
# MHW / MHR 的目录走 /api/config（保持 /api/paths 的旧字段与测试不变）
GEN_PATH_FIELDS = {
    "mhw-game-dir": "read-dir", "mhw-extract-dir": "write-dir",
    "mhr-game-dir": "read-dir", "mhr-extract-dir": "write-dir", "mhr-list-path": "read-file",
}
CONFIG_FIELDS = {"dir", "model", *PATH_FIELDS.values(), *GEN_PATH_FIELDS,
                 "roam-keys", "roam-settings", "auto-update",
                 *(f"motion-lastdir:{mode}" for mode in ("cv-dir", "cv-out", "model"))}
MODEL_ROOT = os.path.join(DATA, "模型")          # 旧版模型目录（仅兼容读取，不再由导出写入）
TEXCACHE_ROOT = os.path.join(DATA, "texcache")   # MHWS 导出 GLB 时生成的贴图缓存（texcache/wilds/...）
AUDIO_ROOT = os.path.join(DATA, "audio")         # Wwise 音频解包试听输出（audio/<em>/...）
OUT_ROOT = os.path.join(DATA, "测试用模型")
# 转换产出的 GLB 默认落在这里（MH-studio/GLB），与 data/icons/list 资源及缓存目录分开
GLB_ROOT = os.path.join(DATA, "GLB")

MIME = {
    ".html": "text/html; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".mjs": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".glb": "model/gltf-binary",
    ".gltf": "model/gltf+json",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".svg": "image/svg+xml",
    ".ico": "image/x-icon",
    ".bin": "application/octet-stream",
    ".wasm": "application/wasm",
    ".wav": "audio/wav",
    ".ogg": "audio/ogg",
    ".mp3": "audio/mpeg",
}


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def reject_json_constant(value):
    raise ValueError(f"invalid JSON constant: {value}")


def read_state(path):
    try:
        with open(path, "rb") as f:
            raw = f.read()
    except FileNotFoundError:
        return {}, None
    state = json.loads(raw.decode("utf-8-sig"), parse_constant=reject_json_constant)
    if not isinstance(state, dict):
        raise ValueError("stored JSON must be an object")
    if path == NAMES_FILE and any(not isinstance(value, str) for value in state.values()):
        raise ValueError("stored aliases must be strings")
    return state, raw


def replace_state_bytes(path, raw):
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(dir=os.path.dirname(path), prefix=os.path.basename(path) + ".",
                                         suffix=".tmp", delete=False) as f:
            tmp = f.name
            f.write(raw)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if tmp and os.path.exists(tmp):
            os.unlink(tmp)


def save_state(path, before, raw, after):
    if after == before:
        return raw
    next_raw = json.dumps(after, ensure_ascii=False, indent=1, allow_nan=False).encode("utf-8")
    if raw is not None:
        replace_state_bytes(path + ".bak", raw)
    replace_state_bytes(path, next_raw)
    return next_raw


def merge_fields(state, changes):
    merged = state.copy()
    for key, value in changes.items():
        if value is None:
            merged.pop(key, None)
        else:
            merged[key] = value
    return merged


def names_etag(raw):
    return '"' + hashlib.sha256(raw if raw is not None else b"{}").hexdigest() + '"'


# ---------------------------------------------------------------- 模型检测 / 转换


def _inside(path, root):
    try:
        return Path(path).resolve().is_relative_to(root)
    except (OSError, ValueError, RuntimeError):
        return False


def _child_dir(path):
    return not (os.path.islink(path) or getattr(os.path, "isjunction", lambda _: False)(path))


def find_mod3(folder):
    """在一个目录（含一层子目录）里找 .mod3，返回绝对路径或 None。"""
    if not os.path.isdir(folder):
        return None
    scope = Path(folder).resolve()
    for depth in (0, 1):
        for dirpath, dirs, files in os.walk(folder):
            rel = os.path.relpath(dirpath, folder)
            levels = 0 if rel == "." else rel.count(os.sep) + 1
            if levels > depth:
                dirs[:] = []
                continue
            for name in sorted(files):
                candidate = os.path.join(dirpath, name)
                if name.lower().endswith(".mod3") and _inside(candidate, scope):
                    return candidate
            dirs[:] = [d for d in dirs if not d.startswith(".") and _child_dir(os.path.join(dirpath, d))]
    return None


def _probe(root, *rel):
    """检查相对路径是否存在；返回 "file" / "dir" / ""。"""
    try:
        target = root.joinpath(*rel)
    except (TypeError, ValueError):
        return ""
    if target.is_file():
        return "file"
    if target.is_dir():
        return "dir"
    return ""


def _glob_count(root, rel_dir, pattern):
    """统计 root/rel_dir 下匹配 pattern（小写）的文件数。"""
    base = root.joinpath(rel_dir) if rel_dir else root
    if not base.is_dir():
        return 0
    count = 0
    try:
        for item in base.iterdir():
            if item.is_file() and fnmatch.fnmatch(item.name.lower(), pattern):
                count += 1
    except OSError:
        return 0
    return count


def detect_game_dir(gen, directory):
    """检测一个目录是「游戏安装目录」还是「解包目录」（或都不是）。

    只做轻量只读探测（查标志文件 / 列一层目录），用于目录设置里的即时反馈，
    不做 chunkG*.bin / re_chunk_*.pak 的整包扫描（那是「扫描」按钮的事）。
    """
    gen = str(gen or "").strip().lower()
    directory = str(directory or "").strip()
    if not directory:
        return {"ok": False, "gen": gen, "error": "目录为空"}
    root = Path(directory)
    try:
        root = root.resolve()
    except (OSError, ValueError, RuntimeError):
        return {"ok": False, "gen": gen, "path": directory, "error": "路径无法解析"}
    if not root.is_dir():
        return {"ok": False, "gen": gen, "path": str(root), "error": "目录不存在或不是文件夹"}

    markers = []
    if gen == "mhw":
        n_chunk = _glob_count(root, "chunk", "chunkg*.bin")
        game = n_chunk > 0
        if n_chunk:
            markers.append("chunk/chunkG*.bin × %d" % n_chunk)
        if _probe(root, "MonsterHunterWorld.exe") == "file":
            markers.append("MonsterHunterWorld.exe")
        extract = False
        for rel in (("chunk", "em"), ("chunk", "ec"), ("em",), ("ec",)):
            if _probe(root, *rel) == "dir":
                extract = True
                markers.append("/".join(rel))
        hint_game = "这是 MHW 游戏目录（含 chunk 分卷）"
        hint_extract = "这是 MHW 解包目录（含 chunk/em、chunk/ec）"
        hint_none = "没找到 chunk/chunkG*.bin（游戏目录）或 chunk/em、chunk/ec（解包目录）"
    elif gen in ("mhr", "mhws"):
        paks = _glob_count(root, "", "re_chunk_*.pak")
        game = paks > 0
        if paks:
            markers.append("re_chunk_*.pak × %d" % paks)
        stm = _probe(root, "natives", "STM")
        extract = bool(stm)
        if stm:
            markers.append("natives/STM")
        label = "MHR" if gen == "mhr" else "MHWS"
        hint_game = f"这是 {label} 游戏目录（含 re_chunk_*.pak）"
        hint_extract = f"这是 {label} 解包目录（含 natives/STM）"
        hint_none = f"没找到 re_chunk_*.pak（游戏目录）或 natives/STM（解包目录）"
    else:
        return {"ok": False, "gen": gen, "path": str(root), "error": "未知的 gen"}

    if game and extract:
        verdict = "both"
    elif game:
        verdict = "game"
    elif extract:
        verdict = "extract"
    else:
        verdict = "none"

    if verdict == "both":
        hint = hint_game + "，同时也含解包结构"
    elif verdict == "game":
        hint = hint_game
    elif verdict == "extract":
        hint = hint_extract
    else:
        hint = hint_none

    return {"ok": True, "gen": gen, "path": str(root), "verdict": verdict,
            "game": game, "extract": extract, "markers": markers, "hint": hint}


def _drive_roots():
    """本地所有可用盘符根目录；不假设游戏只装在 C–H 盘。"""
    roots, _ = list_drives()
    out = []
    for item in roots:
        path = str(item.get("path") or "")
        if not path:
            continue
        if os.name == "nt":
            try:
                import ctypes
                # 只探测本地盘（固定磁盘 / U盘 / RAM 盘）；离线网络盘 isdir 可卡 20 秒以上。
                if ctypes.windll.kernel32.GetDriveTypeW(path) not in (2, 3, 6):
                    continue
            except Exception:      # noqa: BLE001 — 查询失败时保留盘符继续
                pass
        out.append(path)
    return out


def _steam_common_roots():
    """所有盘符上的常见 Steam 游戏目录，并补充 libraryfolders.vdf 指向的自定义库。"""
    roots = []
    seen = set()

    def add(path):
        key = os.path.normcase(os.path.abspath(path))
        if key not in seen:
            seen.add(key)
            roots.append(path)

    for drive in _drive_roots():
        for rel in (("SteamLibrary", "steamapps", "common"),
                    ("Steam", "steamapps", "common"),
                    ("Program Files (x86)", "Steam", "steamapps", "common"),
                    ("Program Files", "Steam", "steamapps", "common")):
            add(os.path.join(drive, *rel))
        for rel in (("Steam", "steamapps", "libraryfolders.vdf"),
                    ("Program Files (x86)", "Steam", "steamapps", "libraryfolders.vdf"),
                    ("Program Files", "Steam", "steamapps", "libraryfolders.vdf")):
            try:
                text = Path(os.path.join(drive, *rel)).read_text(
                    encoding="utf-8", errors="replace")[:200000]
            except OSError:
                continue
            for match in re.finditer(r'"path"\s+"([^"]+)"', text):
                library = match.group(1).replace("\\\\", "\\")
                add(os.path.join(library, "steamapps", "common"))
    return roots


def auto_detect_game_dir(gen):
    """自动在所有盘符的常见 Steam 安装位置查找游戏目录，返回候选列表。"""
    gen = str(gen or "").strip().lower()
    names = {
        "mhw": ["Monster Hunter World", "MonsterHunterWorld"],
        "mhr": ["MonsterHunterRise", "Monster Hunter Rise"],
        "mhws": ["MonsterHunterWilds", "Monster Hunter Wilds"],
    }.get(gen, [])
    if not names:
        return {"ok": False, "gen": gen, "error": "未知 gen"}
    roots = _steam_common_roots()
    found = []
    seen = set()
    for root in roots:
        if not os.path.isdir(root):
            continue
        for name in names:
            path = os.path.join(root, name)
            if not os.path.isdir(path):
                continue
            r = detect_game_dir(gen, path)
            if r.get("ok") and r.get("game"):
                key = str(Path(path).resolve()).lower()
                if key in seen:
                    continue
                seen.add(key)
                found.append({"path": str(Path(path).resolve()),
                              "verdict": r["verdict"], "hint": r["hint"]})
    return {"ok": True, "gen": gen, "count": len(found), "candidates": found}


def default_extract_dir(gen):
    """默认解包目录：程序数据目录下的 MH/<GEN>（如 MH-studio/MH/MHW）。"""
    gen = str(gen or "").strip().lower()
    if gen not in ("mhw", "mhr", "mhws"):
        return ""
    return os.path.join(DATA, "MH", gen.upper())


def detect_folder(folder):
    """扫描目录，返回可转换性信息。"""
    mod3 = find_mod3(folder)
    if not mod3:
        return {"ok": False, "mod3": None,
                "reason": "没找到 .mod3（原模型一般在 .../00/mod/ 下，或模型文件夹根目录）"}
    base = os.path.dirname(mod3)
    n_mrl3 = sum(1 for f in os.listdir(base) if f.lower().endswith(".mrl3"))
    n_tex = sum(1 for f in os.listdir(base) if f.lower().endswith(".tex"))
    n_texpng = sum(1 for f in os.listdir(base)
                   if f.lower().endswith(".tex.png") or f.lower().endswith(".png"))
    name = os.path.splitext(os.path.basename(mod3))[0]
    return {
        "ok": True,
        "mod3": mod3,
        "name": name,
        "dir": base,
        "mrl3": n_mrl3,
        "tex": n_tex,
        "texPng": n_texpng,
        "defaultOut": os.path.join(OUT_ROOT, name, name + ".glb"),
        "defaultMotionDir": os.path.join(OUT_ROOT, name, "motions"),
    }


def list_models():
    """列出 模型/ 下所有可导入的原模型（.mod3）。"""
    out = []
    if not os.path.isdir(MODEL_ROOT):
        return out
    scope = Path(MODEL_ROOT).resolve()
    for dirpath, dirs, files in os.walk(MODEL_ROOT):
        dirs[:] = [d for d in dirs if not d.startswith(".") and _child_dir(os.path.join(dirpath, d))]
        for name in files:
            path = os.path.join(dirpath, name)
            if name.lower().endswith(".mod3") and _inside(path, scope):
                out.append({"mod3": path,
                            "name": os.path.splitext(name)[0]})
    out.sort(key=lambda m: m["name"])
    return out


_TOOL_PYTHON = None
_TOOL_PYTHON_READY = False


def _python_has_deps(exe):
    try:
        probe = subprocess.run(
            [exe, "-c", "import numpy, PIL"], cwd=DATA,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=15,
            **_SUBPROCESS_HIDDEN,
        )
        return probe.returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def tool_python():
    """离线转换脚本（convert.py / convert_batch.py 等）需要 numpy + PIL。

    工坊本身可能用无依赖的另一个 Python 启动（例如系统默认 Python 没有 numpy），
    这里探测当前解释器，找不到时按常见安装位置找一个带依赖的解释器。
    """
    global _TOOL_PYTHON, _TOOL_PYTHON_READY
    if _TOOL_PYTHON_READY:
        return _TOOL_PYTHON
    _TOOL_PYTHON_READY = True
    _TOOL_PYTHON = sys.executable
    if FROZEN:
        return _TOOL_PYTHON
    try:
        import importlib.util
        if importlib.util.find_spec("numpy") is not None and importlib.util.find_spec("PIL") is not None:
            return _TOOL_PYTHON
    except (ImportError, ValueError):
        pass
    candidates = []
    for key in ("MHW_STUDIO_PYTHON", "WORKSHOP_PYTHON"):
        if value := os.environ.get(key):
            candidates.append(value)
    home = Path.home()
    version_dir = home / ".workbuddy" / "binaries" / "python" / "versions"
    try:
        candidates.extend(str(p) for p in sorted(version_dir.glob("*/python.exe"), reverse=True))
    except OSError:
        pass
    try:
        listed = subprocess.run(["py", "-0p"], capture_output=True, text=True,
                                encoding="utf-8", errors="replace", timeout=10,
                                **_SUBPROCESS_HIDDEN)
        for line in (listed.stdout or "").splitlines():
            m = re.search(r"([A-Za-z]:\\.*?python(?:\.exe)?)\s*$", line.strip(), re.I)
            if m:
                candidates.append(m.group(1).strip())
    except (OSError, subprocess.TimeoutExpired):
        pass
    for name in ("python", "python3"):
        if found := shutil.which(name):
            candidates.append(found)
    local = os.environ.get("LOCALAPPDATA")
    if local:
        candidates.extend(glob.glob(os.path.join(local, "Programs", "Python", "Python3*", "python.exe")))
    seen = {os.path.normcase(sys.executable)}
    for candidate in candidates:
        try:
            if not os.path.isfile(candidate):
                continue
            key = os.path.normcase(str(Path(candidate).resolve()))
        except OSError:
            continue
        if key in seen:
            continue
        seen.add(key)
        if _python_has_deps(candidate):
            _TOOL_PYTHON = candidate
            try:
                _diag(f"tool python -> {candidate}")
            except Exception:      # noqa: BLE001
                pass
            return _TOOL_PYTHON
    return _TOOL_PYTHON


def utf8_env():
    """子进程统一 UTF-8：避免 Windows 管道默认 GBK 造成乱码/UnicodeEncodeError。"""
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    return env


def run_convert(args, cwd=None):
    """跑 convert.py，返回 (returncode, 合并的 stdout+stderr)。

    frozen（单文件 exe）下 sys.executable 是工坊自己，不能再当 python 用，
    所以走「exe --internal-convert <convert.py> ...」，由 main() 分派到
    convert.main() —— 这样只需要一个 exe。
    """
    cwd = cwd or DATA
    if FROZEN:
        cmd = [sys.executable, "--internal-convert", CONVERT] + args
    else:
        cmd = [tool_python(), "-X", "utf8", CONVERT] + args
    try:
        proc = subprocess.run(
            cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace", env=utf8_env(),
            **_SUBPROCESS_HIDDEN,
        )
        return proc.returncode, proc.stdout or ""
    except Exception as exc:
        return -1, f"启动 convert.py 失败：{exc}"


_CONVERT_MODULE = None


def _write_anim_spec_file(specs):
    """把 --anim 规格写到临时文件，返回文件路径。

    Windows 命令行有 32 KB 上限：全选 em124 的 700+ 段动作直接拼进 argv 会触发
    `[WinError 206] 文件名或扩展名太长`。规格一多就改成 `--anim-file` 走文件。
    """
    specs = [str(s).strip() for s in (specs or []) if str(s).strip()]
    if not specs:
        return ""
    fd, path = tempfile.mkstemp(prefix="studio-anim-", suffix=".txt")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write("\n".join(specs) + "\n")
    except Exception:
        try:
            os.unlink(path)
        except OSError:
            pass
        raise
    return path


def _anim_spec_args(specs):
    """返回用于 convert.py 的动作参数片段（list）。规格多时走 --anim-file。"""
    specs = [str(s).strip() for s in (specs or []) if str(s).strip()]
    if not specs:
        return [], ""
    if len(specs) > 40:
        path = _write_anim_spec_file(specs)
        return ["--anim-file", path], path
    # argparse 的 --anim 是单值 action=append；每个动作必须各自带一个
    # --anim。把多个规格接在单个 --anim 后会被当成未知位置参数
    # （2~40 段的环境生物动作就会中招）。
    args = []
    for spec in specs:
        args += ["--anim", spec]
    return args, ""


def _log_tail(log):
    """取日志最后一段有内容的行，塞进错误消息，免得用户只看到「退出码 N」。"""
    lines = [ln.strip() for ln in (log or "").splitlines() if ln.strip()]
    if not lines:
        return ""
    return "：%s" % lines[-1][:300]


def _load_convert():
    """把内嵌的 convert.py 当普通模块加载（只加载一次）。

    frozen 下 CONVERT 在 PyInstaller 的解压目录里，用 importlib 按路径加载，
    不走 `import convert`（避免和 `--internal-convert` 分支的模块名混淆）。
    """
    global _CONVERT_MODULE
    if _CONVERT_MODULE is None:
        import importlib.util
        sys.path.insert(0, os.path.dirname(CONVERT))
        spec = importlib.util.spec_from_file_location("_studio_convert", CONVERT)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _CONVERT_MODULE = mod
    return _CONVERT_MODULE


def _run_convert_json_inproc(args):
    """frozen 下不 spawn 自己，直接调用 convert 的解析函数拿返回值。

    为什么必须这样：onefile exe 再 spawn 自身时，子进程的 stdout 是 **0 字节**
    （`--inspect` 的 JSON 和 stderr 全丢），工坊只会报「解析模型失败 / 没有输出」。
    而 inspect 的结果本来就有结构化返回值，不经过 stdout 更稳、也省掉每次 2 秒的解压。

    args 与命令行形态一致：[mod3, "--inspect"] 或 [mod3, "--inspect-motions", "--lmt", path]。
    """
    try:
        convert = _load_convert()
    except Exception as exc:
        return None, f"加载转换模块失败：{exc}"
    try:
        log = io.StringIO()
        if "--inspect-motions-all" in args:
            with contextlib.redirect_stdout(log):
                info = convert.inspect_motions_all(args[0])
            return info, log.getvalue()
        if "--inspect-motions" in args:
            lmt = ""
            if "--lmt" in args:
                i = args.index("--lmt")
                lmt = args[i + 1] if i + 1 < len(args) else ""
            if not lmt:
                lmt = convert.default_lmt_for(args[0])
            if not lmt:
                return None, "no lmt found"
            with contextlib.redirect_stdout(log):
                info = convert.inspect_motions(lmt)
            return info, log.getvalue()
        with contextlib.redirect_stdout(log):
            info = convert.inspect_model(args[0], include_face=True)
        return info, log.getvalue()
    except Exception:
        import traceback
        return None, traceback.format_exc()


def _diag(msg):
    """诊断日志：把 inspect / 子进程调用情况写到 app_data，排查「没有输出」用。

    只在 run_convert_json 里调用；失败不影响主流程。
    """
    try:
        os.makedirs(APP_DATA, exist_ok=True)
        with open(os.path.join(APP_DATA, "studio-diag.log"), "a",
                  encoding="utf-8") as f:
            f.write(time.strftime("[%H:%M:%S] ") + msg + "\n")
    except Exception:
        pass


def run_convert_json(args, cwd=None):
    """跑 convert.py 的 --inspect / --inspect-motions，返回解析好的 JSON。

    这两个模式把内部日志写到 stderr、只在 stdout 留一行 JSON，所以这里
    必须**分开**捕获（run_convert 是合并的，会把日志混进 JSON 里）。
    frozen 下直接同进程调用（见 `_run_convert_json_inproc`），不 spawn 自身。
    """
    _diag(f"run_convert_json frozen={FROZEN} meipass={getattr(sys, '_MEIPASS', None)} "
          f"args={args!r}")
    if FROZEN:
        info, err = _run_convert_json_inproc(list(args))
        _diag(f"  inproc -> ok={bool(info)} err={(err or '')[:300]!r}")
        return info, err
    cwd = cwd or DATA
    cmd = [tool_python(), "-X", "utf8", CONVERT] + args
    try:
        proc = subprocess.run(
            cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, encoding="utf-8", errors="replace", env=utf8_env(),
            **_SUBPROCESS_HIDDEN,
        )
    except Exception as exc:
        _diag(f"  subproc start failed: {exc}")
        return None, f"启动 convert.py 失败：{exc}"
    out = (proc.stdout or "").strip()
    stderr = proc.stderr or ""
    _diag(f"  subproc rc={proc.returncode} out={len(out)} err={len(stderr)}")
    info = None
    for line in reversed(out.splitlines()):
        line = line.strip()
        if line.startswith("{"):
            try:
                info = json.loads(line)
                break
            except json.JSONDecodeError:
                continue
    if proc.returncode:
        if info is None and not stderr:
            stderr = out
        if not info or info.get("ok") is not False:
            info = {"ok": False, "error": f"转换检查异常退出（退出码 {proc.returncode}）"}
        return {**info, "exitCode": proc.returncode}, stderr
    if info and type(info.get("ok")) is bool:
        return info, stderr
    return None, (stderr or out or "没有输出")


def list_drives():
    """本地可用的盘符（Windows）+ 常用位置。选择器顶部用它们一键跳转。

    以前选择器只能从固定起点一路「上级」，到盘符根就卡住了，
    想切到别的盘必须先手动改模型目录 —— 这里补上。

    注意：不要逐个盘符调用 os.path.isdir 探测——网络盘/光驱/读卡器会各卡
    数秒。用 GetLogicalDrives() 位掩码是瞬时的。
    """
    roots = []
    if os.name == "nt":
        mask = 0
        try:
            import ctypes
            mask = ctypes.windll.kernel32.GetLogicalDrives()
        except Exception:
            mask = 0
        if mask:
            for i, ch in enumerate("ABCDEFGHIJKLMNOPQRSTUVWXYZ"):
                if mask & (1 << i):
                    roots.append({"name": ch + ":\\", "path": ch + ":\\"})
        else:
            for ch in "CDEFGHIJKLMNOPQRSTUVWXYZ":
                p = ch + ":\\"
                try:
                    if os.path.isdir(p):
                        roots.append({"name": p, "path": p})
                except OSError:
                    pass
    else:
        roots.append({"name": "/", "path": "/"})
    # 选择器只保留盘符快捷跳转；模型目录/工坊目录/用户目录快捷项已移除。
    return roots, []


def list_dirs(path, exts=None):
    """列出目录下的子目录（不含隐藏项），供「浏览…」目录选择器使用。

    exts: 需要一并列出的文件扩展名（如模型浏览传 (".glb", ".gltf")）。
    只列目录、不预扫 .mod3：模型目录动辄上万文件，逐个 walk 会让对话框卡住
    （用户选完目录后 /api/detect 会做一次真正的扫描）。
    """
    if not path:
        path = MODEL_ROOT
    # 允许用户直接粘贴带引号/正斜杠的路径
    path = path.strip().strip('"').strip("'")
    full = os.path.abspath(path)
    roots, places = list_drives()
    if not os.path.isdir(full):
        return {"ok": False, "dir": full, "reason": "目录不存在",
                "roots": roots, "places": places}
    try:
        names = sorted(os.listdir(full), key=str.lower)
    except OSError as exc:
        return {"ok": False, "dir": full, "reason": str(exc)}
    dirs = []
    files = []
    wanted = tuple(e.lower() for e in exts) if exts else ()
    for name in names:
        if name.startswith("."):
            continue
        sub = os.path.join(full, name)
        if os.path.isdir(sub):
            dirs.append({"name": name, "path": sub})
        elif wanted and os.path.splitext(name)[1].lower() in wanted:
            try:
                size = os.path.getsize(sub)
            except OSError:
                size = 0
            files.append({"name": name, "path": sub, "size": size})
    parent = os.path.dirname(full)
    if parent == full:  # 盘符根，没有上级
        parent = ""
    return {"ok": True, "dir": full, "parent": parent, "dirs": dirs, "files": files,
            "roots": roots, "places": places}


def glb_info(path):
    """只读 GLB 的 JSON chunk，返回部件/贴图/动作统计（不解析二进制数据）。"""
    try:
        size = os.path.getsize(path)
        with open(path, "rb") as f:
            head = f.read(20)
            if len(head) < 20 or head[:4] != b"glTF":
                return {"ok": False, "reason": "不是 GLB（magic 不匹配）"}
            jlen = struct.unpack_from("<I", head, 12)[0]
            raw = f.read(jlen)
        g = json.loads(raw.decode("utf-8"))
        meshes = g.get("meshes", [])
        prims = sum(len(m.get("primitives", [])) for m in meshes)
        anims = g.get("animations", [])
        return {
            "ok": True,
            "path": os.path.abspath(path),
            "bytes": size,
            "meshes": len(meshes),
            "primitives": prims,
            "nodes": len(g.get("nodes", [])),
            "materials": len(g.get("materials", [])),
            "images": len(g.get("images", [])),
            "animations": len(anims),
            "animationNames": [a.get("name") for a in anims],
        }
    except Exception as exc:
        return {"ok": False, "reason": str(exc)}


# 允许通过 /api/file 读取的扩展名（预览用；不做成任意文件读取）
PREVIEW_EXTS = (".glb", ".gltf", ".bin", ".png", ".jpg", ".jpeg", ".webp",
    ".json", ".wav", ".ogg", ".mp3")


# ---------------------------------------------------------------- HTTP 服务


def audio_banks_for(list_path, em):
    """从 list 索引里挑出某只怪的 .sbnk（Wwise bank）。"""
    info, err = build_enemy_index(list_path)
    if err:
        return None, err
    files = info["by_em"].get((em or "").lower(), [])
    return [f for f in files if ".sbnk." in f.lower()], None


def audio_list_item(path, directory):
    return {"path": path, "name": os.path.basename(path),
            "rel": os.path.relpath(path, directory), "bytes": os.path.getsize(path)}


def audio_list(directory):
    out = []
    if not directory or not os.path.isdir(directory):
        return out
    scope = Path(directory).resolve()
    for r, dirs, fs in os.walk(directory):
        dirs[:] = [d for d in dirs if _child_dir(os.path.join(r, d))]
        for f in fs:
            if f.lower().endswith(".wav"):
                p = os.path.join(r, f)
                if not _inside(p, scope):
                    continue
                out.append(audio_list_item(p, directory))
    out.sort(key=lambda a: a["rel"].lower())
    return out


def _motion_flags(data):
    """从请求体里取动画处理开关。

    stripRootRot: 去掉 root 旋转（转向不再原地拧，参考 MHR 的做法）
    lockHipY:     锁定 Hip 的 Y（四足共面，代价是高度变化消失）
    keepRootMotion: 保留 root 位移（世界坐标移动）。默认**原地播放**，位移型动作
                    （走/跑/飞/冲刺）的 root 位移是世界坐标、单段就 4~8 米、跨段还会
                    累积到几十米，保留会让模型飞出视野 —— 所以默认剥根（原地）。
    """
    flags = []
    if data.get("keepRootMotion"):
        flags.append("--keep-root-motion")
    if data.get("stripRootRot"):
        flags.append("--strip-root-rot")
    if data.get("lockHipY"):
        flags.append("--lock-hip-y")
    return flags


def ch90_output_name(cid, name=""):
    """把用户填的文件名规范成模型目录下的安全基名（不带 .glb）。空值回落 ch90_<cid>。"""
    raw = str(name or "").strip()
    if not raw:
        return "ch90_%s" % cid
    base = raw[:-4].rstrip() if raw.lower().endswith(".glb") else raw
    if not base:
        raise ValueError("文件名不能为空")
    if len(base) > 100:
        raise ValueError("文件名过长（最多 100 个字符）")
    if any(ch in base for ch in '\\/:*?"<>|') or any(ord(ch) < 32 for ch in base):
        raise ValueError('文件名不能包含 \\ / : * ? " < > | 或控制字符')
    if base in (".", "..") or base.startswith(" ") or base.endswith((".", " ")):
        raise ValueError("文件名首尾不能是空格或点")
    reserved = re.compile(r"^(?:CON|PRN|AUX|NUL|CONIN\$|CONOUT\$|(?:COM|LPT)[1-9¹²³])$", re.I)
    if reserved.fullmatch(base.split(".")[0].rstrip()):
        raise ValueError("文件名不能使用系统保留名")
    return base


def default_model_name(em, variant="", cid=""):
    """默认导出名 = 怪物编号（基础个体 em0001；变体 em0002_50；环境生物 ec001_00）。"""
    em = str(em or "").strip().lower()
    variant = str(variant or "").strip()
    if em:
        if em.startswith("ec"):
            return "%s_%s" % (em, variant or "00")
        if variant and variant != "00":
            return "%s_%s" % (em, variant)
        return em
    return "ch90_%s" % cid if cid else ""


def _ch90_stem(cid, subdir, char_cls="ch90"):
    subdir = str(subdir or "0000")
    prefix = "%s_%s" % (normalize_char_class(char_cls), cid)
    return prefix if subdir == "0000" else "%s_%s" % (prefix, subdir)


def _raw_ch90_sources(cid, root, subdir, char_cls="ch90"):
    """解包目录里有没有足够原料让 prep_ch90 现场生成材质/贴图。"""
    try:
        dirs = ch90_source_dirs(cid, root, subdir, char_cls)
    except Exception:            # noqa: BLE001
        return False, False
    has_mdf = find_mdf2(root, cid, subdir, char_cls) is not None
    has_tex = any(d.is_dir() and any(d.glob("*.tex.*")) for d in (dirs["stream_tex"], dirs["art_tex"]))
    return has_mdf, has_tex


def ch90_convert_state(cid, extract_dir="", check_path=None, name="", subdir="0000", em="", variant="",
                       char_cls="ch90"):
    """检查 ch90_<cid> 能否跑 convert_batch（以及缺的前置能否自动准备）。

    convert_batch 直接需要：Art/streaming 两侧 mesh、`.tmp/mdf_<cid>_v66.json`
    材质 JSON、`texcache/wilds/ch90_<cid>_textures` 贴图目录。缺材质/贴图时，只要
    解包目录里有 mdf2 与 tex，prep_ch90 会现场生成（`canPrep`）。
    """
    cid = str(cid or "").strip()
    subdir = str(subdir or "0000").strip()
    if not cid.isascii() or not cid.isdigit():
        return {"ok": False, "error": "id 应该是数字，如 001"}
    if not subdir.isdigit() or len(subdir) != 4:
        return {"ok": False, "error": "变体目录应该是 4 位数字，如 0000 / 5000"}
    try:
        char_cls = normalize_char_class(char_cls)
    except ValueError as exc:
        return {"ok": False, "error": str(exc)}
    if pak_service is None:
        return {"ok": False, "error": "缺少 Wilds 目录布局模块"}
    try:
        fallback = default_model_name(em, variant or subdir[:2]) or _ch90_stem(cid, subdir, char_cls)
        output_base = ch90_output_name(cid, name or fallback)
        root = Path(_pak_extract_root(extract_dir or _cfg_extract())).resolve()
        inputs = ch90_inputs(cid, root, DATA, subdir, char_cls)
        if check_path:
            # 只校验用户目录里的输入（Art/streaming mesh、chain）；mdf / 贴图目录
            # 是工坊内部工作区（DATA/.tmp、DATA/texcache），由 DATA 根统一授权，
            # 不能走 require（否则「路径未授权」直接把可转换的模型判死）。
            check_path(str(root), "read-dir")
            for key in ("art", "stream", "chain"):
                check_path(str(inputs[key]), "read-file")
        missing = missing_ch90_inputs(inputs, root)
    except (OSError, ValueError) as exc:
        return {"ok": False, "error": str(exc)}
    has_mdf2, has_tex = _raw_ch90_sources(cid, root, subdir, char_cls)
    can_prep = not missing
    if missing:
        prep_ok = True
        if "材质 JSON" in missing and not has_mdf2:
            prep_ok = False
        if "贴图不完整" in missing and not _textures_tool_ready():
            prep_ok = False
        if "贴图目录" in missing and not (has_cached_png(legacy_textures(DATA, inputs))
                                      or (has_tex and _textures_tool_ready())):
            prep_ok = False
        can_prep = prep_ok
    stem = _ch90_stem(cid, subdir, char_cls)
    return {"ok": True, "id": cid, "char": char_cls, "subdir": subdir, "ready": not missing, "missing": missing,
            "canPrep": can_prep, "hasRawMdf": has_mdf2, "hasRawTex": has_tex,
            "dataRoot": str(root), "hasPhysicsInput": inputs["chain"].is_file(),
            "name": output_base, "out": os.path.join(GLB_ROOT, output_base + ".glb")}


def _textures_tool_ready():
    try:
        import convert_textures
        return bool(convert_textures.available())
    except Exception:            # noqa: BLE001
        return False


def run_convert_ch90(cid, data_root, output_dir, subdir="0000", char_cls="ch90", *, tex_size=0, full_normal=False):
    """跑 convert_batch.py <cid> [--subdir 5000]，返回 (code, log)。

    frozen 下走内嵌 worker（wildsBatch），否则 spawn 独立 Python。
    """
    args = [str(cid), "--data-root", str(data_root), "--workspace-root", DATA,
            "--output-dir", os.fspath(output_dir), "--subdir", str(subdir or "0000"),
            "--char", normalize_char_class(char_cls)]
    if tex_size:
        args += ["--tex-size", str(tex_size)]
    if full_normal:
        args.append("--full-normal")
    try:
        if FROZEN:
            proc = studio_legacy_worker.run_frozen_worker(
                sys.executable, ROOT, "wildsBatch", args, timeout=3600)
            return proc.returncode, (proc.stdout or "") + (proc.stderr or "")
        script = os.path.join(RISE_TOOLS, "convert_batch.py")
        if not os.path.isfile(script):
            return -1, "找不到 convert_batch.py"
        proc = subprocess.run(
            [tool_python(), "-X", "utf8", script] + args, cwd=ROOT,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace", env=utf8_env(),
            **_SUBPROCESS_HIDDEN)
        return proc.returncode, proc.stdout or ""
    except Exception as exc:            # noqa: BLE001
        return -1, "启动 convert_batch.py 失败：%s" % exc


def _legacy_source_tool(script, args, timeout=600):
    return subprocess.run([tool_python(), "-X", "utf8", "-B", os.path.join(RISE_TOOLS, script), *map(str, args)],
                          cwd=ROOT, capture_output=True, encoding="utf-8", errors="replace",
                          env=utf8_env(), timeout=timeout, **_SUBPROCESS_HIDDEN)


def _legacy_conversion_capabilities():
    return studio_legacy_worker.capabilities(RISE_TOOLS, frozen=FROZEN)


def _legacy_tool(operation, args, timeout=600):
    if FROZEN:
        return studio_legacy_worker.run_frozen_worker(sys.executable, ROOT, operation, args, timeout=timeout)
    script, command = studio_legacy_worker.OPERATIONS[operation]
    return _legacy_source_tool(script, [command, *args], timeout=timeout)


def _require_legacy_conversion(kind, *operations):
    available = _legacy_conversion_capabilities()
    if not all(available[operation] for operation in operations):
        if FROZEN:
            raise RequestError(503, f"当前打包版未包含 {kind} 离线工具。请在项目根目录运行 python tools/motion_studio.py")
        raise RequestError(503, f"源码工作区缺少所请求的 {kind} 工具")


def _legacy_bake_info(candidate, *, mesh=False):
    document = read_complete_glb(candidate, mesh=mesh)
    animations = document.get("animations", [])
    last = animations[-1] if animations else {}
    info = last.get("extras", {}).get("legacyPhysics", {})
    if not info.get("rotationTracks") or not last.get("name"):
        raise ValueError("候选 GLB 缺少有效物理动作")
    return {"name": last["name"], **info}


def _retain_rise_geometry(model):
    read_complete_glb(model, mesh=True)
    root = Path(DATA).resolve() / ".tmp" / "preview"
    digest = file_sha256(model)
    output = root / "rise-geometry" / f"geometry-{digest}.glb"
    if not _inside(output, root):
        raise ValueError("几何预览缓存路径越界")
    if not output.is_file() or file_sha256(output) != digest:
        with staging_dir(output.parent) as work:
            candidate = work / "geometry.glb"
            shutil.copyfile(model, candidate)
            os.replace(candidate, output)
    return str(output)


def _cfg_extract():
    return _cfg_path("extract-dir")


def run_concat_anim(base, out, clips, fade=0.2, fps=60.0, extra_flags=None):
    """先 convert-mix 出多 clip glb（临时），再拼成一条连续动画。"""
    if FROZEN:
        return -1, "打包版不支持（需要 Python 环境）", {"stage": "prepare"}
    script = os.path.join(RISE_TOOLS, "concat_anim.py")
    if not os.path.isfile(script):
        return -1, "找不到 concat_anim.py：%s" % script, {"stage": "prepare"}
    stage = "prepare"
    try:
        if len(clips) < 2:
            raise ValueError("串联至少需要两段动作")
        if any(same_output(source, out) for source in (base, *(clip["mot"] for clip in clips))):
            raise ValueError("串联输出不能覆盖基底或动作输入")
        base_count = len(read_complete_glb(base).get("animations", []))
        with staging_dir(Path(out).absolute().parent) as work:
            mixed, candidate = work / "multi.glb", work / "concat.glb"
            stage = "mix"
            code, log = run_export_anim(base, str(mixed), clips, extra_flags)
            if code != 0:
                return code, "convert-mix 失败：\n" + log[-2000:], {"stage": stage}
            # convert-mix 保留基底原来的动画并按请求顺序追加。
            animations = read_complete_glb(mixed).get("animations", [])
            if len(animations) != base_count + len(clips):
                raise ValueError("中间 GLB 的新增动画数与本次请求不符")
            indices = range(base_count, len(animations))
            segments = [{**clip, "animationIndex": i, "name": animations[i].get("name", "")}
                        for i, clip in zip(indices, clips)]
            stage = "concat"
            cmd = [tool_python(), "-X", "utf8", script, str(mixed), str(candidate),
                   "--clip-indices", ",".join(map(str, indices)),
                   "--fade", str(fade), "--fps", str(fps)]
            proc = subprocess.run(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  text=True, encoding="utf-8", errors="replace", env=utf8_env(),
                                  **_SUBPROCESS_HIDDEN)
            log = log[-1500:] + "\n--- concat ---\n" + (proc.stdout or "")
            if proc.returncode != 0:
                return proc.returncode, log, {"stage": stage}
            result = read_complete_glb(candidate)
            if len(result.get("animations", [])) != 1 or not result["animations"][0].get("channels"):
                raise ValueError("串联 GLB 缺少连续动作")
            duration = max(result["accessors"][sampler["input"]]["max"][0]
                           for sampler in result["animations"][0]["samplers"])
            if not math.isfinite(duration) or duration <= 0:
                raise ValueError("串联 GLB 的时长无效")
            details = {"stage": "complete", "segmentCount": len(segments), "segments": segments,
                       "durationSeconds": duration, "bytes": candidate.stat().st_size}
            stage = "publish"
            os.replace(candidate, out)
            return 0, log, details
    except (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError) as exc:
        return -1, f"串联失败：{exc}", {"stage": stage}


_ENEMY_INDEX = {}      # list 路径 -> {"sig", "by_em", "all_count"}


def _list_signature(path):
    try:
        st = os.stat(path)
    except OSError:
        return None
    return (st.st_size, int(st.st_mtime))


def _wilds_variant_of(rel, em):
    """从 Wilds 路径判断变体两位编号：0000→00、5000→50、Motion/.../50→50、_50_→50。"""
    low = (rel or "").replace("\\", "/").lower()
    parts = low.split("/")
    if "ch90" in parts:
        k = parts.index("ch90")
        if len(parts) > k + 3 and parts[k + 2].isdigit() and len(parts[k + 2]) == 4:
            return parts[k + 2][:2]
    if "ch91" in parts:
        # Wilds 的小型怪物主体使用 ch91/<3位编号>/<4位变体>/...；如
        # ch91/164/5000 对应 em1164 的 50（护鹭鹰龙）变体。
        k = parts.index("ch91")
        if len(parts) > k + 3 and parts[k + 2].isdigit() and len(parts[k + 2]) == 4:
            return parts[k + 2][:2]
    if "motion" in parts:
        k = parts.index("motion")
        if (len(parts) > k + 3 and parts[k + 1] == "enemy"
                and parts[k + 2] == em.lower() and parts[k + 3].isdigit()):
            return parts[k + 3][:2]
    m = re.search(r"(?<![0-9a-z])%s_(\d{2})(?=[_.])" % re.escape(em.lower()), low)
    if m:
        return m.group(1)
    return "00"


def build_enemy_index(list_path):
    """扫 MHWs.list，按 em 前缀归类；另有 by_key['em:变体'] 用于变体区分。"""
    if not list_path or not os.path.isfile(list_path):
        return None, "list 不存在：%s" % list_path
    sig = _list_signature(list_path)
    cached = _ENEMY_INDEX.get(list_path)
    if cached and cached["sig"] == sig:
        return cached, None

    by_em = {}
    by_key = {}
    total = 0
    t0 = time.time()
    with open(list_path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            s = line.strip().replace("\\", "/")
            if not s or "natives/" not in s:
                continue
            total += 1
            rel = s.split("natives/STM/", 1)[-1]
            em = None
            parts = rel.split("/")
            for part in parts:
                low = part.lower()
                if low.startswith("em") and len(low) >= 6 and low[2:6].isdigit():
                    em = low[:6]
                    break
            if em is None and "ch90" in parts:
                k = parts.index("ch90")
                if k + 1 < len(parts) and parts[k + 1].isdigit():
                    em = "em0" + parts[k + 1]
            if em is None and "ch91" in parts:
                # ch91/006→em1006、ch91/164→em1164；小型怪物主体模型原本没被
                # 归到 em 下，列表虽然显示了小怪，却拿不到它们的 ch91 mesh。
                k = parts.index("ch91")
                if k + 1 < len(parts) and parts[k + 1].isdigit():
                    em = "em1" + parts[k + 1].zfill(3)
            if em is None and "ch07" in parts:
                # 普通鹭鹰龙不是 ch91 的小怪：主体是 ch07/000/0000 的
                # ch07_000_0000.mesh（0000 同时带完整的 mdf2 与 streaming 贴图）。
                # 900/901/902 是鞍具/装备，0010~ 是其它姿态，不混入主体资源。
                k = parts.index("ch07")
                if (k + 2 < len(parts) and parts[k + 1] == "000"
                        and parts[k + 2] == "0000"):
                    em = "em1164"
            if em is None:
                continue
            by_em.setdefault(em, []).append(rel)
            variant = _wilds_variant_of(rel, em)
            by_key.setdefault("%s:%s" % (em, variant), []).append(rel)

    info = {"list": list_path, "sig": sig, "by_em": by_em, "by_key": by_key,
            "total": total, "secs": round(time.time() - t0, 1)}
    # 普通鹭鹰龙（em1164:00）使用 em1164:50 的动作回退，解包清单里也要
    # 带上这些 motlist（只补 50 的 Motion 目录，不把护鹭鹰龙的模型带进 00）。
    if "em1164:00" in by_key and "em1164:50" in by_key:
        prefix = "motion/enemy/em1164/50/"
        extra = [rel for rel in by_key["em1164:50"] if rel.lower().startswith(prefix)]
        have_key, have_em = set(by_key["em1164:00"]), set(by_em.get("em1164", []))
        for rel in extra:
            if rel not in have_key:
                by_key["em1164:00"].append(rel)
                have_key.add(rel)
            if rel not in have_em:
                by_em.setdefault("em1164", []).append(rel)
                have_em.add(rel)
    _ENEMY_INDEX[list_path] = info
    return info, None


_NAME_CACHE = {}


def _load_names(filename):
    """读 data/<filename> 的 names 表（mhw_enemies / mhw_ec / mhr_enemies）。"""
    path = os.path.join(DATA, "data", filename)
    try:
        st = os.stat(path)
    except OSError:
        return {}
    sig = (st.st_size, int(st.st_mtime))
    cached = _NAME_CACHE.get(filename)
    if cached and cached[0] == sig:
        return cached[1]
    try:
        with open(path, encoding="utf-8") as f:
            doc = json.load(f)
        names = doc.get("names") if isinstance(doc, dict) else None
        names = names if isinstance(names, dict) else {}
    except Exception:                 # noqa: BLE001
        names = {}
    _NAME_CACHE[filename] = (sig, names)
    return names


_SPECIES_CACHE = None


def _load_species():
    """读 data/species.json 的 em 编号 -> 物种映射（MHW / MHR 怪物表筛选用）。"""
    global _SPECIES_CACHE
    if _SPECIES_CACHE is not None:
        return _SPECIES_CACHE
    path = os.path.join(DATA, "data", "species.json")
    try:
        with open(path, encoding="utf-8") as f:
            doc = json.load(f)
        _SPECIES_CACHE = doc.get("species") if isinstance(doc, dict) else {}
    except Exception:                 # noqa: BLE001
        _SPECIES_CACHE = {}
    if not isinstance(_SPECIES_CACHE, dict):
        _SPECIES_CACHE = {}
    return _SPECIES_CACHE


_EM_NUM_RE = re.compile(r"^em(?:s)?(\d+)")


def species_of(em):
    """按怪物编号取物种（em001 / EM001_01 / ems003 都归一到数字编号）。"""
    em_l = str(em or "").strip().lower()
    m = _EM_NUM_RE.match(em_l)
    if not m:
        return ""
    if em_l.startswith("ems"):
        return "小型生物"
    return _load_species().get(str(int(m.group(1))), "")


def _icon_path(*parts):
    path = os.path.join(_asset_dir("icons", "模型", "icons"), *parts)
    return path if os.path.isfile(path) else ""


def _enemy_variant_from_id(enemy_id, em):
    m = re.match(r"^[A-Za-z]+\d+_(\d{2})(?:_|$)", str(enemy_id or ""))
    if m:
        return m.group(1)
    return "00"


_ENEMY_META = {}


def load_enemy_meta_all():
    """读 data/enemies.json，按 em 保留全部条目（同一编号下的变种也保留）。"""
    path = os.path.join(DATA, "data", "enemies.json")
    if not os.path.isfile(path):
        return {}
    try:
        st = os.stat(path)
        sig = (st.st_size, int(st.st_mtime))
        if _ENEMY_META.get("sig") == sig and _ENEMY_META.get("by_em") is not None:
            return _ENEMY_META["by_em"]
        with open(path, encoding="utf-8") as f:
            doc = json.load(f)
        by_em = {}
        for e in doc.get("enemies", []):
            em = str(e.get("em") or "").lower()
            if em:
                by_em.setdefault(em, []).append(e)
        _ENEMY_META.update(sig=sig, by_em=by_em)
        return by_em
    except Exception:                 # noqa: BLE001
        return {}


def load_enemy_meta():
    """兼容旧调用：按 em 取第一条。"""
    return {em: rows[0] for em, rows in load_enemy_meta_all().items() if rows}


def _wilds_icon_path(mm, em):
    eid = str(mm.get("enemyId") or "")
    if eid:
        hit = _icon_path("mhws", eid + ".png")
        if hit:
            return hit
    rel = mm.get("icon")
    if rel:
        rel = str(rel).replace("\\", "/")
        if rel.startswith("模型/icons/"):
            rel = rel[len("模型/icons/"):]
        elif rel.startswith("icons/"):
            rel = rel[len("icons/"):]
        hit = os.path.join(_asset_dir("icons", "模型", "icons"), *rel.split("/"))
        if os.path.isfile(hit):
            return hit
    hit = _icon_path("mhws", em.upper() + "_00_0.png")
    if hit:
        return hit
    return _icon_path(em + ".png")


def _kinds_of(files):
    kinds = {}
    for rel in files:
        m = re.search(r"\.([a-z0-9]+)\.", rel)
        k = m.group(1) if m else "other"
        kinds[k] = kinds.get(k, 0) + 1
    return dict(sorted(kinds.items(), key=lambda kv: (-kv[1], kv[0]))[:6])


def list_enemies(list_path):
    info, err = build_enemy_index(list_path)
    if err:
        return {"ok": False, "error": err}
    meta_all = load_enemy_meta_all()
    by_key = info.get("by_key", {})
    out = []
    for em, files in info["by_em"].items():
        entries = meta_all.get(em) or []
        seen = {}
        variants = []
        for mm in entries:
            variant = _enemy_variant_from_id(mm.get("enemyId"), em)
            n = seen.get(variant, 0)
            seen[variant] = n + 1
            # 同一个 em:variant 可能有多条数据，如雷甲龙♂/♀、盾突龙/家畜种。
            # 只为重复项追加序号，旧条目仍保持 em:variant 的 id 兼容提取。
            row_id = "%s:%s" % (em, variant) if n == 0 else "%s:%s:%d" % (em, variant, n)
            variants.append((variant, mm, row_id))
        if not variants:
            variants = [("00", {}, "%s:00" % em)]
        for variant, mm, row_id in variants:
            key_files = by_key.get("%s:%s" % (em, variant)) or files
            out.append({
                "id": row_id,
                "em": em,
                "variant": variant,
                "category": "env" if em.startswith("em5") else "monster",
                "files": len(key_files),
                "kinds": _kinds_of(key_files),
                "index": mm.get("index"),
                "enemyId": mm.get("enemyId") or em.upper() + "_00_0",
                "species": mm.get("species") or "",
                "name": mm.get("name") or "",
                "jpName": mm.get("jpName") or "",
                "icon": mm.get("icon") or "",
                "iconPath": _wilds_icon_path(mm, em),
                "defaultName": default_model_name(em, variant),
                "hasMeta": bool(mm),
            })
    out.sort(key=lambda e: (e["em"], e["variant"]))
    return {"ok": True, "count": len(out), "total": info["total"],
            "secs": info["secs"], "enemies": out}


def enemy_files(list_path, em, kinds=None, kind_filter="", variant=""):
    info, err = build_enemy_index(list_path)
    if err:
        return {"ok": False, "error": err}
    em_l = (em or "").lower()
    variant = str(variant or "").strip()
    files = info.get("by_key", {}).get("%s:%s" % (em_l, variant)) if variant else None
    if not files:
        files = info["by_em"].get(em_l, [])
    ks = [k.lower() for k in (kinds or []) if k]
    if not ks and kind_filter:
        ks = [kind_filter.lower()]
    if ks:
        files = [r for r in files
                 if any(("." + k + ".") in r.lower() for k in ks)]
    return {"ok": True, "em": em, "variant": variant, "count": len(files),
            "files": ["natives/STM/" + r for r in files]}


def _pick_mesh(results):
    """从提取结果里挑出模型文件（.mesh.）的绝对路径。

    一只怪的文件里既有本体模型（Art/Model/Character/ch90/... ）也有 VFX
    网格（Art/VFX/Mesh/Enemy/... 比如火球），优先返回本体那个。
    """
    meshes = []
    for r in results:
        if not r.get("ok"):
            continue
        out = r.get("out") or ""
        if ".mesh." in out.lower():
            meshes.append(out)
    # 优先任意 chXX 的 0000（主体），再退到 chXX 其它变体，最后才拿 VFX 网格
    for m in meshes:
        n = m.replace("\\", "/").lower()
        if "/art/model/character/ch" in n and "_0000." in n:
            return m
    for m in meshes:
        if "/art/model/character/ch" in m.replace("\\", "/").lower():
            return m
    return meshes[0] if meshes else ""


# ---------------------------------------------------------------- MHW / MHR 解包

_MHR_INDEX = {}        # list 路径 -> {"sig", "by_em", "total", ...}
_MHR_KINDS = ("mesh", "mdf2", "tex", "motlist", "motbank", "chain", "pfb", "user", "col")


def mhr_kind_of(path):
    """MHR 文件类型分类（按 RE 文件名里的类型段，如 .mesh.2109148288）。"""
    low = (path or "").lower()
    if ".mesh." in low or low.endswith(".mesh"):
        return "mesh"
    if ".mdf2." in low or low.endswith(".mdf2"):
        return "mdf2"
    if ".tex." in low or low.endswith(".tex"):
        return "tex"
    if ".motlist." in low or low.endswith(".motlist"):
        return "motlist"
    if ".motbank." in low or low.endswith(".motbank"):
        return "motbank"
    if ".chain." in low or ".chain2." in low or ".chain3." in low or low.endswith((".chain", ".chain2")):
        return "chain"
    if ".pfb." in low or low.endswith(".pfb"):
        return "pfb"
    if ".user." in low or low.endswith(".user"):
        return "user"
    if ".col." in low or low.endswith(".col"):
        return "col"
    return "other"


def build_mhr_enemy_index(list_path):
    """解析 mhrisePC.list / MHR_STM_Release.list：怪物 enemy/emXXX 与 环境生物 environmentCreature/ecXXX。"""
    if not list_path or not os.path.isfile(list_path):
        return None, "list 不存在：%s" % list_path
    sig = _list_signature(list_path)
    cached = _MHR_INDEX.get(list_path)
    if cached and cached["sig"] == sig:
        return cached, None
    by_em = {}
    raw_key = {}
    shared = {}
    textures = {}
    seen = set()
    total = 0
    t0 = time.time()
    prefix = "natives/stm/"
    with open(list_path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            norm = s.replace("\\", "/")
            low = norm.lower()
            if not low.startswith(prefix):
                continue
            total += 1
            if low in seen:
                continue
            seen.add(low)
            rest = norm[len("natives/STM/"):]
            if ".tex." in low and low.rsplit(".", 1)[1].isdigit():
                textures[rest.rsplit(".", 1)[0].lower()] = "natives/STM/" + rest
            parts = rest.split("/")
            root = parts[0].lower() if parts else ""
            if len(parts) >= 3 and root == "enemy" and parts[1].lower().startswith("em"):
                em = parts[1].lower()
                full = "natives/STM/" + rest
                by_em.setdefault(em, []).append(full)
                sub = parts[2].lower()
                if sub == "common":
                    shared.setdefault(em, []).append(full)
                elif sub.isdigit() or sub:
                    raw_key.setdefault("%s:%s" % (em, sub), []).append(full)
            elif (len(parts) >= 4 and root == "environmentcreature"
                  and re.fullmatch(r"ec\d{3}", parts[1].lower())):
                em = parts[1].lower()
                full = "natives/STM/" + rest
                by_em.setdefault(em, []).append(full)
                sub = parts[2].lower()
                if sub.isdigit():
                    raw_key.setdefault("%s:%s" % (em, sub), []).append(full)
                else:
                    # 环境生物的 mod_rd / fsm / hit 等共享目录不位于某个
                    # 变体目录下，但对该 ec 的所有变体都可用；并入各自
                    # by_key，否则 ec001 会丢 mod_rd 的 pano 贴图和物理链。
                    shared.setdefault(em, []).append(full)
    by_key = {}
    for key, files in raw_key.items():
        em = key.split(":", 1)[0]
        by_key[key] = files + shared.get(em, [])
    info = {"list": list_path, "sig": sig, "by_em": by_em, "by_key": by_key, "textures": textures,
            "total": total, "unique": len(seen), "secs": round(time.time() - t0, 1)}
    _MHR_INDEX[list_path] = info
    return info, None


def _rise_dependencies(mdfs, stm, game, listing, fur=True):
    """Resolve only MDF references against the Rise list. Never replace existing assets."""
    from mdf import Mdf
    root = Path(stm).resolve()
    refs, coats, warnings, added = {}, {}, [], []
    for path in mdfs:
        try:
            materials = Mdf(str(path)).materials
        except (OSError, ValueError, struct.error, IndexError):
            warnings.append("无法检查材质依赖：" + Path(path).name)
            continue
        for mat in materials:
            slots = {}
            for slot, raw in mat.textures:
                rel = raw.replace(chr(92), "/").lstrip("@")
                if not rel.lower().endswith(".tex") or any(
                        part in ("", ".", "..") or ":" in part for part in rel.split("/")):
                    continue
                if Path(rel).name.lower().startswith("null"):
                    continue
                if not fur and slot in ("FurTex", "FurVelocityMap"):
                    continue
                slots[slot] = rel.lower()
                refs[rel.lower()] = rel
            name = mat.name.lower()
            if fur and ("fur" in name or name in ("em071_body", "em071_wing", "em071_damage")) and (
                    "FurTex" in slots and "FurVelocityMap" in slots and "Fur_Tile" in mat.props):
                coats[mat.name] = (slots["FurTex"], slots["FurVelocityMap"])
    missing = set()
    index = None
    for key, rel in refs.items():
        try:
            target = root / rel
            if not target.resolve().is_relative_to(root):
                missing.add(key)
                continue
            if any(f.is_file() and f.suffix[1:].isdigit() for f in target.parent.glob(target.name + ".*")):
                continue
            if game and pak_service and index is None:
                info, _ = build_mhr_enemy_index(listing)
                index = (info or {}).get("textures", {})
            asset = (index or {}).get(key)
            if asset and pak_service.extract_asset(game, asset, str(root)).get("ok"):
                added.append(asset)
            else:
                missing.add(key)
        except (OSError, ValueError, RuntimeError):
            missing.add(key)
    return added, warnings, coats, missing


def _rise_coat_status(doc, coats, missing, enabled):
    if not enabled:
        return "已关闭附加毛层"
    if not coats:
        return ""
    materials = doc.get("materials", [])
    used = {materials[p["material"]].get("name") for mesh in doc["meshes"]
            for p in mesh["primitives"] if "material" in p}
    expected = set(coats) & used
    failed = [n for n in sorted(expected) if not ({n+"_locks", n+"_shell_1"} & used)]
    if failed:
        files = sorted({Path(k).name for n in failed for k in coats[n] if k in missing})
        reason = ("缺少 " + "、".join(files) + "，请检查游戏目录并补齐后重转。"
                  if files else "请检查贴图解码及材质输入。")
        return "部分附加毛层未生成（" + "、".join(failed) + "）。" + reason
    return "已生成附加毛层" if expected else ""


def list_mhr_enemies(list_path):
    info, err = build_mhr_enemy_index(list_path)
    if err:
        return {"ok": False, "error": err}
    names = _load_names("mhr_enemies.json")
    out = []
    for key, files in info.get("by_key", {}).items():
        em, variant = key.split(":", 1)
        kinds = {}
        for p in files:
            k = mhr_kind_of(p)
            kinds[k] = kinds.get(k, 0) + 1
        is_env = em.startswith("ec")
        name = names.get(key, "")
        icon = _icon_path("mhr", "%s_%s.png" % (em, variant))
        if not icon and variant != "00":
            icon = _icon_path("mhr", "%s_00.png" % em)
        out.append({
            "id": key,
            "em": em,
            "variant": variant,
            "category": "env" if is_env else "monster",
            "files": len(files),
            "kinds": dict(sorted(kinds.items(), key=lambda kv: (-kv[1], kv[0]))[:6]),
            "enemyId": ("%s_%s" % (em.upper(), variant)) if is_env else (
                "%s_%s_0" % (em.upper(), variant)),
            "species": "环境生物" if is_env else species_of(em), "name": name, "jpName": "",
            "icon": "", "iconPath": icon,
            "defaultName": default_model_name(em, variant),
            "hasMeta": bool(name),
        })
    out.sort(key=lambda e: (e["em"], e["variant"]))
    return {"ok": True, "gen": "mhr", "count": len(out), "total": info["total"],
            "secs": info["secs"], "enemies": out}


def mhr_enemy_files(list_path, em, kinds=None, kind_filter="", variant=""):
    info, err = build_mhr_enemy_index(list_path)
    if err:
        return {"ok": False, "error": err}
    em_l = (em or "").lower()
    variant = str(variant or "").strip()
    files = info.get("by_key", {}).get("%s:%s" % (em_l, variant)) if variant else None
    if not files:
        files = info["by_em"].get(em_l, [])
    wanted = {str(k).lower() for k in (kinds or []) if k}
    if not wanted and kind_filter:
        wanted = {kind_filter.lower()}
    if wanted:
        files = [p for p in files if mhr_kind_of(p) in wanted]
    files = sorted(files)
    return {"ok": True, "em": em, "variant": variant, "count": len(files), "files": files}

def _walk_asset_files(root):
    out = []
    try:
        for base, dirs, files in os.walk(root):
            dirs[:] = [d for d in dirs if _child_dir(os.path.join(base, d))]
            for name in files:
                out.append(os.path.join(base, name))
    except OSError:
        return []
    return out


def enemy_unpacked_state(gen, out, em, variant="", list_path=""):
    """选中怪物后检查是否已解包，返回可直接用于转换 GLB 的源路径。"""
    gen = str(gen or "").strip().lower()
    em = str(em or "").strip().lower()
    variant = str(variant or "00").strip() or "00"
    if gen not in ("mhw", "mhr", "mhws"):
        return {"ok": False, "error": "未知的 gen"}
    if not em:
        return {"ok": False, "error": "缺少怪物编号"}
    if not out or not os.path.isdir(out):
        return {"ok": True, "gen": gen, "unpacked": False, "reason": "解包目录不存在"}
    try:
        if gen == "mhw":
            if mhw_chunk is None:
                return {"ok": False, "error": "MHW chunk 服务不可用"}
            base = Path(mhw_chunk.resolve_extract_root(out)).resolve()
            mods = []
            for kind in ("em", "ec"):
                folder = base / kind / em / variant
                if folder.is_dir():
                    mods.extend(p for p in _walk_asset_files(str(folder))
                                if p.lower().endswith(".mod3"))
            if not mods:
                return {"ok": True, "gen": gen, "unpacked": False,
                        "reason": "解包目录里没有该怪物的 .mod3"}
            mesh = mhw_chunk.pick_model(mods)
            return {"ok": True, "gen": gen, "unpacked": True,
                    "meshPath": mesh, "mod3": mesh,
                    "dir": os.path.dirname(mesh), "extractRoot": str(base)}

        stm = Path(_pak_extract_root(out)).resolve()
        if gen == "mhr":
            files = []
            for group in ("enemy", "environmentCreature"):
                folder = stm / group / em
                if folder.is_dir():
                    files.extend(_walk_asset_files(str(folder)))
            if not files:
                return {"ok": True, "gen": gen, "unpacked": False,
                        "reason": "解包目录里没有该怪物的文件"}
            v = variant.lower()
            tagged = [(p, p.replace("\\", "/").lower()) for p in files]

            def in_var(n):
                return ("/%s/" % v) in n or ("_%s." % v) in os.path.basename(n)

            meshes = [p for p, n in tagged
                      if ".mesh." in os.path.basename(n) and in_var(n)]
            mesh = _pick_mhr_model(meshes) if meshes else ""
            if not mesh:
                return {"ok": True, "gen": gen, "unpacked": False,
                        "reason": "没有目标变体的模型文件"}

            def pick(suffix, prefer_name):
                cand = [(p, n) for p, n in tagged
                        if suffix in os.path.basename(n) and in_var(n)]
                if not cand:
                    return ""

                def score(pair):
                    _p, norm = pair
                    base = os.path.basename(norm)
                    return (
                        0 if prefer_name(base) else 1,
                        1 if "_tail" in base else 0,
                        0 if "/mod/" in norm else 1,
                        len(norm),
                    )

                cand.sort(key=score)
                return cand[0][0]

            mdf = pick(".mdf2.", lambda b: b.startswith("%s_%s.mdf2." % (em, v)))
            motlist = pick(".motlist.", lambda b: b.startswith("%s_%s_00.motlist." % (em, v)))
            chain = pick(".chain.", lambda b: b.startswith("%s_%s.chain." % (em, v)))
            tex_root = str(stm)
            if stm.name.lower() == "stm" and stm.parent.name.lower() == "natives":
                tex_root = str(stm.parent.parent)
            return {"ok": True, "gen": gen, "unpacked": True,
                    "meshPath": mesh, "mdfPath": mdf, "motlistPath": motlist,
                    "physics": chain, "chainPath": chain, "texRoot": tex_root,
                    "extractRoot": str(stm)}

        lp = str(list_path or "").strip() or _cfg_gen_list("mhws")
        if not lp:
            return {"ok": True, "gen": gen, "unpacked": False, "reason": "缺少路径清单"}
        got = enemy_files(lp, em, ["mesh"], variant=variant)
        if not got.get("ok"):
            return {"ok": True, "gen": gen, "unpacked": False,
                    "reason": got.get("error") or "读取路径清单失败"}
        hits = []
        for asset in got.get("files") or []:
            rel = asset[len("natives/STM/"):] if asset.lower().startswith("natives/stm/") else asset
            p = stm / rel
            if not p.is_file():
                continue
            m = re.search(r"Character[\\/](ch\d{2,3})[\\/](\d{3})[\\/](\d{4})[\\/]", str(p), re.I)
            if not m:
                continue
            norm = str(p).replace("\\", "/").lower()
            hits.append((p, m.group(1).lower(), m.group(2), m.group(3), norm))
        if not hits:
            return {"ok": True, "gen": gen, "unpacked": False,
                    "reason": "解包目录里没有该怪物的角色网格"}
        hits.sort(key=lambda t: (
            0 if "/streaming/" not in t[4] else 1,
            1 if "_tail" in os.path.basename(t[4]) else 0,
            len(t[4]),
        ))
        mesh, char, cid, subdir, _ = hits[0]
        return {"ok": True, "gen": gen, "unpacked": True,
                "meshPath": str(mesh), "char": char, "cid": cid, "subdir": subdir,
                "extractRoot": str(stm)}
    except (OSError, ValueError) as exc:
        return {"ok": False, "error": str(exc)}


def _pick_mhr_model(paths):
    meshes = [p for p in paths if ".mesh." in str(p).lower()]
    if not meshes:
        return ""

    def score(p):
        norm = str(p).replace("\\", "/").lower()
        return (
            0 if "/mod/" in norm else 1,
            0 if "_00.mesh." in norm else 1,
            1 if ("_tex" in norm or "_tail" in norm) else 0,
            len(norm),
        )

    meshes.sort(key=score)
    return meshes[0]


def _need_mhw_chunk():
    if mhw_chunk is None:
        raise RequestError(503, "MHW chunk 服务不可用（缺少 tools/re_convert/mhw_chunk）")
    return mhw_chunk


def _unpack_scan(gen, game):
    if gen == "mhw":
        try:
            info = _need_mhw_chunk().build_index(game)
        except Exception as exc:            # noqa: BLE001
            return {"ok": False, "error": str(exc)}
        return {"ok": True, "gen": "mhw", "dir": info["dir"], "entries": info["entries"],
                "secs": info["secs"], "chunks": info["chunks"]}
    if pak_service is None:
        return {"ok": False, "error": "pak 服务不可用（缺少 tools/re_rise）"}
    info, err = pak_service.build_index(game)
    if err:
        return {"ok": False, "error": err}
    return {"ok": True, "gen": gen, "dir": info["dir"], "entries": info["entries"],
            "secs": info["secs"], "paks": info["paks"]}


def _unpack_find(gen, game, asset):
    if gen == "mhw":
        try:
            return _need_mhw_chunk().find_asset(game, asset)
        except Exception as exc:            # noqa: BLE001
            return {"ok": False, "error": str(exc)}
    if pak_service is None:
        return {"ok": False, "error": "pak 服务不可用（缺少 tools/re_rise）"}
    return pak_service.find_asset(game, asset)


def _pak_extract_root(out):
    """RE pak 解包落盘目录：沿用 natives/STM 根布局，新目录默认建 natives/STM。"""
    root = Path(out).resolve()
    if root.name.lower() == "stm" and root.parent.name.lower() == "natives":
        return str(root)
    nested = root / "natives" / "STM"
    try:
        flat_content = any((root / part).is_dir() for part in ("Art", "streaming", "motion", "enemy"))
        empty = (not root.exists()) or not any(root.iterdir())
    except OSError:
        flat_content, empty = False, False
    if nested.is_dir() or (not flat_content and empty):
        return str(nested)
    return str(resolve_stm_root(out).resolve())


def _unpack_extract(gen, game, out, assets):
    try:
        if gen == "mhw":
            results = [_need_mhw_chunk().extract_asset(game, a, out) for a in assets]
        elif pak_service is not None:
            target = _pak_extract_root(out)
            os.makedirs(target, exist_ok=True)
            results = [pak_service.extract_asset(game, a, target) for a in assets]
        else:
            return {"ok": False, "error": "pak 服务不可用（缺少 tools/re_rise）"}
    except Exception as exc:                # noqa: BLE001
        return {"ok": False, "error": str(exc)}
    done = sum(1 for r in results if r.get("ok"))
    return {"ok": done > 0, "done": done, "total": len(results), "out": target if gen != "mhw" else out,
            "results": results}


def _enrich_mhw_rows(payload):
    """补 MHW 怪物/环境生物的官方中文名与 UI 图标（名字表来自游戏数据表）。"""
    if not payload.get("ok"):
        return payload
    monster_names = _load_names("mhw_enemies.json")
    ec_names = _load_names("mhw_ec.json")
    for row in payload.get("enemies", []):
        em = str(row.get("em") or "").lower()
        variant = str(row.get("variant") or "00")
        row["defaultName"] = default_model_name(em, variant)
        if em.startswith("ec"):
            row["category"] = "env"
            name = ec_names.get("%s:%s" % (em, variant), "")
            row["name"] = name
            # 具体环境生物图标（icons/mhw/ecNNN_SS.png）优先；少量游戏内
            # 物品ID为 -1 的占位变体仍回退到通用图标。
            row["iconPath"] = (_icon_path("mhw", "%s_%s.png" % (em, variant))
                               or _icon_path("mhw", "ec_generic.png"))
            row["hasMeta"] = bool(name)
            row["enemyId"] = "%s_%s" % (em.upper(), variant)
            row["species"] = "环境生物"
            continue
        row["category"] = "monster"
        row["species"] = species_of(em)
        code = em.upper() if variant == "00" else "%s_%s" % (em.upper(), variant)
        name = monster_names.get(code) or monster_names.get(em.upper(), "")
        row["name"] = name
        icon = None
        if variant == "00":
            icon = _icon_path("mhw", em + "_id.png")
        else:
            icon = _icon_path("mhw", "%s_%s_id.png" % (em, variant)) or _icon_path("mhw", em + "_id.png")
        row["iconPath"] = icon or ""
        row["hasMeta"] = bool(name)
    return payload


def _unpack_enemies(gen, game, list_path):
    if gen == "mhw":
        try:
            return _enrich_mhw_rows(_need_mhw_chunk().list_enemies(game))
        except Exception as exc:            # noqa: BLE001
            return {"ok": False, "error": str(exc)}
    if gen == "mhr":
        return list_mhr_enemies(list_path)
    return list_enemies(list_path)


def _unpack_enemy_files(gen, game, list_path, em, kinds, kind_filter, variant=""):
    if gen == "mhw":
        try:
            return _need_mhw_chunk().enemy_assets(
                game, em, kinds or ([kind_filter] if kind_filter else []), variant)
        except Exception as exc:            # noqa: BLE001
            return {"ok": False, "error": str(exc)}
    if gen == "mhr":
        return mhr_enemy_files(list_path, em, kinds, kind_filter, variant)
    return enemy_files(list_path, em, kinds, kind_filter, variant)


def list_unpacked_mod3(folder):
    """列出解包目录里已经解出的 .mod3（MHW「源模型」下拉用）。"""
    if not folder or not os.path.isdir(folder):
        return {"ok": False, "error": "解包目录不存在：%s" % (folder or "(空)")}
    scope = Path(folder).resolve()
    out = []
    for root, dirs, files in os.walk(folder):
        dirs[:] = [d for d in dirs if _child_dir(os.path.join(root, d))]
        for name in files:
            if not name.lower().endswith(".mod3"):
                continue
            path = os.path.join(root, name)
            if not _inside(path, scope):
                continue
            out.append({"path": path, "name": os.path.splitext(name)[0],
                        "rel": os.path.relpath(path, folder)})
            if len(out) >= 5000:
                break
        if len(out) >= 5000:
            break

    def rank(item):
        norm = "/" + item["rel"].replace("\\", "/").lower()
        # 怪物 / 环境生物放最前（em/emXXX/YY/mod/xxx.mod3、ec/ecXXX/...），
        # 其余（装备、场景物件）排后面，避免被上限截掉真正要转的怪
        monster = "/em/" in norm or "/ec/" in norm or "/ems/" in norm
        return (0 if monster else 1, norm)

    out.sort(key=rank)
    return {"ok": True, "count": len(out), "root": folder, "files": out}


def list_glb_models(folder=""):
    """列模型目录下的 .glb / .gltf（不给目录就用 <数据目录>/GLB）。"""
    if not folder:
        folder = GLB_ROOT
    out = []
    if not folder or not os.path.isdir(folder):
        return out
    scope = Path(folder).resolve()
    for f in os.listdir(folder):
        if not f.lower().endswith((".glb", ".gltf")):
            continue
        p = os.path.join(folder, f)
        if not os.path.isfile(p) or not _inside(p, scope):
            continue
        out.append({
            "path": p,
            "name": f,
            "bytes": os.path.getsize(p),
        })
    out.sort(key=lambda m: m["name"].lower())
    return out


def list_motlists(folder):
    """递归列出 motlist 文件（Wilds .motlist.992 / Rise .motlist.528）。"""
    out = []
    if not folder or not os.path.isdir(folder):
        return out
    scope = Path(folder).resolve()
    for root, dirs, files in os.walk(folder):
        dirs[:] = [d for d in dirs if _child_dir(os.path.join(root, d))]
        for f in files:
            if ".motlist." not in f:
                continue
            p = os.path.join(root, f)
            if not _inside(p, scope):
                continue
            out.append({
                "path": p,
                "name": f,
                "rel": os.path.relpath(p, folder),
                "bytes": os.path.getsize(p),
            })
    out.sort(key=lambda m: m["rel"].lower())
    return out


def list_motlist_clips(path):
    """列出一个 motlist 里的 clip（序号 / 名字 / 帧 / 秒 / 是否循环）。"""
    if not path or not os.path.isfile(path):
        return {"ok": False, "error": "找不到 motlist：%s" % path}
    try:
        import noesis_mot
    except Exception as exc:        # noqa: BLE001
        return {"ok": False, "error": "noesis_mot 不可用：%s" % exc}
    try:
        m = noesis_mot.Mot(path, 0)
        items = m.list_mots()
        fps = float(getattr(m, "frame_rate", 60) or 60)
    except Exception as exc:        # noqa: BLE001
        return {"ok": False, "error": "解析失败：%s" % exc}
    clips = []
    for idx, name, frames in items:
        clips.append({
            "index": idx,
            "name": name,
            "frames": frames,
            "seconds": round(frames / fps, 2) if fps else 0,
            "loop": "_Loop" in (name or ""),
        })
    return {"ok": True, "path": path, "fps": fps,
            "count": len(clips), "clips": clips}


def _resolve_action_dir(gen, root, em, variant="00"):
    """按解包根目录 + 怪物编号推动作文件夹（standard RE layout）。"""
    if not root or not em:
        return ""
    try:
        base = Path(_pak_extract_root(root)).resolve()
    except Exception:            # noqa: BLE001
        base = Path(root)
    em = str(em).strip().lower()
    variant = str(variant or "00").strip() or "00"
    if gen == "mhws":
        cands = [base / "Motion" / "Enemy" / em / variant]
        # 普通鹭鹰龙的 ch07/000/0000 没有独立的 Motion/Enemy/em1164/00 目录；
        # 同种护鹭鹰龙 em1164/50 的动作与 ch07 共享 126 根核心骨骼，可驱动它。
        if em == "em1164" and variant == "00":
            cands.append(base / "Motion" / "Enemy" / em / "50")
    else:
        cands = [base / "enemy" / em / variant / "mot",
                 base / "environmentCreature" / em / variant / "mot"]
    for cand in cands:
        if cand.is_dir():
            return str(cand)
    return str(cands[0])


def scan_actions(gen, directory="", mod3="", root="", em="", variant="00"):
    """扫描一只怪的动作文件夹，返回可勾选的动作分组（转换弹窗默认全选）。

    MHW: 按 mod3 找 sibling mot/ 下所有非表情 lmt 的动作（--inspect-motions-all）。
    MHR / Wilds: 递归找动作文件夹里的 motlist，逐个列出 clip。
    没给 directory 时按 root + em + variant 推标准动作目录。
    """
    t0 = time.time()
    gen = str(gen or "").strip().lower()
    if gen in ("mhr", "mhws") and not directory and root:
        directory = _resolve_action_dir(gen, root, em, variant)
    if gen == "mhw":
        if not mod3:
            return {"ok": False, "error": "MHW 动作扫描需要 mod3 路径"}
        info, err = run_convert_json([mod3, "--inspect-motions-all"])
        if not info or info.get("ok") is not True:
            return {"ok": False, "error": err or (info or {}).get("error") or "扫描动作失败"}
        groups = []
        for group in info.get("groups") or []:
            clips = []
            for motion in group.get("motions") or []:
                if motion.get("status") == "invalid":
                    continue
                clips.append({
                    "index": motion.get("index"),
                    "name": "",
                    "seconds": motion.get("secs", 0.0),
                    "loop": bool(motion.get("loop")),
                    "dupOf": motion.get("dupOf"),
                    "paths": motion.get("paths", 0),
                })
            if clips:
                groups.append({"path": group.get("path"), "label": group.get("set") or "",
                               "kind": "lmt", "unique": group.get("unique", 0), "clips": clips})
        return {"ok": True, "gen": "mhw", "groups": groups,
                "total": sum(len(g["clips"]) for g in groups),
                "secs": round(time.time() - t0, 2)}
    if gen not in ("mhr", "mhws"):
        return {"ok": False, "error": "未知的 gen"}
    if not directory or not os.path.isdir(directory):
        return {"ok": False, "error": "动作文件夹不存在：%s" % (directory or "(空)")}
    groups = []
    errors = []
    for item in list_motlists(directory):
        result = list_motlist_clips(item["path"])
        if not result.get("ok"):
            errors.append("%s：%s" % (item.get("rel") or item.get("name"), result.get("error") or ""))
            continue
        clips = [{"index": clip["index"], "name": clip.get("name") or "",
                  "seconds": clip.get("seconds", 0.0), "loop": bool(clip.get("loop"))}
                 for clip in result.get("clips") or []]
        if not clips:
            continue
        rel = str(item.get("rel") or item.get("name") or "").replace("\\", "/")
        label = os.path.basename(item.get("name") or "").split(".motlist")[0] or rel
        groups.append({"path": item["path"], "rel": rel, "label": label,
                       "kind": "motlist", "clips": clips})
    return {"ok": True, "gen": gen, "dir": directory, "groups": groups,
            "total": sum(len(g["clips"]) for g in groups),
            "errors": errors[:5], "secs": round(time.time() - t0, 2)}


def run_export_anim(base, out, clips, extra_flags=None):
    """调 mot_glb.py convert-mix，把多个 clip 合并进一个 glb。

    frozen 下走内嵌 worker（riseAnimMix），否则 spawn 独立 Python。
    """
    specs = []
    for c in clips:
        mot = str(c.get("mot") or "")
        idx = c.get("index")
        if not mot or not os.path.isfile(mot) or type(idx) is not int or idx < 0:
            return -1, "clip 条目无效：%s" % c
        specs.append(f"{mot}:{idx}")
    if not specs:
        return -1, "没有选中任何 clip"
    # 动作一多就超出 Windows 命令行 32 KB 上限，走 --clips-file
    clips_file = ""
    if len(specs) > 40:
        fd, clips_file = tempfile.mkstemp(prefix="studio-clips-", suffix=".txt")
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write("\n".join(specs) + "\n")
        args = [base, out, "--clips-file", clips_file] + list(extra_flags or [])
    else:
        args = [base, out] + list(extra_flags or []) + specs
    try:
        if FROZEN:
            proc = studio_legacy_worker.run_frozen_worker(
                sys.executable, ROOT, "riseAnimMix", args, timeout=1800)
            return proc.returncode, (proc.stdout or "") + (proc.stderr or "")
        script = os.path.join(RISE_TOOLS, "mot_glb.py")
        if not os.path.isfile(script):
            return -1, "找不到 mot_glb.py：%s" % script
        cmd = [tool_python(), "-X", "utf8", script, "convert-mix"] + args
        proc = subprocess.run(
            cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace", env=utf8_env(),
            **_SUBPROCESS_HIDDEN)
        return proc.returncode, proc.stdout or ""
    except Exception as exc:        # noqa: BLE001
        return -1, "启动 mot_glb.py 失败：%s" % exc
    finally:
        if clips_file:
            try:
                os.unlink(clips_file)
            except OSError:
                pass


def _cfg_path(key):
    try:
        with state_lock(CONFIG_FILE):
            cfg, _ = read_state(CONFIG_FILE)
    except (OSError, ValueError):
        return ""
    value = cfg.get(key)
    return value if isinstance(value, str) else ""


def _cfg_list():
    return _cfg_gen_list("mhws")


# 内置路径清单（随工坊打包，用户不需要手填；后续再开放外部 list 替换）
BUILTIN_LISTS = {
    "mhws": ("MHWs.list",),
    "mhr": ("mhrisePC.list", "MHR_STM_Release.list"),
}


def _list_search_dirs():
    # 交付包与源码都优先用 list；源码工作区的历史目录名 参考用 仍作兜底。
    return (os.path.join(BUNDLE, "lists"), os.path.join(DATA, "list"),
            os.path.join(BUNDLE, "list"), os.path.join(DATA, "参考用"),
            os.path.join(BUNDLE, "参考用"))


def find_builtin_list(gen):
    for folder in _list_search_dirs():
        for name in BUILTIN_LISTS.get(gen, ()):
            path = os.path.join(folder, name)
            if os.path.isfile(path):
                return path
    return ""


def builtin_list_files():
    out = []
    for gen in BUILTIN_LISTS:
        path = find_builtin_list(gen)
        if path:
            out.append(path)
    return out


def resolve_list_path(gen, configured=""):
    """优先显式/配置的 list（若存在），否则回退到内置清单。"""
    if isinstance(configured, str) and configured.strip() and os.path.isfile(configured):
        return configured
    return find_builtin_list(gen)


def _cfg_gen_list(gen):
    key = "mhr-list-path" if gen == "mhr" else "list-path"
    return resolve_list_path(gen, _cfg_path(key))


def _paths_payload(cfg):
    return {key: cfg[field] if isinstance(cfg.get(field), str) else ""
            for key, field in PATH_FIELDS.items()}


def _paks_payload(game_dir):
    if pak_service is None:
        return {"ok": False, "error": "pak 服务不可用（缺少 tools/re_rise）"}
    info, err = pak_service.build_index(game_dir)
    if err:
        return {"ok": False, "error": err}
    return {"ok": True, "dir": info["dir"], "entries": info["entries"],
            "secs": info["secs"], "paks": info["paks"]}


def _pak_find_payload(game_dir, asset_path):
    if pak_service is None:
        return {"ok": False, "error": "pak 服务不可用（缺少 tools/re_rise）"}
    return pak_service.find_asset(game_dir, asset_path)


def _resource_roots():
    base = Path(DATA).resolve()
    yield Path(os.path.abspath(MODEL_ROOT)), "write-dir"
    yield Path(os.path.abspath(TEXCACHE_ROOT)), "write-dir"
    yield Path(os.path.abspath(AUDIO_ROOT)), "write-dir"
    yield Path(os.path.abspath(OUT_ROOT)), "write-dir"
    yield Path(os.path.abspath(GLB_ROOT)), "write-dir"
    yield base / ".tmp" / "preview", "read-dir"
    yield Path(os.path.abspath(_asset_dir("icons", "模型", "icons"))).resolve(), "read-dir"
    for path in builtin_list_files():
        yield Path(path).resolve(), "read-file"
    try:
        cfg, _ = read_state(CONFIG_FILE)
    except (OSError, ValueError):
        return
    fields = {"dir": "read-dir", "game-dir": "read-dir", "extract-dir": "write-dir",
              "model-dir": "write-dir", "list-path": "read-file", **GEN_PATH_FIELDS}
    for key, scope in fields.items():
        if value := cfg.get(key):
            try:
                yield local_path(value, DATA), scope
            except RequestError:
                continue
    motion_dir, model = cfg.get("dir"), cfg.get("model")
    if (isinstance(motion_dir, str) and isinstance(model, str)
            and model and Path(model).name == model and Path(model).suffix.lower() == ".glb"):
        try:
            directory = local_path(motion_dir, DATA)
            if directory.name.lower() == "motions":
                candidate = local_path(model, directory.parent)
                if candidate.parent == directory.parent:
                    yield candidate, "read-file"
        except RequestError:
            pass


class Handler(WorkshopRequest, http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        pass

    def handle(self):
        try:
            super().handle()
        # WebView2 取消在途请求时，Windows 也可能报告 WSAECONNABORTED。
        except (ConnectionAbortedError, ConnectionResetError, BrokenPipeError):
            self.close_connection = True

    def _send(self, code, body, ctype="application/json; charset=utf-8", *, etag=None, cookie=None):
        if isinstance(body, (dict, list)):
            body = json.dumps(body, ensure_ascii=False)
        if isinstance(body, str):
            body = body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        if self.close_connection:
            self.send_header("Connection", "close")
        if cookie is not None:
            self.send_header("Set-Cookie", cookie)
        if etag is not None:
            self.send_header("ETag", etag)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _send_file(self, path, *, private=False):
        ext = os.path.splitext(path)[1].lower()
        try:
            if not os.path.isfile(path):
                raise FileNotFoundError(path)
            source = open(path, "rb")
        except OSError:
            return self._send(404, "not found", "text/plain; charset=utf-8")
        with source:
            size = os.fstat(source.fileno()).st_size
            cacheable = not private and ext in (".png", ".jpg", ".jpeg", ".webp", ".gif")
            self.send_response(200)
            self.send_header("Content-Type", MIME.get(ext, "application/octet-stream"))
            self.send_header("Content-Length", str(size))
            self.send_header("Cache-Control", "public, max-age=86400" if cacheable else "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            if private:
                self.send_header("Cross-Origin-Resource-Policy", "same-origin")
            self.end_headers()
            if self.command == "HEAD":
                return
            left = size
            while left:
                chunk = source.read(min(left, 1 << 20))
                if not chunk:
                    self.close_connection = True
                    break
                self.wfile.write(chunk)
                left -= len(chunk)

    def _audio_urls(self, items):
        for item in items:
            path = Path(item["path"]).resolve()
            if path.is_relative_to(self.server.audio_output_root) and path.suffix.lower() == ".wav":
                query = urllib.parse.urlencode({"path": str(path), "ticket": self.server.sign_audio_path(path)})
                item["url"] = "/api/audio-file?" + query
        return items

    def _serve_audio_file(self, query):
        values = query.get("path") or []
        if not values:
            raise RequestError(400, "缺少试听文件路径")
        path = Path(values[0])
        if not path.is_relative_to(self.server.audio_output_root) or path.suffix.lower() != ".wav":
            raise RequestError(403, "文件不在工坊试听输出范围内")
        tickets = query.get("ticket") or []
        if (len(tickets) != 1 or not tickets[0].isascii()
                or not hmac.compare_digest(tickets[0], self.server.sign_audio_path(path))):
            raise RequestError(403, "试听链接无效，请刷新音频列表")
        return self._send_file(path, private=True)

    def _ping(self, authenticated):
        return self._send(200, {"ok": True, "build": BUILD_TAG, "version": APP_VERSION, "sessionRequired": True,
                                "authenticated": authenticated, "runtime": "packaged" if FROZEN else "source",
                                "capabilities": _legacy_conversion_capabilities()})

    def _read_json_body(self, *, strict=False):
        return self._body

    def _resource(self, value, kind):
        if self._roots is None:
            self._roots = tuple(_resource_roots())
        return self.server.access.require(value, kind, DATA, self._roots)

    def _route_path(self, value, kind):
        path = self._resource(value, kind)
        if kind == "write-file" and path.suffix.lower() != ".glb":
            raise RequestError(400, "输出模型需要使用 .glb")
        return str(path)

    def _detected(self, folder):
        det = detect_folder(folder)
        if det.get("ok"):
            det["mod3"] = self._route_path(det["mod3"], "read-file")
        return det

    def _state_error(self, exc):
        if isinstance(exc, StateBusy):
            return self._send(503, {"ok": False, "error": str(exc)})
        return self._send(500, {"ok": False, "error": "无法读取或写入工坊数据，请检查配置文件和备份"})

    def _get_state(self, path, *, paths=False):
        try:
            with state_lock(path):
                state, raw = read_state(path)
        except (OSError, ValueError) as exc:
            return self._state_error(exc)
        body = _paths_payload(state) if paths else state
        return self._send(200, body, etag=names_etag(raw) if path == NAMES_FILE else None)

    def _write_config(self, *, paths=False):
        data = self._read_json_body(strict=True)
        if not isinstance(data, dict):
            return self._send(400, {"ok": False, "error": "需要 JSON 对象"})
        if paths and data.keys() - PATH_FIELDS.keys():
            return self._send(400, {"ok": False, "error": "未知的目录字段"})
        changes = {PATH_FIELDS[key] if paths else key: value.strip() if paths and isinstance(value, str) else value
                   for key, value in data.items()}
        try:
            with state_lock(CONFIG_FILE):
                state, raw = read_state(CONFIG_FILE)
                for key, value in changes.items():
                    if key in CONFIG_FIELDS:
                        if value is not None and not isinstance(value, str):
                            return self._send(400, {"ok": False, "error": f"{key} 需要字符串或 null"})
                    elif key not in state or type(state[key]) is not type(value) or state[key] != value:
                        return self._send(400, {"ok": False, "error": f"未知的配置字段：{key}"})
                updated = merge_fields(state, {key: value for key, value in changes.items() if key in CONFIG_FIELDS})
                save_state(CONFIG_FILE, state, raw, updated)
        except (OSError, ValueError) as exc:
            return self._state_error(exc)
        result = {"ok": True}
        if paths:
            result["paths"] = _paths_payload(updated)
        return self._send(200, result)

    def _write_names(self, *, patch=False):
        data = self._read_json_body(strict=True)
        if not isinstance(data, dict):
            return self._send(400, {"ok": False, "error": "需要 JSON 对象"})
        expected = data.get("expected") if patch else None
        changes = data.get("changes") if patch else data
        if not isinstance(changes, dict) or any(
                not key.strip() or (value is not None and not isinstance(value, str)) for key, value in changes.items()):
            return self._send(400, {"ok": False, "error": "命名需要动作键、字符串或 null"})
        if patch and (set(data) != {"changes", "expected"} or not isinstance(expected, dict)
                      or expected.keys() != changes.keys()
                      or any(value is not None and not isinstance(value, str) for value in expected.values())):
            return self._send(400, {"ok": False, "error": "每条命名修改都需要对应原值"})
        changes = {key: value if value and value.strip() else None for key, value in changes.items()}
        try:
            with state_lock(NAMES_FILE):
                state, raw = read_state(NAMES_FILE)
                revision = self.headers.get("If-Match")
                if not patch and revision is not None and revision != names_etag(raw):
                    return self._send(412, {"ok": False, "error": "命名表已更新，请重新读取"}, etag=names_etag(raw))
                if patch:
                    conflicts = [key for key, value in changes.items()
                                 if state.get(key) not in (expected[key], value)]
                    if conflicts:
                        return self._send(409, {"ok": False, "error": "命名已在另一窗口更新", "conflicts": conflicts})
                # Legacy clients without a revision may update keys but cannot erase omitted aliases.
                updated = merge_fields({} if not patch and revision is not None else state, changes)
                raw = save_state(NAMES_FILE, state, raw, updated)
        except (OSError, ValueError) as exc:
            return self._state_error(exc)
        result = {"ok": True, "count": len(updated)}
        if patch:
            result["names"] = updated
        return self._send(200, result, etag=names_etag(raw))

    def _get(self, path, qs):
        if path in ("/", "/index.html", "/motion.html"):
            return self._send_file(static_path(DIST, "/motion.html"))
        if path == "/api/open":
            raise RequestError(405, "打开目录需使用 POST")
        if path == "/api/names":
            return self._get_state(NAMES_FILE)
        if path == "/api/config":
            return self._get_state(CONFIG_FILE)
        if path == "/api/models":
            return self._send(200, {"models": list_models()})
        if path == "/api/audio-banks":
            lp = (qs.get("list") or [""])[0] or _cfg_list()
            if lp:
                lp = self._route_path(lp, "read-file")
            banks, err = audio_banks_for(lp, (qs.get("em") or [""])[0])
            if err:
                return self._send(400, {"ok": False, "error": err})
            return self._send(200, {"ok": True,
                                    "banks": ["natives/STM/" + b for b in banks]})
        if path == "/api/audio-list":
            items = audio_list((qs.get("dir") or [""])[0])
            return self._send(200, {"ok": True, "count": len(items),
                                    "files": self._audio_urls(items)})
        if path == "/api/audio-file":
            return self._serve_audio_file(qs)
        if path == "/api/convert-state":
            extract = (qs.get("dir") or [""])[0] or _cfg_extract()
            if extract:
                extract = self._route_path(extract, "read-dir")
            return self._send(200, ch90_convert_state(
                (qs.get("id") or [""])[0], extract, self._route_path,
                subdir=(qs.get("subdir") or ["0000"])[0],
                em=(qs.get("em") or [""])[0],
                variant=(qs.get("variant") or [""])[0],
                char_cls=(qs.get("char") or ["ch90"])[0]))
        if path == "/api/enemies":
            lp = (qs.get("list") or [""])[0] or _cfg_list()
            if lp:
                lp = self._route_path(lp, "read-file")
            return self._send(200, list_enemies(lp))
        if path == "/api/enemy-files":
            lp = (qs.get("list") or [""])[0] or _cfg_list()
            if lp:
                lp = self._route_path(lp, "read-file")
            return self._send(200, enemy_files(lp, (qs.get("em") or [""])[0],
                                               (qs.get("kind") or [""])[0],
                                               variant=(qs.get("variant") or [""])[0]))
        if path == "/api/unpack-mod3":
            directory = (qs.get("dir") or [""])[0]
            if directory:
                directory = self._route_path(directory, "read-dir")
            return self._send(200, list_unpacked_mod3(directory))
        if path == "/api/glb-models":
            directory = self._route_path((qs.get("dir") or [""])[0] or GLB_ROOT, "read-dir")
            items = list_glb_models(directory)
            return self._send(200, {"ok": True, "count": len(items),
                                    "models": items, "root": DATA,
                                    "modelRoot": GLB_ROOT})
        if path == "/api/motlists":
            items = list_motlists((qs.get("dir") or [""])[0])
            return self._send(200, {"ok": True, "count": len(items), "motlists": items})
        if path == "/api/motlist-clips":
            return self._send(200, list_motlist_clips((qs.get("path") or [""])[0]))
        if path == "/api/paths":
            return self._get_state(CONFIG_FILE, paths=True)
        if path == "/api/paks":
            return self._send(200, _paks_payload((qs.get("dir") or [""])[0]))
        if path == "/api/pak-find":
            return self._send(200, _pak_find_payload(
                (qs.get("dir") or [""])[0], (qs.get("path") or [""])[0]))
        if path == "/api/unpack/scan":
            gen = (qs.get("gen") or ["mhws"])[0].strip().lower()
            if gen not in ("mhw", "mhr", "mhws"):
                return self._send(400, {"ok": False, "error": "未知的 gen"})
            return self._send(200, _unpack_scan(gen, (qs.get("dir") or [""])[0]))
        if path == "/api/unpack/find":
            gen = (qs.get("gen") or [""])[0].strip().lower()
            if gen not in ("mhw", "mhr", "mhws"):
                return self._send(400, {"ok": False, "error": "未知的 gen"})
            return self._send(200, _unpack_find(gen, (qs.get("dir") or [""])[0],
                                                (qs.get("path") or [""])[0]))
        if path == "/api/unpack/enemy-state":
            gen = (qs.get("gen") or [""])[0].strip().lower()
            if gen not in ("mhw", "mhr", "mhws"):
                return self._send(400, {"ok": False, "error": "未知的 gen"})
            return self._send(200, enemy_unpacked_state(
                gen, (qs.get("dir") or [""])[0], (qs.get("em") or [""])[0],
                (qs.get("variant") or [""])[0]))
        if path == "/api/unpack/enemies":
            gen = (qs.get("gen") or [""])[0].strip().lower()
            if gen not in ("mhw", "mhr", "mhws"):
                return self._send(400, {"ok": False, "error": "未知的 gen"})
            lp = (qs.get("list") or [""])[0]
            if not lp and gen != "mhw":
                lp = _cfg_gen_list(gen)
            return self._send(200, _unpack_enemies(gen, (qs.get("dir") or [""])[0], lp))
        if path == "/api/unpack/enemy-files":
            gen = (qs.get("gen") or [""])[0].strip().lower()
            if gen not in ("mhw", "mhr", "mhws"):
                return self._send(400, {"ok": False, "error": "未知的 gen"})
            lp = (qs.get("list") or [""])[0]
            if not lp and gen != "mhw":
                lp = _cfg_gen_list(gen)
            kinds = []
            for raw in qs.get("kinds") or []:
                kinds.extend(part.strip() for part in raw.split(",") if part.strip())
            return self._send(200, _unpack_enemy_files(
                gen, (qs.get("dir") or [""])[0], lp, (qs.get("em") or [""])[0],
                kinds, (qs.get("kind") or [""])[0], (qs.get("variant") or [""])[0]))
        if path == "/api/browse":
            ext = (qs.get("ext") or [""])[0]
            exts = tuple(e for e in ext.split(",") if e in (".glb", ".gltf"))
            directory = (qs.get("dir") or [""])[0]
            if directory:
                directory = str(local_path(directory, DATA))
            return self._send(200, list_dirs(directory, exts))
        if path == "/api/file":
            full = (qs.get("path") or [""])[0]
            if not full:
                raise RequestError(400, "缺少文件路径")
            file = Path(full)
            if file.suffix.lower() not in PREVIEW_EXTS or (file.suffix.lower() == ".json" and file.name != "catalog.json"):
                raise RequestError(403, "文件类型不可预览")
            return self._send_file(file, private=True)
        if path == "/api/glb-info":
            target = (qs.get("path") or [""])[0]
            if not target or Path(target).suffix.lower() != ".glb":
                raise RequestError(400, "需要 GLB 文件")
            return self._send(200, glb_info(target))
        if path == "/api/detect":
            return self._send(200, self._detected((qs.get("dir") or [""])[0]))
        if path == "/api/detect-game":
            return self._send(200, detect_game_dir(
                (qs.get("gen") or [""])[0], (qs.get("dir") or [""])[0]))
        if path == "/api/detect-game-auto":
            return self._send(200, auto_detect_game_dir((qs.get("gen") or [""])[0]))
        if path == "/api/default-extract-dir":
            return self._send(200, {"ok": True,
                                    "dir": default_extract_dir((qs.get("gen") or [""])[0])})
        if path.startswith("/api/"):
            raise RequestError(404, "接口不存在")
        return self._send_file(static_path(DIST, path))

    def _post(self, path):
        if path not in {"/api/convert", "/api/convert-ch90", "/api/rise-convert",
                        "/api/export-motions", "/api/export-anim", "/api/concat-anim"}:
            return self._run_post(path)
        # The request paths have already been authorized and normalized by _dispatch.
        key = (path, json.dumps(self._body, sort_keys=True, separators=(",", ":")))
        with self.server.conversion_lock:
            if key in self.server.active_conversions:
                raise RequestError(409, "相同的转换任务正在执行，请等待完成后再试")
            self.server.active_conversions.add(key)
        try:
            return self._run_post(path)
        finally:
            with self.server.conversion_lock:
                self.server.active_conversions.discard(key)

    def _run_post(self, path):
        if path == "/api/grant":
            target = self.server.access.add(self._body.get("path"), self._body.get("kind"), DATA)
            return self._send(200, {"ok": True, "path": str(target)})
        if path == "/api/open":
            folder = self._body.get("path")
            if not folder or not os.path.isdir(folder):
                raise RequestError(404, "目录不存在")
            try:
                os.startfile(folder)
            except OSError as exc:
                return self._send(500, {"ok": False, "error": str(exc)})
            return self._send(200, {"ok": True, "path": folder})
        if path == "/api/names":
            return self._write_names()

        if path == "/api/config":
            return self._write_config()

        if path == "/api/paths":
            return self._write_config(paths=True)

        if path == "/api/pak-extract":
            return self._do_pak_extract()

        if path == "/api/unpack/extract":
            return self._do_unpack_extract()

        if path == "/api/unpack/enemy-extract":
            return self._do_unpack_enemy_extract()

        if path == "/api/enemy-extract":
            return self._do_enemy_extract()

        if path == "/api/convert-ch90":
            return self._do_convert_ch90()

        if path == "/api/audio-extract":
            return self._do_audio_extract()

        if path == "/api/export-anim":
            return self._do_export_anim()

        if path == "/api/concat-anim":
            return self._do_concat_anim()

        if path == "/api/inspect":
            return self._do_inspect()

        if path == "/api/motions":
            return self._do_motions()

        if path == "/api/preview":
            return self._do_preview_source()
        if path == "/api/convert":
            return self._do_convert()

        if path == "/api/mkdir":
            data = self._read_json_body() or {}
            parent = str(data.get("parent") or "").strip()
            name = str(data.get("name") or "").strip()
            if not parent or not name:
                return self._send(400, {"ok": False, "reason": "缺少 parent / name"})
            if any(c in name for c in '\\/:*?"<>|'):
                return self._send(400, {"ok": False, "reason": "名字里有非法字符"})
            parent = local_path(parent, DATA)
            if name in (".", "..") or not parent.is_dir():
                return self._send(400, {"ok": False, "reason": "上级目录或名称无效"})
            target = self._route_path(str(parent / name), "write-dir")
            try:
                os.makedirs(target, exist_ok=True)
            except OSError as exc:
                return self._send(200, {"ok": False, "reason": str(exc)})
            return self._send(200, {"ok": True, "path": target})

        if path == "/api/export-motions":
            return self._do_export()

        if path == "/api/scan-actions":
            data = self._read_json_body() or {}
            gen = str(data.get("gen") or "").strip().lower()
            directory = str(data.get("dir") or "").strip()
            mod3 = str(data.get("mod3") or "").strip()
            root = str(data.get("root") or "").strip()
            if directory:
                directory = self._route_path(directory, "read-dir")
            if root:
                root = self._route_path(root, "read-dir")
            if mod3:
                mod3 = self._route_path(mod3, "read-file")
            return self._send(200, scan_actions(
                gen, directory, mod3, root,
                str(data.get("em") or ""), str(data.get("variant") or "00")))

        if path == "/api/rise-convert":
            return self._do_rise_convert()

        if path == "/api/ctc":
            return self._do_ctc()

        return self._send(404, {"error": "unknown endpoint"})

    def _do_ctc(self):
        """解析 MHW CTC 或烘焙一份独立 GLB。"""
        data = self._read_json_body() or {}
        _require_legacy_conversion("CTC", "ctcBake" if data.get("bake") else "ctcInspect")
        if not data.get("ctc"):
            raise RequestError(400, "需要 CTC 文件")
        ctc = self._route_path(data["ctc"], "read-file")
        log = ""
        try:
            if not data.get("bake"):
                proc = _legacy_tool("ctcInspect", [ctc], timeout=120)
                if proc.returncode:
                    raise ValueError(proc.stderr.strip() or "CTC 解析失败")
                return self._send(200, json.loads(proc.stdout))
            if not data.get("model") or not data.get("out"):
                raise RequestError(400, "需要源模型和独立的烘焙输出")
            model = self._route_path(data["model"], "read-file")
            out = self._route_path(data["out"], "write-file")
            if same_output(model, out) or same_output(ctc, out):
                raise RequestError(400, "CTC 烘焙输出不能覆盖输入")
            clip = data.get("baseClip")
            options = []
            if clip == "static":
                options = ["--static"]
            elif clip is not None:
                if type(clip) is not int or clip < 0:
                    raise RequestError(400, "基础动作需为非负整数索引或 static")
                options = ["--clip", str(clip)]
            with staging_dir(Path(out).parent) as work:
                candidate = work / "ctc.glb"
                proc = _legacy_tool("ctcBake", [model, ctc, candidate, *options])
                log = (proc.stdout + proc.stderr)[-3000:]
                if proc.returncode:
                    raise ValueError(proc.stderr.strip() or "CTC 烘焙失败")
                physics = _legacy_bake_info(candidate)
                os.replace(candidate, out)
            return self._send(200, {"ok": True, "path": out, "physics": physics, "log": log})
        except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
            return self._send(500, {"ok": False, "error": str(exc), "log": log})

    def _do_rise_convert(self):
        """Rise 模型与动作转换，按请求烘焙物理到独立候选。"""
        data = self._read_json_body() or {}
        shell_size = data.get("shellSize", 1024)
        if type(shell_size) is not int or shell_size not in (512, 1024, 2048):
            raise RequestError(400, "底绒贴图上限应为 512、1024 或 2048")
        raw_clips = data.get("clips") or []
        if not isinstance(raw_clips, list):
            raise RequestError(400, "clips 需要列表")
        clips = []
        for clip in raw_clips:
            if not isinstance(clip, dict) or not clip.get("mot"):
                raise RequestError(400, "动作条目需要 motlist 路径")
            index = clip.get("index")
            if type(index) is not int or index < 0:
                raise RequestError(400, "动作索引需为非负整数")
            clips.append({"mot": self._route_path(clip["mot"], "read-file"), "index": index})
        operations = ["riseGeometry"]
        if data.get("motlist") or clips:
            operations.append("riseAnimation")
        if data.get("physics"):
            operations.append("risePhysics")
        _require_legacy_conversion("Rise", *operations)
        if not data.get("mesh") or not data.get("out"):
            raise RequestError(400, "需要 mesh 和输出路径")
        mesh = self._route_path(data["mesh"], "read-file")
        out = self._route_path(data["out"], "write-file")
        mdf = self._route_path(data["mdf"], "read-file") if data.get("mdf") else None
        tex = self._route_path(data["texRoot"], "read-dir") if data.get("texRoot") else None
        motlist = self._route_path(data["motlist"], "read-file") if data.get("motlist") else None
        phys = self._route_path(data["physics"], "read-file") if data.get("physics") else None
        if any(source and same_output(source, out) for source in (mesh, mdf, motlist, phys)):
            raise RequestError(400, "Rise 输出不能覆盖输入")
        if phys and not Path(phys).is_file():
            return self._send(400, {"ok": False, "stage": "physics",
                                    "error": "指定的 Rise 物理文件不存在或不是文件", "log": ""})

        log = ""
        physics = None
        physics_skipped = False
        fur = data.get("furShells") is True
        added, warnings, coats, missing = [], [], {}, set()
        if mdf and tex:
            stm = Path(tex) / "natives" / "STM"
            game = data.get("riseGame")
            # Both optional paths have already been checked by POST_SCOPES.
            if not (game and data.get("riseExtract") and Path(data["riseExtract"]) == stm.resolve()
                    and stm.resolve().is_relative_to(Path(tex)) and Path(mdf).is_relative_to(stm.resolve())):
                game = None
            added, warnings, coats, missing = _rise_dependencies(
                [mdf], stm, game, _cfg_gen_list("mhr"), fur)
        elif fur:
            warnings.append("缺少 MDF 或贴图目录，无法生成附加毛层")
        geometry_preview = None
        stage = "geometry"
        exit_code = None
        stage_labels = {"geometry": "模型转换", "motion": "动画合并", "physics": "Rise 物理烘焙", "publish": "GLB 发布"}

        def run_stage(operation, args):
            nonlocal log, exit_code
            exit_code = None
            process = _legacy_tool(operation, args)
            exit_code = process.returncode
            log += (process.stdout or "") + (process.stderr or "")
            if exit_code:
                messages = (process.stderr or process.stdout or "").strip().splitlines()
                reason = f"：{messages[-1][:300]}" if messages else ""
                raise ValueError(f"{stage_labels[stage]}失败（退出码 {exit_code}）{reason}")

        try:
            with staging_dir(Path(out).parent) as work:
                model = work / "model.glb"
                args = [mesh, model, "--scale", data.get("scale", 0.05),
                        "--tex-size", data.get("texSize", 0)]
                if mdf:
                    args += ["--mdf", mdf]
                if tex:
                    args += ["--tex-root", tex]
                if data.get("furShells") is True:
                    args += ["--fur-shells", "--shell-size", str(shell_size)]
                run_stage("riseGeometry", args)
                if not model.is_file():
                    raise ValueError("模型转换未生成 GLB")
                geometry = read_complete_glb(model, mesh=True)
                coat_status = _rise_coat_status(geometry, coats, missing, fur)
                if added:
                    warnings.append(f"已补齐 {len(added)} 张材质贴图")
                if coat_status:
                    warnings.append(coat_status)
                if clips:
                    # 弹窗里选的多个动作（同一只怪的多个 motlist/clip）：走 convert-mix
                    stage = "motion"
                    animated = work / "animated.glb"
                    try:
                        mix_code, mix_log = run_export_anim(
                            str(model), str(animated), clips, _motion_flags(data))
                        log += mix_log
                        if mix_code != 0 or not animated.is_file():
                            raise ValueError("动画合并失败（退出码 %s）%s" % (
                                mix_code, _log_tail(mix_log)))
                        animation_doc = read_complete_glb(animated, mesh=True)
                        if not any(animation.get("channels") for animation in animation_doc.get("animations", [])):
                            raise ValueError("动画合并未生成有效动作")
                    except (OSError, ValueError, subprocess.TimeoutExpired):
                        if not phys:
                            try:
                                geometry_preview = _retain_rise_geometry(model)
                            except (OSError, ValueError) as preview_error:
                                log += f"\n仅几何预览保留失败：{preview_error}\n"
                        raise
                    model = animated
                elif motlist:
                    stage = "motion"
                    animated = work / "animated.glb"
                    try:
                        run_stage("riseAnimation", [model, motlist, animated, data.get("clip") or 0])
                        if not animated.is_file():
                            raise ValueError("动画合并未生成 GLB")
                        animation_doc = read_complete_glb(animated, mesh=True)
                        if not any(animation.get("channels") for animation in animation_doc.get("animations", [])):
                            raise ValueError("动画合并未生成有效动作")
                    except (OSError, ValueError, subprocess.TimeoutExpired):
                        if not phys:
                            try:
                                geometry_preview = _retain_rise_geometry(model)
                            except (OSError, ValueError) as preview_error:
                                log += f"\n仅几何预览保留失败：{preview_error}\n"
                        raise
                    model = animated
                if phys:
                    stage = "physics"
                    candidate = work / "baked.glb"
                    try:
                        run_stage("risePhysics", [model, phys, candidate])
                    except ValueError as exc:
                        # mod_rd 的共享 chain 属于带附加骨骼的共享网格；主网格
                        # （如 ec001 的 00/mod 只有 7 骨，chain 需要 Honey_02）没有
                        # 对应链组时不应让整个模型导出失败。跳过物理，保留动画 GLB。
                        if "没有匹配到可烘焙的骨骼链" not in str(exc):
                            raise
                        physics = None
                        physics_skipped = True
                        log += "\n没有匹配到当前网格的 Rise 物理链组，已跳过物理烘焙，导出无物理版本。\n"
                    else:
                        if not candidate.is_file():
                            raise ValueError("Rise 物理烘焙未生成 GLB")
                        physics = _legacy_bake_info(candidate, mesh=True)
                        model = candidate
                stage = "publish"
                exit_code = None
                animation_count = len(read_complete_glb(model, mesh=True).get("animations", []))
                # 目标被系统保护（只读/ACL 异常）时换名，保证能落地
                out = str(claim_output(Path(out)))
                self._route_path(out, "write-file")
                os.replace(model, out)
        except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
            timed_out = isinstance(exc, subprocess.TimeoutExpired)
            if timed_out:
                log += "".join(part.decode("utf-8", "replace") if isinstance(part, bytes) else (part or "")
                               for part in (exc.stdout, exc.stderr))
            error = f"{stage_labels[stage]}超时（{exc.timeout} 秒）" if timed_out else str(exc)
            response = {"ok": False, "stage": stage, "error": error, "log": log[-3000:]}
            if timed_out:
                response["timedOut"] = True
            if exit_code is not None:
                response["exitCode"] = exit_code
            if not phys and stage == "motion":
                if geometry_preview:
                    response.update(partial=True, path=geometry_preview)
                return self._send(200, response)
            return self._send(504 if timed_out else 500, response)
        motion_source = "clips" if clips else ("motlist" if motlist else "none")
        return self._send(200, {"ok": True, "path": out, "physics": physics,
                                "physicsSkipped": physics_skipped,
                                "materialInfo": "；".join(warnings),
                                "animations": animation_count, "motionSource": motion_source,
                                "log": log[-3000:]})

    def _send_inspection(self, info, log, fallback, **defaults):
        if info and info.get("ok") is True:
            return self._send(200, {**info, **defaults})
        if info and info.get("ok") is False:
            failure = {**info, "error": info.get("error") or info.get("reason") or fallback}
            if "exitCode" in failure:
                return self._send(500, {**failure, "log": log})
            return self._send(200, failure)
        return self._send(500, {"ok": False, "error": fallback, "log": log})

    def _do_inspect(self):
        """读模型信息（骨骼 / 材质 / 贴图状态 / 动作库），不做转换。"""
        data = self._read_json_body() or {}
        det = self._detected(data.get("dir") or "")
        if not det.get("ok"):
            return self._send(400, {"ok": False,
                                    "error": det.get("reason"), "log": ""})
        info, err = run_convert_json([det["mod3"], "--inspect"])
        return self._send_inspection(info, err, "解析模型失败", defaultOut=det["defaultOut"],
                                     defaultMotionDir=det["defaultMotionDir"])

    def _do_motions(self):
        """列出某个 lmt 的动作清单（序号 / 时长 / 通道数 / 是否循环）。"""
        data = self._read_json_body() or {}
        mod3 = data.get("mod3")
        if not mod3:
            det = self._detected(data.get("dir") or "")
            if not det.get("ok"):
                return self._send(400, {"ok": False,
                                        "error": det.get("reason"), "log": ""})
            mod3 = det["mod3"]
        args = [mod3, "--inspect-motions"]
        if data.get("lmt"):
            args += ["--lmt", str(data["lmt"])]
        info, err = run_convert_json(args)
        return self._send_inspection(info, err, "读取动作失败")

    def _do_preview_source(self):
        """按「预览配置」把**原模型**转一份临时 GLB，直接丢进视口播放。

        为什么需要：以前只能预览**已经转换**的 GLB，等于要先把参数赌一遍才知道
        转出来对不对。现在点「预览原模型」就能看到原模的几何/材质/动作，再决定
        转换参数。

        代价与取舍：
          * convert.py 里 `Mod3.marshall()` 解析 11 MB 的 mod3 就要 **18 秒**
            （纯 Python 逐条 struct.unpack），再加贴图与几何 → 首次约 30~40 秒。
            所以**改参数不可能重新转换**（做不到「实时」）；实时调节交给前端，
            直接改已加载模型的材质属性。
          * 结果按「mod3 内容 + 参数」哈希缓存：同一组参数第二次点是秒开。
          * 勾选的动作**全部**嵌入（体积换切换自由）：每个动作约 0.5~1 MB。
        """
        data = self._read_json_body() or {}
        det = self._detected(data.get("dir") or "")
        if not det.get("ok"):
            return self._send(400, {"ok": False, "error": det.get("reason"), "log": ""})
        mod3 = det["mod3"]
        # texSize=0 是合法值（= 原图）；不能用 `or 512` 兜底，否则「使用原图」永远变成 512
        tex_raw = data.get("texSize")
        tex = 512 if tex_raw is None else int(tex_raw)
        lod = int(data.get("lod") or 1)
        # 勾了几个就嵌几个：左侧「模型自带动作」列表里能直接点播任意一个，
        # 不用为了看另一个动作重新转一遍（早期只嵌前 2 个，换个动作就得重来）
        specs = [str(s) for s in (data.get("animSpecs") or [])]

        model_path = os.path.abspath(mod3)
        model_key = hashlib.sha256(os.path.normcase(model_path).encode("utf-8")).hexdigest()[:20]
        out_dir = Path(DATA) / ".tmp" / "preview" / "inputs-v1" / model_key
        key_src = json.dumps({
            "mod3": model_path, "tex": tex, "lod": lod,
            "specs": specs, "ext": bool(data.get("materialExt", True)),
            "blend": data.get("blendStrength"), "smooth": data.get("animSmoothMs"),
        }, sort_keys=True, ensure_ascii=False)
        key = hashlib.sha256(key_src.encode("utf-8")).hexdigest()[:24]
        base = Path(DATA).resolve() / ".tmp" / "preview"
        if not out_dir.resolve().is_relative_to(base):
            raise RequestError(403, "预览缓存路径越界")
        index = out_dir / f"{key}.json"
        if data.get("force") is not True and index.is_file():
            try:
                with state_lock(index):
                    saved, _ = read_state(index)
                digest = saved.get("sha256", "")
                manifest = saved.get("inputs", {})
                if (re.fullmatch(r"[0-9a-f]{64}", digest) and manifest.get("reusable") is True
                        and model_path in manifest.get("files", {}) and manifest_matches(manifest)):
                    cached = out_dir / f"{key}-{digest}.glb"
                    if file_sha256(cached) == digest:
                        os.utime(cached, None)
                        return self._send(200, {"ok": True, "path": str(cached), "cached": True,
                                                "secs": 0, "log": "(命中预览缓存)"})
            except (OSError, ValueError, TypeError, AttributeError):
                pass

        # 不带 --no-spring：弹簧骨骼只是解析一个 .spn2，几乎不花时间，
        # 但少了它尾巴/翅膀就没有惯性，预览和最终转换的手感会不一致
        # 预览固定走快速贴图编码：预览只用来判断观感，不需要无损大图
        args = ["--tex-size", str(tex), "--lod", str(lod), "--tex-fast"]
        if data.get("materialExt") is False:
            args += ["--no-material-ext"]
        if data.get("blendStrength") is not None:
            args += ["--blend-strength", str(float(data["blendStrength"]))]
        if data.get("animSmoothMs") is not None:
            args += ["--anim-smooth-ms", str(float(data["animSmoothMs"]))]
        anim_args, anim_file = _anim_spec_args(specs)
        args += anim_args
        started = time.monotonic()
        log = ""
        try:
            with staging_dir(out_dir) as work:
                candidate, observed = work / "preview.glb", work / "inputs.json"
                rc, log = run_convert([mod3, str(candidate), *args, "--dependency-manifest", str(observed)])
                if rc != 0:
                    return self._send(200, {"ok": False, "error": "预览转换失败",
                                            "secs": round(time.monotonic() - started, 1), "log": log})
                read_complete_glb(candidate, mesh=True, strict_alignment=True)
                manifest = json.loads(observed.read_bytes())
                if model_path not in manifest.get("files", {}) or not manifest_matches(manifest):
                    raise ValueError("预览依赖已变化，请重试")
                digest = file_sha256(candidate)
                out = out_dir / f"{key}-{digest}.glb"
                cacheable = manifest.get("reusable") is True
                with state_lock(index):
                    if not out.is_file() or file_sha256(out) != digest:
                        os.replace(candidate, out)
                    else:
                        os.utime(out, None)
                    if cacheable:
                        observed.write_text(json.dumps({"sha256": digest, "inputs": manifest}, ensure_ascii=False), encoding="utf-8")
                        os.replace(observed, index)
            self._prune_previews(out_dir, out)
        except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
            return self._send(200, {"ok": False, "error": f"预览转换失败：{exc}",
                                    "secs": round(time.monotonic() - started, 1), "log": log})
        finally:
            if anim_file:
                try:
                    os.unlink(anim_file)
                except OSError:
                    pass
        return self._send(200, {"ok": True, "path": str(out), "cached": False, "cacheable": cacheable,
                                "secs": round(time.monotonic() - started, 1), "log": log})

    @staticmethod
    def _prune_previews(directory, current):
        # Keep a grace period so a just-returned URL can still be opened by another request.
        try:
            peers = sorted((path.stat().st_mtime, path) for path in directory.glob("*.glb") if path != current)
        except OSError:
            return
        cutoff = time.time() - 3600
        for stamp, path in peers[:-2]:
            if stamp < cutoff:
                try:
                    path.unlink()
                except OSError:
                    pass

    def _do_convert(self):
        data = self._read_json_body() or {}
        folder = data.get("dir") or ""
        out = data.get("out") or ""
        det = self._detected(folder)
        if not det.get("ok"):
            return self._send(400, {"ok": False, "error": det.get("reason"),
                                    "log": ""})
        out_path = self._route_path(out or det["defaultOut"], "write-file")
        args = [det["mod3"], out_path]
        if data.get("texSize"):
            args += ["--tex-size", str(int(data["texSize"]))]
        if data.get("normalSize"):
            args += ["--normal-size", str(int(data["normalSize"]))]
        if data.get("rmtSize"):
            args += ["--rmt-size", str(int(data["rmtSize"]))]
        if data.get("blendStrength") is not None:
            args += ["--blend-strength", str(float(data["blendStrength"]))]
        if data.get("shellMinAlpha") is not None:
            args += ["--shell-min-alpha", str(float(data["shellMinAlpha"]))]
        if data.get("interp"):
            # baked = 逐帧等距采样 + LINEAR（与 Blender 导出 glTF 一致）
            # cubic = 稀疏关键帧 + CUBICSPLINE
            args += ["--interp", str(data["interp"])]
        # 材质 alpha / 折射全部由 convert.py 从 mrl3 属性块自动判定，
        # 这里不再有 --force-alpha：写死 "ice:..." 只对冰属性模型成立。
        if data.get("materialExt") is False:
            args += ["--no-material-ext"]
        if data.get("animSmoothMs") is not None:
            args += ["--anim-smooth-ms", str(float(data["animSmoothMs"]))]
        # 缩放通道（usage=2）：默认保留（呼吸/挤压拉伸），取消勾选则丢弃
        if data.get("scaleDamp") is not None:
            args += ["--scale-damp", str(float(data["scaleDamp"]))]
        # 实时预览面板里调过的材质参数：导出时必须原样带上，否则「预览调到满意、
        # 导出又变回去」。倍率语义（1 = 保持 mrl3 的值），见 convert.py 的注释。
        if data.get("normalStrength") is not None:
            args += ["--normal-strength", str(float(data["normalStrength"]))]
        if data.get("metalScale") is not None:
            args += ["--metal-scale", str(float(data["metalScale"]))]
        if data.get("roughScale") is not None:
            args += ["--rough-scale", str(float(data["roughScale"]))]
        if data.get("transmissionScale") is not None:
            args += ["--transmission-scale", str(float(data["transmissionScale"]))]
        if data.get("doubleSided") is False:
            args += ["--single-sided"]
        # 动作完全由用户在列表里勾 —— 后端没有任何按模型名写死的动作集，
        # 换一只怪也走同一条路径（列表由 /api/motions 从 lmt 里读出来）。
        anim_args, anim_file = _anim_spec_args(data.get("animSpecs") or [])
        args += anim_args
        if data.get("lmt"):
            args += ["--lmt", str(data["lmt"])]
        try:
            rc, log = run_convert(args)
        finally:
            if anim_file:
                try:
                    os.unlink(anim_file)
                except OSError:
                    pass
        ok = rc == 0 and os.path.isfile(out_path)
        return self._send(200, {"ok": ok, "out": out_path, "name": det["name"],
                                "rc": rc, "log": log,
                                "info": glb_info(out_path) if ok else None})

    def _do_audio_extract(self):
        if pak_service is None or wwise_bank is None:
            return self._send(503, {"ok": False, "error": "缺少 pak/wwise 模块"})
        data = self._read_json_body() or {}
        em = str(data.get("em") or "").strip()
        game = str(data.get("game") or "").strip() or _cfg_path("game-dir")
        lp = str(data.get("list") or "").strip() or _cfg_list()
        if not re.fullmatch(r"em[0-9]+", em, re.I) or not game:
            return self._send(400, {"ok": False, "error": "需要 em 和 game"})
        game = self._route_path(game, "read-dir")
        if lp:
            lp = self._route_path(lp, "read-file")
        banks, err = audio_banks_for(lp, em)
        if err:
            return self._send(400, {"ok": False, "error": err})
        if not banks:
            return self._send(400, {"ok": False, "error": "该怪物没有 sbnk"})
        out_root = self._route_path(os.path.join(AUDIO_ROOT, em), "write-dir")
        try:
            with state_lock(Path(out_root) / ".audio-extract"):
                return self._extract_audio_batch(em, game, banks, out_root)
        except StateBusy:
            return self._send(503, {"ok": False, "error": "同一音频输出目录正在处理，请稍后重试"})
        except Exception as exc:        # noqa: BLE001
            return self._send(500, {"ok": False, "error": "解包失败：%s" % exc})

    def _extract_audio_batch(self, em, game, banks, out_root):
        total = 0
        valid_banks = 0
        files = []
        details = []
        scope = Path(out_root)
        for rel in banks:
            got = pak_service.extract_asset(game, "natives/STM/" + rel, out_root)
            if not got.get("ok"):
                details.append({"bank": rel, "stage": "extract", "error": got.get("error") or "音库解包失败"})
                continue
            bank_file = got["out"]
            bank_dir = os.path.splitext(bank_file)[0] + "_wav"
            if not _inside(bank_dir, scope):
                details.append({"bank": rel, "stage": "extract", "error": "音频输出越界"})
                continue
            media, err2 = wwise_bank.split_bank(bank_file, bank_dir)
            if err2:
                details.append({"bank": rel, "stage": "bank", "error": str(err2), "errorCode": err2.code})
                continue
            valid_banks += 1
            ok_n = 0
            failures = []
            for m in media:
                wem = m["path"]
                wav = os.path.splitext(wem)[0] + ".wav"
                if _inside(wav, scope):
                    info, error = wwise_bank.to_wav(wem, wav)
                else:
                    info, error = None, "WAV 输出越界"
                if not info:
                    failure = {"mediaId": f"{m['id']:08x}", "error": error or "转码失败"}
                    if _inside(wem, scope) and os.path.isfile(wem):
                        failure["wem"] = os.path.relpath(wem, out_root)
                    failures.append(failure)
                    continue
                ok_n += 1
                files.append(audio_list_item(wav, out_root))
                try:
                    os.remove(wem)
                except OSError:
                    pass
            total += len(media)
            detail = {"bank": rel, "media": len(media), "wav": ok_n}
            if failures:
                detail.update(stage="transcode", failures=failures,
                              error=f"{len(failures)} 段转码失败，{failures[0]['error']}")
            details.append(detail)
        files.sort(key=lambda item: item["rel"].lower())
        retained = sum("wem" in failure for detail in details for failure in detail.get("failures", ()))
        result = {"ok": True, "partial": bool(files and any("error" in detail for detail in details)),
                  "em": em, "banks": len(banks), "media": total, "wav": len(files), "retainedWem": retained,
                  "out": out_root, "details": details, "files": self._audio_urls(files)}
        if not files:
            if total:
                failed = next(detail for detail in details if detail.get("stage") == "transcode")
                result.update(ok=False, stage="transcode", error=f"没有生成可试听 WAV，{failed['error']}")
            elif valid_banks:
                result.update(ok=False, stage="media", error="音库没有可提取的媒体，无可试听音频")
            else:
                failed = next((detail for detail in details if detail.get("stage") == "bank"), details[0])
                label = "音库损坏" if failed["stage"] == "bank" else "音库解包失败"
                result.update(ok=False, stage=failed["stage"], error=f"{label}：{failed['bank']}（{failed['error']}）")
        return self._send(200, result)

    def _do_convert_ch90(self):
        data = self._read_json_body() or {}
        tex_size = data.get("texSize", 0)
        if type(tex_size) is not int or not 0 <= tex_size <= 4096:
            raise RequestError(400, "贴图长边上限应为 0 至 4096 的整数")
        cid = str(data.get("id") or "").strip()
        name = str(data.get("name") or "").strip()
        subdir = str(data.get("subdir") or "0000").strip()
        try:
            char_cls = normalize_char_class(data.get("char") or "ch90")
        except ValueError as exc:
            return self._send(400, {"ok": False, "error": str(exc)})
        em = str(data.get("em") or "").strip()
        variant = str(data.get("variant") or "").strip()
        extract = str(data.get("dir") or "").strip() or _cfg_extract()
        if extract:
            extract = self._route_path(extract, "read-dir")
        raw_clips = data.get("clips") or []
        if not isinstance(raw_clips, list):
            return self._send(400, {"ok": False, "error": "clips 需要列表"})
        clips = []
        for clip in raw_clips:
            if not isinstance(clip, dict) or not clip.get("mot"):
                return self._send(400, {"ok": False, "error": "动作条目需要 motlist 路径"})
            index = clip.get("index")
            if type(index) is not int or index < 0:
                return self._send(400, {"ok": False, "error": "动作索引需为非负整数"})
            clips.append({"mot": self._route_path(clip["mot"], "read-file"), "index": index})
        state = ch90_convert_state(cid, extract, self._route_path, name=name,
                                   subdir=subdir, em=em, variant=variant, char_cls=char_cls)
        if not state.get("ok"):
            return self._send(400, state)
        if not state["ready"] and not state.get("canPrep"):
            return self._send(400, {
                "ok": False,
                "error": "还缺：" + "、".join(state["missing"]),
                "missing": state["missing"],
            })
        out = Path(state["out"])
        physical = out.with_name(out.stem + "_物理.glb")
        self._route_path(str(out), "write-file")
        self._route_path(str(physical), "write-file")
        log = ""
        size = 0
        published_physical = False
        try:
            with staging_dir(out.parent) as work:
                code, log = run_convert_ch90(cid, state["dataRoot"], work, subdir, char_cls,
                                            tex_size=tex_size, full_normal=data.get("fullNormal") is True)
                if code == 0:
                    # convert_batch 产物以 <char>_<cid>[_<subdir>] 命名，提交时再改成用户自定义文件名
                    stem = _ch90_stem(cid, subdir, char_cls)
                    source = work / (stem + ".glb")
                    source_physical = work / (stem + "_物理.glb")
                    read_complete_glb(source, mesh=True)
                    if clips:
                        # 原地播放：默认剥 root 位移（避免走/跑/飞类动作把模型带出视野）
                        motion_flags = _motion_flags(data)
                        merged = work / "animated.glb"
                        merge_code, merge_log = run_export_anim(
                            str(source), str(merged), clips, motion_flags)
                        log += "\n--- 动画合并 ---\n" + merge_log[-1500:]
                        if merge_code != 0 or not merged.is_file():
                            raise ValueError("动画合并失败（退出码 %s）%s" % (
                                merge_code, _log_tail(merge_log)))
                        read_complete_glb(merged, mesh=True)
                        source = merged
                        if source_physical.is_file():
                            merged_phys = work / "animated_physics.glb"
                            p_code, p_log = run_export_anim(
                                str(source_physical), str(merged_phys), clips, motion_flags)
                            log += "\n--- 物理动画合并 ---\n" + p_log[-1000:]
                            if p_code == 0 and merged_phys.is_file():
                                read_complete_glb(merged_phys, mesh=True)
                                source_physical = merged_phys
                    # 只有转换成功后、发布前才声明目标；校验或合并失败时保留旧的同名 GLB。
                    # 目标被系统保护（只读/ACL 异常/安全删除钩子）时换名，保证能落地。
                    out = claim_output(out)
                    physical = claim_output(physical)
                    self._route_path(str(out), "write-file")
                    self._route_path(str(physical), "write-file")
                    pairs = [(source, out)]
                    if state["hasPhysicsInput"] or source_physical.is_file():
                        read_complete_glb(source_physical, mesh=True)
                        pairs.append((source_physical, physical))
                    size = source.stat().st_size
                    publish_models(pairs, work)
                    published_physical = len(pairs) > 1
        except (OSError, ValueError, TypeError, KeyError) as exc:
            code = -1
            log += f"\n转换产物未提交：{exc}"
        ok = code == 0
        return self._send(200 if ok else 500, {
            "ok": ok, "id": cid, "char": char_cls, "subdir": subdir, "clips": len(clips),
            "out": str(out), "dataRoot": state["dataRoot"],
            "bytes": size if ok else 0, "rc": code,
            "physicsOut": str(physical) if published_physical else None,
            "log": log[-4000:],
        })

    def _do_enemy_extract(self):
        if pak_service is None:
            return self._send(503, {"ok": False, "error": "pak 服务不可用"})
        data = self._read_json_body() or {}
        em = str(data.get("em") or "").strip()
        game = str(data.get("game") or "").strip() or _cfg_path("game-dir")
        out = str(data.get("out") or "").strip() or _cfg_path("extract-dir")
        kind = str(data.get("kind") or "").strip()
        variant = str(data.get("variant") or "").strip()
        kinds = data.get("kinds") or []
        if not isinstance(kinds, list):
            kinds = []
        offset = max(0, int(data.get("offset") or 0))
        limit = max(0, int(data.get("limit") or 0))
        lp = str(data.get("list") or "").strip() or _cfg_list()
        if not em or not game or not out:
            return self._send(400, {"ok": False,
                                    "error": "需要 em / game / out（先保存目录）"})
        try:
            out = self._route_path(out, "write-dir")
            actual = Path(_pak_extract_root(out)).resolve()
            if not actual.is_relative_to(Path(out).resolve()):
                raise RequestError(403, "解包布局目录越界")
            out = str(actual)
        except (OSError, ValueError) as exc:
            return self._send(400, {"ok": False, "error": str(exc)})
        game = self._route_path(game, "read-dir")
        if lp:
            lp = self._route_path(lp, "read-file")
        got = enemy_files(lp, em, kinds, kind, variant)
        if not got.get("ok"):
            return self._send(400, got)
        all_assets = got["files"]
        if not all_assets:
            return self._send(400, {"ok": False, "error": "该怪物在 list 里没有文件"})
        assets = all_assets[offset:offset + limit] if limit else all_assets[offset:]
        try:
            os.makedirs(out, exist_ok=True)
            results = [pak_service.extract_asset(game, a, out) for a in assets]
        except Exception as exc:            # noqa: BLE001
            return self._send(500, {"ok": False, "error": "提取失败：%s" % exc})
        done = sum(1 for r in results if r.get("ok"))
        missing = [r.get("path") for r in results if not r.get("ok")]
        nxt = offset + len(assets)
        return self._send(200, {"ok": True, "em": em, "done": done,
                                "total": len(results), "out": out,
                                "allTotal": len(all_assets),
                                "offset": offset, "nextOffset": nxt,
                                "remaining": max(0, len(all_assets) - nxt),
                                "meshPath": _pick_mesh(results),
                                "missing": missing[:20],
                                "missingCount": len(missing)})

    def _motion_export_inputs(self, data, min_clips=1):
        base = str(data.get("base") or "").strip()
        out = str(data.get("out") or "").strip()
        clips = data.get("clips") or []
        if not base or not out:
            raise RequestError(400, "需要基底 GLB 和输出路径")
        if not isinstance(clips, list) or len(clips) < min_clips:
            raise RequestError(400, f"至少需要选择 {min_clips} 段动作")
        base = self._route_path(base, "read-file")
        out = self._route_path(out, "write-file")
        selections = []
        for clip in clips:
            index = clip.get("index") if isinstance(clip, dict) else None
            if type(index) is not int or index < 0 or not clip.get("mot"):
                raise RequestError(400, "需要动作文件和非负整数索引")
            selections.append({"mot": self._route_path(clip["mot"], "read-file"), "index": index})
        if any(same_output(source, out) for source in (base, *(clip["mot"] for clip in selections))):
            raise RequestError(400, "输出不能覆盖基底或动作输入")
        return base, out, selections

    def _do_concat_anim(self):
        data = self._read_json_body() or {}
        base, out, clips = self._motion_export_inputs(data, min_clips=2)
        try:
            fade = float(data["fade"]) if data.get("fade") is not None else 0.2
            fps = float(data["fps"]) if data.get("fps") is not None else 60.0
        except (TypeError, ValueError, OverflowError):
            raise RequestError(400, "淡化秒数和帧率需要是有限数值") from None
        if not math.isfinite(fade) or fade < 0 or not math.isfinite(fps) or fps <= 0:
            raise RequestError(400, "淡化秒数需非负，帧率需大于零")
        code, log, result = run_concat_anim(base, out, clips, fade, fps, _motion_flags(data))
        ok = code == 0
        return self._send(200 if ok else 500, {
            "ok": ok, "code": code, "out": out, "bytes": 0, "fade": fade, "fps": fps,
            "log": log[-4000:], **result,
        })

    def _do_export_anim(self):
        data = self._read_json_body() or {}
        base, out, clips = self._motion_export_inputs(data)
        flags = _motion_flags(data)
        code, log = run_export_anim(base, out, clips, flags)
        ok = code == 0 and os.path.isfile(out)
        return self._send(200 if ok else 500, {
            "ok": ok, "code": code, "out": out,
            "bytes": os.path.getsize(out) if os.path.isfile(out) else 0,
            "log": log[-4000:],
        })

    def _do_pak_extract(self):
        if pak_service is None:
            return self._send(503, {"ok": False, "error": "pak 服务不可用"})
        data = self._read_json_body() or {}
        game = str(data.get("game") or "").strip()
        out = str(data.get("out") or "").strip()
        assets = data.get("assets") or []
        if not game or not out:
            return self._send(400, {"ok": False, "error": "缺少 game / out"})
        if not isinstance(assets, list) or not assets:
            return self._send(400, {"ok": False, "error": "assets 为空"})
        try:
            target = _pak_extract_root(out)
            os.makedirs(target, exist_ok=True)
            results = [pak_service.extract_asset(game, str(a), target) for a in assets]
        except Exception as exc:            # noqa: BLE001
            return self._send(500, {"ok": False, "error": "提取失败：%s" % exc})
        done = sum(1 for r in results if r.get("ok"))
        return self._send(200 if done else 422, {"ok": done > 0, "done": done,
                                "total": len(results), "results": results})

    def _do_unpack_extract(self):
        data = self._read_json_body() or {}
        gen = str(data.get("gen") or "").strip().lower()
        game = str(data.get("dir") or "").strip()
        out = str(data.get("out") or "").strip()
        assets = data.get("assets") or []
        if gen not in ("mhw", "mhr", "mhws"):
            return self._send(400, {"ok": False, "error": "未知的 gen"})
        if not game or not out:
            return self._send(400, {"ok": False, "error": "缺少 dir / out"})
        if not isinstance(assets, list) or not assets:
            return self._send(400, {"ok": False, "error": "assets 为空"})
        try:
            os.makedirs(out, exist_ok=True)
        except OSError as exc:
            return self._send(500, {"ok": False, "error": "创建解包目录失败：%s" % exc})
        payload = _unpack_extract(gen, game, out, [str(a) for a in assets])
        return self._send(200 if payload.get("ok") else 422, payload)

    def _do_unpack_enemy_extract(self):
        data = self._read_json_body() or {}
        gen = str(data.get("gen") or "").strip().lower()
        em = str(data.get("em") or "").strip()
        game = str(data.get("dir") or "").strip()
        out = str(data.get("out") or "").strip()
        kind = str(data.get("kind") or "").strip()
        variant = str(data.get("variant") or "").strip()
        kinds = data.get("kinds") or []
        if not isinstance(kinds, list):
            kinds = []
        try:
            offset = max(0, int(data.get("offset") or 0))
            limit = max(0, int(data.get("limit") or 0))
        except (TypeError, ValueError):
            return self._send(400, {"ok": False, "error": "offset / limit 需要是非负整数"})
        lp = str(data.get("list") or "").strip()
        if not lp and gen in ("mhr", "mhws"):
            lp = _cfg_gen_list(gen)
        if gen not in ("mhw", "mhr", "mhws") or not em or not game or not out:
            return self._send(400, {"ok": False, "error": "需要 gen / em / dir / out"})
        if gen == "mhw" and mhw_chunk is None:
            return self._send(503, {"ok": False, "error": "MHW chunk 服务不可用"})
        if gen != "mhw" and pak_service is None:
            return self._send(503, {"ok": False, "error": "pak 服务不可用"})
        wanted = kinds or ([kind] if kind else [])
        try:
            if gen == "mhw":
                got = mhw_chunk.enemy_assets(game, em, wanted, variant)
                if not got.get("ok"):
                    return self._send(400, got)
                all_assets = got["files"]
                base = mhw_chunk.resolve_extract_root(out)
                out_path = str(base)
            else:
                got = (mhr_enemy_files(lp, em, wanted, variant=variant) if gen == "mhr"
                       else enemy_files(lp, em, wanted, variant=variant))
                if not got.get("ok"):
                    return self._send(400, got)
                all_assets = got["files"]
                actual = Path(_pak_extract_root(out)).resolve()
                if not actual.is_relative_to(Path(out).resolve()):
                    raise RequestError(403, "解包布局目录越界")
                out_path = str(actual)
            if not all_assets:
                return self._send(400, {"ok": False, "error": "该怪物在索引里没有所选类型的文件"})
            assets = all_assets[offset:offset + limit] if limit else all_assets[offset:]
            os.makedirs(out_path, exist_ok=True)
            if gen == "mhw":
                results = [mhw_chunk.extract_asset(game, a, out_path) for a in assets]
            else:
                results = [pak_service.extract_asset(game, a, out_path) for a in assets]
            done = sum(1 for r in results if r.get("ok"))
            missing = [r.get("path") or r.get("name") for r in results if not r.get("ok")]
            ok_outs = [r.get("out") for r in results if r.get("ok")]
            if gen == "mhw":
                # UI 每次按 50 个文件分页提取。不能只在当前页的 ok_outs 里
                # pick_model：em117 的主体 em117_00.mod3 在索引 117，后面的
                # unq / trace 页会覆盖掉它，最终把 trace 网格送去转 GLB（结果
                # 看起来“转换成功但没显示模型”）。按整只怪的全部资产选主体。
                all_mods = [
                    os.path.join(out_path, *str(asset).replace("\\", "/").split("/"))
                    for asset in all_assets
                    if str(asset).lower().endswith(".mod3")
                ]
                mesh = mhw_chunk.pick_model(all_mods or ok_outs)
            elif gen == "mhr":
                mesh = _pick_mhr_model(ok_outs)
            else:
                mesh = _pick_mesh(results)
            nxt = offset + len(assets)
            payload = {"ok": True, "gen": gen, "em": em, "variant": variant, "done": done,
                       "total": len(results), "out": out_path,
                       "allTotal": len(all_assets),
                       "offset": offset, "nextOffset": nxt,
                       "remaining": max(0, len(all_assets) - nxt),
                       "meshPath": mesh, "missing": missing[:20],
                       "missingCount": len(missing)}
            if gen == "mhr":
                if not payload["remaining"] and offset:
                    # A later page may contain only the tail or the secondary mod_rd mesh.
                    files = [Path(out_path) / a.split("/", 2)[2] for a in all_assets
                             if mhr_kind_of(a) in ("mesh", "mdf2", "chain", "motlist")]
                    ok_outs = [str(f) for f in files if f.resolve().is_relative_to(Path(out_path)) and f.is_file()]
                    payload["meshPath"] = _pick_mhr_model(ok_outs)
                if not payload["remaining"] and (not wanted or "tex" in wanted):
                    root = Path(out_path)
                    paths = [root / a.split("/", 2)[2] for a in all_assets if mhr_kind_of(a) == "mdf2"]
                    added, warnings, _, unresolved = _rise_dependencies(
                        [f for f in paths if f.resolve().is_relative_to(root) and f.is_file()],
                        root, game, lp)
                    payload["texturesAdded"] = len(added)
                    payload["materialWarnings"] = warnings + sorted(unresolved)
                payload["mdfPath"] = next((p for p in ok_outs if mhr_kind_of(p) == "mdf2"), "")
                payload["motlistPath"] = next((p for p in ok_outs if mhr_kind_of(p) == "motlist"), "")
                payload["chainPath"] = next((p for p in ok_outs if mhr_kind_of(p) == "chain"), "")
            return self._send(200, payload)
        except RequestError:
            raise
        except Exception as exc:            # noqa: BLE001
            return self._send(500, {"ok": False, "error": "提取失败：%s" % exc})

    def _do_export(self):
        data = self._read_json_body() or {}
        folder = data.get("dir") or ""
        motion_dir = data.get("out") or ""
        det = self._detected(folder)
        if not det.get("ok"):
            return self._send(400, {"ok": False, "error": det.get("reason"),
                                    "log": ""})
        motion_dir = self._route_path(motion_dir or det["defaultMotionDir"], "write-dir")
        rc, log = run_convert([det["mod3"], "--export-motion-sets", motion_dir])
        return self._send(200 if rc == 0 else 500, {"ok": rc == 0, "motionDir": motion_dir,
                                "rc": rc, "log": log})


class Server(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = sys.platform != "win32"
    allow_reuse_port = False
    request_queue_size = 32

    def server_bind(self):
        if sys.platform == "win32":
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()

    def __init__(self, address, handler, *, proxy_origin=""):
        super().__init__(address, handler)
        self.access = StudioAccess(self.server_port, proxy_origin)
        self.workers = threading.BoundedSemaphore(16)
        self.jobs = threading.BoundedSemaphore(2)
        self.conversion_lock = threading.Lock()
        self.active_conversions = set()
        self.audio_output_root = Path(AUDIO_ROOT).resolve()
        self._audio_key = secrets.token_bytes(32)

    def sign_audio_path(self, path):
        return hmac.digest(self._audio_key, os.fsencode(path), "sha256").hex()

    def get_request(self):
        conn, address = super().get_request()
        conn.settimeout(15)
        return conn, address

    def process_request(self, request, client_address):
        if not self.workers.acquire(blocking=False):
            try:
                request.setblocking(False)
                request.sendall(b"HTTP/1.1 503 Service Unavailable\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
            except OSError:
                pass
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except BaseException:
            self.workers.release()
            raise

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self.workers.release()


def _bind_server(port=0, *, proxy_origin="", start=8765):
    """Keep the listener reserved until this instance closes."""
    if not 0 <= port <= 65535 or not 1 <= start <= 65535:
        raise ValueError("工坊端口应为 1 至 65535，或使用 0 自动选择")
    candidates = (port,) if port else range(start, min(start + 200, 65536))
    for p in candidates:
        try:
            return Server(("127.0.0.1", p), Handler, proxy_origin=proxy_origin)
        except OSError as exc:
            # Windows can report WSAEACCES when another listener is exclusive.
            if exc.errno != errno.EADDRINUSE and getattr(exc, "winerror", None) not in (10013, 10048):
                raise
            if port:
                raise OSError(f"指定端口 {p} 已被占用或不可用，请更换端口或使用 --port 0 自动选择") from exc
    raise OSError(f"工坊端口 {start} 至 {candidates[-1]} 均不可用，请用 --port 指定其他端口")


def pick_free_port(start=8765):
    """Compatibility probe for external development tools. Does not reserve a port."""
    with _bind_server(start=start) as probe:
        return probe.server_port


def start_server(port=0, *, proxy_origin=""):
    httpd = _bind_server(port, proxy_origin=proxy_origin)
    try:
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
    except BaseException:
        httpd.server_close()
        raise
    return httpd.server_port, httpd


# ---------------------------------------------------------------- 原生窗口


class Api:
    """暴露给前端 window.pywebview.api 的原生能力。"""

    def __init__(self, port):
        self.port = port
        self.fullscreen = False

    def toggle_fullscreen(self):
        try:
            import webview
            window = webview.windows[0]
            current = urllib.parse.urlsplit(window.get_current_url() or "")
            if current.scheme != "http" or current.netloc != f"127.0.0.1:{self.port}":
                return {"error": "仅工坊页面可以切换全屏"}
            self.fullscreen = not self.fullscreen
            try:
                window.toggle_fullscreen()
            except Exception:
                window.fullscreen = self.fullscreen
            return {"ok": True, "fullscreen": self.fullscreen}
        except Exception as exc:
            return {"error": str(exc)}

    def pick_folder(self):
        try:
            import webview
            window = webview.windows[0]
            current = urllib.parse.urlsplit(window.get_current_url() or "")
            if current.scheme != "http" or current.netloc != f"127.0.0.1:{self.port}":
                return {"error": "仅工坊页面可以打开系统目录选择器"}
            r = window.create_file_dialog(webview.FOLDER_DIALOG)
            return r[0] if r else ""
        except Exception as exc:
            return {"error": str(exc)}


def main():
    if sys.argv[1:2] == [studio_legacy_worker.WORKER_FLAG]:
        return studio_legacy_worker.worker_main(RISE_TOOLS, sys.argv[2:])

    # 内部转换模式：exe --internal-convert <convert.py> <convert 的参数...>
    if "--internal-convert" in sys.argv:
        # 单文件 exe 里 stdout 是管道时，PyInstaller 会按系统 locale（cp936）
        # 输出；父进程按 utf-8 解码 → 工坊日志里全是「���」。这里强制 utf-8，
        # 和 run_convert() 的 encoding="utf-8" 对齐。
        for stream in (sys.stdout, sys.stderr):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass
        i = sys.argv.index("--internal-convert")
        conv = sys.argv[i + 1]
        sys.argv = [conv] + sys.argv[i + 2:]
        sys.path.insert(0, os.path.dirname(conv))
        import convert
        convert.main()
        return 0

    ap = argparse.ArgumentParser()
    ap.add_argument("--no-window", action="store_true", help="只起服务，不开窗口")
    ap.add_argument("--port", type=int, default=0)
    ap.add_argument("--dev-origin", default="", help="仅供本地 Vite 反向代理，显式指定开发页面的回环来源")
    args = ap.parse_args()
    try:
        proxy_origin = dev_origin(args.dev_origin)
    except ValueError as error:
        ap.error(str(error))

    if not os.path.isfile(os.path.join(DIST, "motion.html")):
        print("! 找不到 dist/motion.html —— 先运行 npm run build")
        return 1
    if not os.path.isfile(CONVERT):
        print(f"! 找不到转换脚本 {CONVERT}")
        return 1

    try:
        port, httpd = start_server(args.port, proxy_origin=proxy_origin)
    except (OSError, ValueError) as exc:
        message = f"无法启动工坊本地服务：{exc}"
        print(message, file=sys.stderr)
        if sys.platform == "win32" and not args.no_window:
            import ctypes
            ctypes.windll.user32.MessageBoxW(None, message, "MH Studio", 0x10)
        return 1
    try:
        return _run_studio(httpd, port, args.no_window, proxy_origin)
    finally:
        httpd.shutdown()
        httpd.server_close()


def _run_studio(httpd, port, no_window, proxy_origin):
    url = f"http://127.0.0.1:{port}/"
    launch_url = f"{url}#studio-session={httpd.access.token}"

    print("MH-studio 已启动")
    print("  地址：", url)
    print("  贴图缓存：", TEXCACHE_ROOT)
    print("  音频输出：", AUDIO_ROOT)
    print("  输出目录：", OUT_ROOT)
    print("  命名文件：", NAMES_FILE)

    if no_window:
        print("  浏览器启动地址：", launch_url, flush=True)
        if proxy_origin:
            print("  Vite 工坊地址：", f"{proxy_origin}/motion.html#studio-session={httpd.access.token}", flush=True)
        try:
            threading.Event().wait()
        except KeyboardInterrupt:
            pass
        return 0

    return _launch_window(port, launch_url)


def _webview2_available():
    """Mirror pywebview 6.2 WinForms detection before its MSHTML setup runs.

    Forcing gui='edgechromium' alone still permits an MSHTML fallback.
    Only read the installation markers. Never change IE emulation settings.
    """
    import winreg

    def read(hive, key, name):
        try:
            with winreg.OpenKey(hive, key) as handle:
                return winreg.QueryValueEx(handle, name)[0]
        except OSError:
            return None

    machine = winreg.HKEY_LOCAL_MACHINE
    release = read(machine, r"SOFTWARE\Microsoft\NET Framework Setup\NDP\v4\Full", "Release")
    if not isinstance(release, int) or release < 394802:
        return False
    channels = (
        "{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}",  # WebView2 Runtime
        "{2CD8A007-E189-409D-A2C8-9AF4EF3C72AA}",  # Beta
        "{0D50BFEC-CD6A-4F9A-964C-C7416E3ACB10}",  # Dev
        "{65C35B14-6C1D-4122-AC46-7148CC9D6497}",  # Canary
    )
    for hive in (winreg.HKEY_CURRENT_USER, machine):
        prefix = "SOFTWARE"
        if hive == machine and sys.maxsize > 2**32:
            prefix += r"\WOW6432Node"
        for channel in channels:
            version = read(hive, rf"{prefix}\Microsoft\EdgeUpdate\Clients\{channel}", "pv")
            if isinstance(version, str) and re.fullmatch(r"[0-9]{2,5}(\.[0-9]+){3}", version):
                if int(version.split(".", 1)[0]) >= 86:
                    return True
    return False


def _native_window(port, url):
    import webview

    if sys.platform == "win32":
        gui = os.environ.get("PYWEBVIEW_GUI", "").lower()
        if gui == "mshtml":
            return False
        if (gui not in ("cef", "qt") and not webview.settings.get("WEBVIEW2_RUNTIME_PATH")
                and not _webview2_available()):
            return False

    window = webview.create_window(
        "MH-studio", url, js_api=Api(port), width=1240, height=800, min_size=(900, 620),
    )
    if window is None:
        return False
    rejected = False

    def check_renderer(renderer):
        nonlocal rejected
        rejected = renderer == "mshtml"
        return not rejected

    def on_initialized(sender, args):
        # WinForms logs asynchronous failures without raising from webview.start().
        nonlocal rejected
        if args.IsSuccess or rejected or window.events.closing.is_set() or window.events.closed.is_set():
            return
        rejected = True
        # destroy() waits for shown and marshals Close to the GUI thread.
        # Do not block the WebView2 event handler waiting for that same thread.
        threading.Thread(target=window.destroy, daemon=True).start()

    def watch_startup():
        control = getattr(window.native, "webview", None)
        if hasattr(control, "CoreWebView2InitializationCompleted"):
            control.CoreWebView2InitializationCompleted += on_initialized

    if sys.platform == "win32" and hasattr(window.events, "before_show"):
        window.events.before_show += watch_startup
    if hasattr(window.events, "initialized"):
        window.events.initialized += check_renderer
    webview.start()
    # Normal return after closing the window must not open another browser.
    return not rejected


def _launch_window(port, url):
    try:
        if _native_window(port, url):
            return 0
        reason = "原生窗口没有可用的兼容浏览器引擎"
    except Exception as exc:
        # Exceptions from a browser may contain the private launch URL.
        reason = f"原生窗口启动失败（{type(exc).__name__}）"
    print(f"  {reason}，尝试使用系统默认浏览器。")
    try:
        import webbrowser
        opened = webbrowser.open(url)
    except Exception:
        opened = False
    if not opened:
        message = ("无法打开 MH Studio 窗口或系统默认浏览器。请检查默认浏览器设置，"
                   "或安装 Microsoft Edge WebView2 运行时后重新启动工坊。")
        print(message, file=sys.stderr)
        if sys.platform == "win32":
            import ctypes
            ctypes.windll.user32.MessageBoxW(None, message, "MH Studio", 0x10)
        return 1
    try:
        threading.Event().wait()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
