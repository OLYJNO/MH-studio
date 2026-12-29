"""Dispatch the Workshop's fixed offline CTC and Rise operations."""

from contextlib import redirect_stderr, redirect_stdout
from importlib.util import find_spec
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
import traceback


WORKER_FLAG = "--internal-legacy-worker"
OPERATIONS = {
    "ctcInspect": ("ctc.py", "inspect"),
    "ctcBake": ("ctc.py", "bake"),
    "riseGeometry": ("glb.py", "export"),
    "riseAnimation": ("mot_glb.py", "convert"),
    "riseAnimMix": ("mot_glb.py", "convert-mix"),
    "risePhysics": ("physics.py", "bake"),
    "wildsBatch": ("convert_batch.py", None),
}
_BAKE_FILES = ("legacy_chain_bake.py", "mot_glb.py", "noesis_mot.py", "concat_anim.py", "verlet.py")
_SUPPORT_FILES = {
    "ctcInspect": (),
    "ctcBake": _BAKE_FILES,
    "riseGeometry": ("mesh.py", "mdf.py", "tex.py", "fur_cards.py"),
    "riseAnimation": ("noesis_mot.py",),
    "riseAnimMix": ("noesis_mot.py",),
    "risePhysics": (*_BAKE_FILES, "chain.py", "chain_tables.py"),
    "wildsBatch": ("build_geometry_glb.py", "bake_materials.py", "dedupe_textures.py",
                   "physics2.py", "prep_ch90.py", "mdf2json.py", "convert_textures.py",
                   "mesh.py", "tex.py", "sfur.py", "chain2.py", "hash.py", "verlet.py",
                   "noesis_mot.py", "wilds_layout.py"),
}
FROZEN_TOOL_FILES = sorted(
    {script for script, _ in OPERATIONS.values()}
    | {name for support in _SUPPORT_FILES.values() for name in support}
)


def capabilities(tool_dir, *, frozen):
    root = Path(tool_dir)
    available = {name: (root / script).is_file() for name, (script, _) in OPERATIONS.items()}
    if frozen:
        numpy = find_spec("numpy") is not None
        pillow = find_spec("PIL") is not None
        texture = root.parent / "re_convert" / "texture_decode.py"
        for name, support in _SUPPORT_FILES.items():
            available[name] = available[name] and all((root / file).is_file() for file in support)
            if name != "ctcInspect":
                available[name] = available[name] and numpy
        available["riseGeometry"] = available["riseGeometry"] and pillow and texture.is_file()
        available["wildsBatch"] = available["wildsBatch"] and pillow and texture.is_file()
    available["riseAnimation"] = available["riseAnimation"] and available["riseGeometry"]
    available["risePhysics"] = available["risePhysics"] and available["riseGeometry"]
    return available


def _read_capture(path, fallback):
    if path.is_file():
        return path.read_text(encoding="utf-8", errors="replace")
    if isinstance(fallback, bytes):
        return fallback.decode("utf-8", errors="replace")
    return fallback or ""


def run_frozen_worker(executable, cwd, operation, args, *, timeout):
    # A one-file EXE child can lose inherited stdout. Give the worker explicit
    # UTF-8 captures, including a separate stream for CTC inspect's JSON.
    with tempfile.TemporaryDirectory(prefix="mhw-worker-") as directory:
        stdout = Path(directory) / "stdout.txt"
        stderr = Path(directory) / "stderr.txt"
        command = [executable, WORKER_FLAG, operation, str(stdout), str(stderr), *map(str, args)]
        try:
            result = subprocess.run(command, cwd=cwd, capture_output=True, encoding="utf-8",
                                    errors="replace", timeout=timeout,
                                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except subprocess.TimeoutExpired as exc:
            exc.stdout = _read_capture(stdout, exc.stdout)
            exc.stderr = _read_capture(stderr, exc.stderr)
            raise
        captured_stdout = _read_capture(stdout, result.stdout)
        captured_stderr = result.stderr + _read_capture(stderr, "")
        if result.returncode == 0 and not (stdout.is_file() and stderr.is_file()):
            return subprocess.CompletedProcess(command, 1, captured_stdout,
                                               captured_stderr + "\n离线转换进程未生成完整的日志")
        return subprocess.CompletedProcess(command, result.returncode, captured_stdout, captured_stderr)


def worker_main(tool_dir, args):
    if len(args) < 3:
        print("离线转换进程缺少操作或日志路径", file=sys.stderr)
        return 2
    operation, stdout_path, stderr_path, *parameters = args
    with (open(stdout_path, "w", encoding="utf-8", errors="replace", buffering=1) as stdout,
          open(stderr_path, "w", encoding="utf-8", errors="replace", buffering=1) as stderr,
          redirect_stdout(stdout), redirect_stderr(stderr)):
        if operation not in OPERATIONS:
            print("未知的离线转换操作", file=sys.stderr)
            return 2
        if not capabilities(tool_dir, frozen=True)[operation]:
            print("当前安装缺少该离线转换所需的组件", file=sys.stderr)
            return 1
        script, command = OPERATIONS[operation]
        path = str(Path(tool_dir) / script)
        previous_argv = sys.argv
        sys.argv = [path, *parameters] if command is None else [path, command, *parameters]
        try:
            runpy.run_path(path, run_name="__main__")
        except SystemExit as exc:
            if exc.code is None:
                return 0
            if isinstance(exc.code, int):
                return exc.code
            print(exc.code, file=sys.stderr)
            return 1
        except Exception:
            traceback.print_exc()
            return 1
        finally:
            sys.argv = previous_argv
    return 0
