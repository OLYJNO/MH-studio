"""Staging and structural checks for locally generated artifacts."""

from collections import Counter
from contextlib import contextmanager
import errno
import json
import os
from pathlib import Path
import shutil
import struct
import tempfile
import time

if os.name == "nt":
    import msvcrt
else:
    import fcntl


class StateBusy(OSError):
    pass


@contextmanager
def file_lock(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_name(path.name + ".lock").open("a+b") as lock:
        lock.seek(0)
        deadline = time.monotonic() + 3
        while True:
            try:
                if os.name == "nt":
                    msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError as exc:
                if exc.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                    raise
                if time.monotonic() >= deadline:
                    raise StateBusy("同一文件正在提交，请重试") from exc
                time.sleep(0.02)
        yield


@contextmanager
def staging_dir(parent):
    parent = Path(parent).absolute()
    parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=parent, prefix=".workshop-") as directory:
        yield Path(directory)


def read_complete_glb(path, *, mesh=False, animations=None, strict_alignment=False, include_binary=False):
    """Check container lengths, embedded views and the expected output payload."""
    with open(path, "rb") as source:
        size = os.fstat(source.fileno()).st_size
        if source.read(12) != struct.pack("<4sII", b"glTF", 2, size):
            raise ValueError(f"GLB 文件头或总长度错误：{path}")
        header = source.read(8)
        if len(header) != 8:
            raise ValueError(f"GLB 缺少 JSON 块：{path}")
        length, kind = struct.unpack("<I4s", header)
        if kind != b"JSON" or not length or length % 4 or length > size - 20:
            raise ValueError(f"GLB JSON 块越界或无效：{path}")
        doc = json.loads(source.read(length))
        if not isinstance(doc, dict) or doc.get("asset", {}).get("version") != "2.0":
            raise ValueError(f"GLB JSON 缺少有效 asset：{path}")
        bin_size = 0
        binary = b""
        if source.tell() < size:
            header = source.read(8)
            if len(header) != 8:
                raise ValueError(f"GLB BIN 块头截断：{path}")
            bin_size, kind = struct.unpack("<I4s", header)
            if kind != b"BIN\0" or source.tell() + bin_size != size:
                raise ValueError(f"GLB BIN 块长度错误：{path}")
            if strict_alignment and bin_size % 4:
                raise ValueError(f"GLB BIN 块未按四字节对齐：{path}")
            if include_binary:
                binary = source.read(bin_size)
                if len(binary) != bin_size:
                    raise ValueError(f"GLB BIN 块截断：{path}")
    buffers = doc.get("buffers", [])
    if buffers and (len(buffers) != 1 or "uri" in buffers[0] or
                    not 0 <= bin_size - buffers[0]["byteLength"] <= 3):
        raise ValueError(f"GLB 内嵌缓冲区长度错误：{path}")
    logical_size = buffers[0]["byteLength"] if buffers else 0
    if include_binary and bin_size and not buffers:
        raise ValueError(f"GLB BIN 块缺少缓冲区声明：{path}")
    for view in doc.get("bufferViews", []):
        start = view.get("byteOffset", 0)
        if view.get("buffer") != 0 or start < 0 or view["byteLength"] < 0 or start + view["byteLength"] > logical_size:
            raise ValueError(f"GLB bufferView 越界：{path}")
    if mesh:
        accessors = doc.get("accessors", [])
        primitives = [p for item in doc.get("meshes", []) for p in item.get("primitives", [])]
        if not primitives:
            raise ValueError(f"GLB 没有可用网格：{path}")
        for primitive in primitives:
            position = primitive.get("attributes", {}).get("POSITION")
            if type(position) is not int or not 0 <= position < len(accessors) or accessors[position].get("count", 0) < 1:
                raise ValueError(f"GLB 网格缺少有效顶点：{path}")
            if "indices" in primitive:
                index = primitive["indices"]
                if type(index) is not int or not 0 <= index < len(accessors) or accessors[index].get("count", 0) < 1:
                    raise ValueError(f"GLB 网格索引无效：{path}")
            if "material" in primitive:
                index = primitive["material"]
                if type(index) is not int or not 0 <= index < len(doc.get("materials", [])):
                    raise ValueError(f"GLB 网格材质索引无效：{path}")
    if animations is not None:
        available = Counter(anim.get("name") for anim in doc.get("animations", []) if anim.get("channels"))
        missing = Counter(animations) - available
        if missing:
            raise ValueError(f"GLB 缺少动作：{', '.join(missing.elements())}")
    return (doc, bytearray(memoryview(binary)[:logical_size])) if include_binary else doc


def write_aligned_glb(document, binary, target, *, validate=None):
    """Write zero padding outside the logical buffer and verify before replacing."""
    encoded = json.dumps(document, separators=(",", ":")).encode("utf-8")
    encoded += b" " * (-len(encoded) % 4)
    padding = b"\0" * (-len(binary) % 4)
    bin_size = len(binary) + len(padding)
    has_bin = bool(document.get("buffers") or binary)
    total = 12 + 8 + len(encoded) + (8 + bin_size if has_bin else 0)
    with staging_dir(Path(target).absolute().parent) as work:
        candidate = work / "model.glb"
        with candidate.open("wb") as stream:
            stream.write(struct.pack("<4sIII4s", b"glTF", 2, total, len(encoded), b"JSON"))
            stream.write(encoded)
            if has_bin:
                stream.write(struct.pack("<I4s", bin_size, b"BIN\0"))
                stream.write(binary)
                stream.write(padding)
        checked = read_complete_glb(candidate, strict_alignment=True)
        if validate is not None:
            validate(checked)
        os.replace(candidate, target)


def same_output(first, second):
    first, second = Path(first), Path(second)
    if first.resolve() == second.resolve():
        return True
    return first.exists() and second.exists() and first.samefile(second)


def claim_output(dst):
    """为覆盖写出目标：旧文件被系统保护（只读 / ACL 异常 / 安全删除钩子）时换名。

    H 盘上由其它工具/进程写出的文件偶尔会带损坏的 ACL，`os.replace` 覆盖它时报
    WinError 5（拒绝访问），连删除都不行。这里先尝试删除旧文件，删不掉就返回一个
    带序号的新名（em001.glb -> em001_2.glb），保证转换/导出总能落地。
    """
    dst = Path(dst)
    if not dst.exists():
        return dst
    try:
        dst.unlink()
        return dst
    except OSError:
        base, ext = dst.stem, dst.suffix
        i = 2
        alt = dst.with_name(f"{base}_{i}{ext}")
        while alt.exists():
            i += 1
            alt = dst.with_name(f"{base}_{i}{ext}")
        return alt


def publish_models(pairs, work, *, lock_path=None):
    """Publish checked files, restoring earlier outputs if a later replace fails."""
    pairs = [(Path(src), Path(dst)) for src, dst in pairs]
    primary = pairs[0][1]
    with file_lock(lock_path if lock_path is not None else primary.parent / ("." + primary.name)):
        backups = {}
        if len(pairs) > 1:
            for i, (_, dst) in enumerate(pairs):
                if dst.exists():
                    backup = Path(work) / f"previous-{i}.glb"
                    shutil.copyfile(dst, backup)
                    backups[dst] = backup
        attempted = []
        try:
            for src, dst in pairs:
                attempted.append((src, dst))
                os.replace(src, dst)
        except (OSError, KeyboardInterrupt) as original:
            failed_restore = []
            for src, dst in reversed(attempted):
                try:
                    # A signal can arrive after replace returns at the OS boundary.
                    if src.exists():
                        continue
                    if dst in backups:
                        os.replace(backups[dst], dst)
                    else:
                        dst.unlink()
                except OSError:
                    failed_restore.append(dst)
            if failed_restore:
                recovery = Path(tempfile.mkdtemp(dir=primary.parent, prefix=".rollback-"))
                for dst in failed_restore:
                    if dst in backups:
                        os.replace(backups[dst], recovery / dst.name)
                raise OSError(f"{original}；恢复未完成，请检查 {recovery} 与 {failed_restore}") from original
            raise
