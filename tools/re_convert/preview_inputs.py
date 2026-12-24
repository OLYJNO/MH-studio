"""Record the files and lookup results that a model conversion depends on."""

from contextlib import contextmanager
from contextvars import ContextVar
import hashlib
import os
from pathlib import Path


_active = ContextVar("preview_input_trace", default=None)


def file_sha256(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _file_state(path):
    try:
        return file_sha256(path) if os.path.isfile(path) else None
    except (FileNotFoundError, IsADirectoryError, NotADirectoryError):
        return None
    except PermissionError:
        if Path(path).is_dir():
            return None
        raise


def _names(directory, prefix, suffix):
    try:
        return sorted((name for name in os.listdir(directory)
                       if name.casefold().startswith(prefix) and name.casefold().endswith(suffix)),
                      key=lambda name: (name.casefold(), name))
    except (FileNotFoundError, NotADirectoryError):
        return []


@contextmanager
def trace_inputs():
    trace = {"files": {}, "listings": {}, "reusable": True}
    token = _active.set(trace)
    try:
        yield trace
    finally:
        _active.reset(token)


def record_file(path):
    if not path:
        return False
    trace = _active.get()
    if trace is None:
        return os.path.isfile(path)
    path = os.path.abspath(path)
    if path not in trace["files"]:
        trace["files"][path] = _file_state(path)
    return trace["files"][path] is not None


def matching_names(directory, *, prefix="", suffix=""):
    params = (os.path.abspath(directory), prefix.casefold(), suffix.casefold())
    trace = _active.get()
    if trace is None:
        return _names(*params)
    if params not in trace["listings"]:
        trace["listings"][params] = _names(*params)
    return trace["listings"][params]


def skip_cache():
    trace = _active.get()
    if trace is not None:
        trace["reusable"] = False


def manifest_for(trace):
    return {"schema": 1, "files": trace["files"], "reusable": trace["reusable"],
            "listings": [[*params, names] for params, names in sorted(trace["listings"].items())]}


def manifest_matches(manifest):
    try:
        return (manifest["schema"] == 1 and bool(manifest["files"])
                and all(_file_state(path) == value for path, value in manifest["files"].items())
                and all(_names(directory, prefix, suffix) == names
                        for directory, prefix, suffix, names in manifest["listings"]))
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return False
