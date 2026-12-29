"""Authorization shared by the workshop HTTP server and its desktop launcher."""

from http.cookies import CookieError, SimpleCookie
import json
import math
import os
from pathlib import Path
import re
import secrets
from threading import Lock
from urllib.parse import parse_qs, unquote, urlsplit


class RequestError(Exception):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


def local_path(value, base):
    if not isinstance(value, str) or not value.strip() or any(ord(c) < 32 for c in value):
        raise RequestError(400, "路径为空或格式无效")
    # In Windows, device names, alternate streams and drive-relative paths
    # do not have the same identity as ordinary files.
    raw = value.replace("\\", "/")
    if raw.startswith("//"):
        raise RequestError(400, "需要本地文件系统路径")
    path = Path(value)
    if os.name == "nt":
        if path.drive and not path.is_absolute() or (path.root and not path.drive):
            raise RequestError(400, "需要完整盘符路径")
        parts = path.parts[1:] if path.anchor else path.parts
        reserved = re.compile(r"^(?:CON|PRN|AUX|NUL|CONIN\$|CONOUT\$|(?:COM|LPT)[1-9¹²³])$", re.I)
        if any(":" in part or part.endswith((" ", ".")) and part not in (".", "..")
               or reserved.fullmatch(part.split(".")[0].rstrip()) for part in parts):
            raise RequestError(400, "路径包含特殊文件名")
    try:
        resolved = (Path(base) / path).resolve() if not path.is_absolute() else path.resolve()
    except (OSError, ValueError, RuntimeError) as error:
        raise RequestError(400, "路径无法解析") from error
    if resolved.drive.startswith("\\\\"):
        raise RequestError(400, "需要本地文件系统路径")
    return resolved


def static_path(root, request_path):
    base = Path(root).resolve()
    try:
        parts = unquote(request_path, errors="strict").lstrip("/").split("/")
    except UnicodeError as error:
        raise RequestError(400, "静态资源路径编码无效") from error
    if any(part in (".", "..") or "\\" in part or ":" in part for part in parts):
        raise RequestError(403, "静态资源越界")
    result = local_path("/".join(parts), base)
    if not result.is_relative_to(base):
        raise RequestError(403, "静态资源越界")
    return result


def dev_origin(value):
    if not value:
        return ""
    try:
        parts = urlsplit(value)
        if (parts.scheme == "http" and parts.hostname in ("127.0.0.1", "localhost")
                and parts.port and value == f"http://{parts.hostname}:{parts.port}"):
            return value
    except ValueError:
        pass
    raise ValueError("--dev-origin 需要 http://127.0.0.1:端口 或 http://localhost:端口")


class StudioAccess:
    def __init__(self, port, proxy_origin=""):
        self.hosts = (f"127.0.0.1:{port}", f"localhost:{port}")
        self.proxy_origin = dev_origin(proxy_origin)
        self.token = secrets.token_urlsafe(32)
        self.cookie_token = secrets.token_urlsafe(32)
        self.cookie_name = f"studio_{port}"
        self.grants = set()
        self.lock = Lock()

    def source(self, headers, *, api):
        hosts = headers.get_all("Host") or []
        if len(hosts) != 1 or hosts[0].lower() not in self.hosts:
            raise RequestError(403, "仅接受工坊服务的回环地址")
        origins = headers.get_all("Origin") or []
        allowed = (f"http://{hosts[0].lower()}", self.proxy_origin)
        if len(origins) > 1 or origins and (not origins[0] or origins[0] not in allowed):
            raise RequestError(403, "请求来源与工坊不符")
        if api and headers.get("Sec-Fetch-Site") in ("same-site", "cross-site"):
            raise RequestError(403, "仅接受同源工坊请求")

    @staticmethod
    def matches(value, expected):
        return value.isascii() and secrets.compare_digest(value, expected)

    def bearer(self, headers):
        auth = headers.get_all("Authorization") or []
        scheme, _, value = auth[0].partition(" ") if len(auth) == 1 else ("", "", "")
        return scheme.lower() == "bearer" and self.matches(value, self.token)

    def authenticated(self, headers):
        if "Authorization" in headers:
            return self.bearer(headers)
        try:
            cookie = SimpleCookie(headers.get("Cookie", ""))
            return self.cookie_name in cookie and self.matches(cookie[self.cookie_name].value, self.cookie_token)
        except CookieError:
            return False

    def cookie(self):
        return f"{self.cookie_name}={self.cookie_token}; Path=/api; HttpOnly; SameSite=Strict"

    def add(self, value, kind, base):
        path = local_path(value, base)
        if kind == "read-file":
            present = path.is_file()
        elif kind == "read-dir":
            present = path.is_dir()
        elif kind in ("write-file", "write-dir"):
            present = not path.exists() or (path.is_file() if kind == "write-file" else path.is_dir())
        else:
            raise RequestError(400, "未知的文件授权类型")
        if not present:
            raise RequestError(404, "选择的路径不存在或类型不符")
        with self.lock:
            grant = (path, kind)
            if grant not in self.grants and len(self.grants) >= 512:
                raise RequestError(409, "本次会话的文件选择已满，请重开工坊")
            self.grants.add(grant)
        return path

    def require(self, value, kind, base, roots):
        path = local_path(value, base)
        if any(path.is_relative_to(root) if scope.endswith("-dir") else kind.endswith("-file") and path == root
               for root, scope in roots if scope.startswith("write-") or kind.startswith("read-")):
            return path
        with self.lock:
            for root, scope in self.grants:
                if scope.startswith("read-") and kind.startswith("write-"):
                    continue
                if (scope.endswith("-dir") and path.is_relative_to(root)
                        or scope.endswith("-file") and kind.endswith("-file") and path == root):
                    return path
        raise RequestError(403, "路径未授权，请在工坊明确选择文件或目录")


MAX_JSON = 1024**2
HEAVY_ROUTES = {
    "/api/paks", "/api/pak-find", "/api/enemies", "/api/enemy-files", "/api/audio-banks",
    "/api/audio-list", "/api/models", "/api/motlists", "/api/motlist-clips", "/api/inspect",
    "/api/glb-models", "/api/browse", "/api/detect", "/api/motions", "/api/convert-state",
    "/api/scan-actions",
    "/api/preview", "/api/convert", "/api/export-motions", "/api/pak-extract",
    "/api/enemy-extract", "/api/convert-ch90", "/api/audio-extract", "/api/ctc",
    "/api/rise-convert", "/api/concat-anim", "/api/export-anim",
    "/api/unpack/scan", "/api/unpack/find", "/api/unpack/enemies", "/api/unpack/enemy-files",
    "/api/unpack/enemy-state", "/api/unpack/extract", "/api/unpack/enemy-extract",
}
GET_SCOPES = {
    "/api/file": {"path": "read-file"}, "/api/glb-info": {"path": "read-file"},
    "/api/audio-file": {"path": "read-file"},
    "/api/detect": {"dir": "read-dir"}, "/api/glb-models": {"dir": "read-dir"},
    "/api/detect-game": {"dir": "read-dir"},
    "/api/detect-game-auto": {},
    "/api/default-extract-dir": {},
    "/api/motlists": {"dir": "read-dir"}, "/api/motlist-clips": {"path": "read-file"},
    "/api/audio-list": {"dir": "read-dir"}, "/api/convert-state": {"dir": "read-dir"},
    "/api/paks": {"dir": "read-dir"}, "/api/pak-find": {"dir": "read-dir"},
    "/api/unpack/scan": {"dir": "read-dir"},
    "/api/unpack-mod3": {"dir": "read-dir"},
    "/api/unpack/find": {"dir": "read-dir"},
    "/api/unpack/enemies": {"dir": "read-dir", "list": "read-file"},
    "/api/unpack/enemy-files": {"dir": "read-dir", "list": "read-file"},
    "/api/unpack/enemy-state": {"dir": "read-dir"},
    **{f"/api/{route}": {"list": "read-file"} for route in ("audio-banks", "enemies", "enemy-files")},
}
POST_SCOPES = {
    "/api/inspect": {"dir": "read-dir"},
    "/api/motions": {"dir": "read-dir", "mod3": "read-file", "lmt": "read-file"},
    "/api/preview": {"dir": "read-dir"},
    "/api/convert": {"dir": "read-dir", "lmt": "read-file", "out": "write-file"},
    "/api/export-motions": {"dir": "read-dir", "out": "write-dir"},
    "/api/pak-extract": {"game": "read-dir", "out": "write-dir"},
    "/api/enemy-extract": {"game": "read-dir", "out": "write-dir", "list": "read-file"},
    "/api/unpack/extract": {"dir": "read-dir", "out": "write-dir"},
    "/api/unpack/enemy-extract": {"dir": "read-dir", "out": "write-dir", "list": "read-file"},
    "/api/audio-extract": {"game": "read-dir", "list": "read-file"},
    "/api/convert-ch90": {"dir": "read-dir"},
    "/api/ctc": {"ctc": "read-file", "model": "read-file", "out": "write-file"},
    "/api/rise-convert": {"mesh": "read-file", "mdf": "read-file", "texRoot": "read-dir",
                         "riseGame": "read-dir", "riseExtract": "write-dir",
                         "motlist": "read-file", "physics": "read-file", "out": "write-file"},
    "/api/concat-anim": {"base": "read-file", "out": "write-file"},
    "/api/export-anim": {"base": "read-file", "out": "write-file"},
    "/api/scan-actions": {"dir": "read-dir", "root": "read-dir", "mod3": "read-file"},
    "/api/open": {"path": "read-dir"},
}


class WorkshopRequest:
    """Apply the HTTP boundary before running any route implementation."""

    def _length(self):
        values = self.headers.get_all("Content-Length") or []
        if "Transfer-Encoding" in self.headers or len(values) > 1:
            raise RequestError(400, "正文长度声明无效")
        if not values:
            return 0
        if not re.fullmatch(r"[0-9]+", values[0]):
            raise RequestError(400, "正文长度声明无效")
        digits = values[0].lstrip("0")
        if len(digits) > len(str(MAX_JSON)) or (length := int(digits or 0)) > MAX_JSON:
            raise RequestError(413, "请求正文超过 1 MiB")
        return length

    def _read_request_body(self, length):
        ctype = self.headers.get("Content-Type")
        if ctype and ctype.partition(";")[0].strip().lower() != "application/json":
            raise RequestError(415, "请求需要 application/json")
        if not ctype and not self.server.access.bearer(self.headers):
            raise RequestError(415, "浏览器请求需要 application/json")
        try:
            raw = self.rfile.read(length)
        except TimeoutError as error:
            raise RequestError(408, "读取请求正文超时") from error
        try:
            if not length or len(raw) != length:
                raise ValueError("empty or incomplete")
            obj = json.loads(raw.decode("utf-8"), parse_constant=self._reject_json_constant,
                             parse_float=self._finite_json_float)
            if not isinstance(obj, dict):
                raise ValueError("object required")
            return obj
        except (ValueError, RecursionError) as error:
            raise RequestError(400, "需要完整的 JSON 对象") from error

    @staticmethod
    def _reject_json_constant(value):
        raise ValueError(f"invalid JSON constant: {value}")

    @staticmethod
    def _finite_json_float(value):
        number = float(value)
        if not math.isfinite(number):
            raise ValueError("non-finite JSON number")
        return number

    def handle_expect_100(self):
        self.close_connection = True
        self._send(417, {"ok": False, "error": "请直接发送长度确定的 JSON 正文"})
        return False

    def _handle(self):
        self._roots = None
        try:
            access = self.server.access
            if not self.path.startswith("/") or self.path.startswith("//"):
                raise RequestError(400, "需要站内请求路径")
            target = urlsplit(self.path)
            route = target.path
            api = route.startswith("/api/")
            access.source(self.headers, api=api)
            public = route == "/api/ping" and self.command in ("GET", "HEAD")
            bootstrap = route == "/api/session" and self.command == "POST"
            authenticated = access.bearer(self.headers) if bootstrap else access.authenticated(self.headers)
            if api and not public and not authenticated:
                raise RequestError(401, "请从工坊启动地址建立本地会话")
            length = self._length()
            if self.command in ("GET", "HEAD"):
                if length:
                    raise RequestError(400, "此请求不接受正文")
                if self.command == "HEAD" and api and route not in (
                    "/api/ping", "/api/file", "/api/audio-file", "/api/glb-info", "/api/paths", "/api/config", "/api/names",
                ):
                    raise RequestError(405, "此接口不支持 HEAD")
            else:
                self._body = self._read_request_body(length)
            if bootstrap:
                return self._send(200, {"ok": True}, cookie=access.cookie())
            if public:
                return self._ping(authenticated)
            if api and route in HEAVY_ROUTES:
                if not self.server.jobs.acquire(blocking=False):
                    raise RequestError(503, "工坊正在处理其他任务，请稍后重试")
                try:
                    return self._dispatch(route, target.query)
                finally:
                    self.server.jobs.release()
            return self._dispatch(route, target.query)
        except RequestError as error:
            self.close_connection = True
            return self._send(error.status, {"ok": False, "error": str(error), "reason": str(error)})
        except (ValueError, TypeError, OverflowError) as error:
            self.close_connection = True
            return self._send(400, {"ok": False, "error": f"请求参数无效：{error}"})

    def _dispatch(self, route, raw_query):
        if self.command in ("GET", "HEAD"):
            query = parse_qs(raw_query, max_num_fields=32)
            for key, mode in GET_SCOPES.get(route, {}).items():
                val = query.get(key)
                if val:
                    if len(val) != 1:
                        raise RequestError(400, "路径参数重复")
                    query[key] = [self._route_path(val[0], mode)]
            return self._get(route, query)
        if self.command == "PATCH" and route == "/api/names":
            return self._write_names(patch=True)
        if self.command == "POST":
            self._check_body_paths(route)
            return self._post(route)
        raise RequestError(404, "接口不存在")

    def _check_body_paths(self, route):
        for key, mode in POST_SCOPES.get(route, {}).items():
            if self._body.get(key) not in ("", None):
                self._body[key] = self._route_path(self._body[key], mode)
        if route in ("/api/concat-anim", "/api/export-anim", "/api/convert-ch90", "/api/rise-convert"):
            for entry in self._body.get("clips") or []:
                if not isinstance(entry, dict) or not entry.get("mot"):
                    raise RequestError(400, "动作需要 motlist 路径")
                entry["mot"] = self._route_path(entry["mot"], "read-file")
        if route in ("/api/preview", "/api/convert"):
            specs = self._body.get("animSpecs") or []
            if not isinstance(specs, list) or any(not isinstance(item, str) for item in specs):
                raise RequestError(400, "动作选项需要字符串列表")
            checked = []
            for spec in specs:
                label, sep, path = spec.partition("@")
                checked.append(label + sep + self._route_path(path, "read-file") if sep else label)
            self._body["animSpecs"] = checked

    do_GET = do_HEAD = do_POST = do_PATCH = _handle
