"""Offline window routing. Never start a browser or change OS settings."""
import contextlib
import errno
import io
import os
import sys
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import MagicMock, Mock, patch

import motion_studio as app


class ListenerTests(unittest.TestCase):
    def test_cancelled_preview_request(self):
        handler = app.Handler.__new__(app.Handler)
        for error in (ConnectionAbortedError, ConnectionResetError, BrokenPipeError):
            with self.subTest(error=error), patch.object(
                app.http.server.BaseHTTPRequestHandler, "handle", side_effect=error
            ):
                handler.close_connection = False
                handler.handle()
                self.assertTrue(handler.close_connection)
        with patch.object(app.http.server.BaseHTTPRequestHandler, "handle",
                          side_effect=OSError(errno.EIO, "read failed")):
            with self.assertRaises(OSError):
                handler.handle()

    def test_parallel_auto_ports(self):
        with contextlib.ExitStack() as stack, ThreadPoolExecutor(4) as pool:
            pending = [pool.submit(app._bind_server) for _ in range(4)]
            servers = [stack.enter_context(f.result()) for f in pending]
            self.assertEqual(len({s.server_port for s in servers}), 4)
            self.assertTrue(all(s.server_address[0] == "127.0.0.1" for s in servers))

    def test_explicit_port_conflict_and_release(self):
        with app.Server(("127.0.0.1", 0), app.Handler) as first:
            port = first.server_port
            with self.assertRaisesRegex(OSError, str(port)):
                app.start_server(port)
            with patch.object(sys, "argv", ["studio", "--no-window", "--port", str(port)]), \
                    patch.object(app.os.path, "isfile", return_value=True), \
                    contextlib.redirect_stderr(io.StringIO()) as log:
                self.assertEqual(app.main(), 1)
                self.assertIn("已被占用", log.getvalue())
        with app._bind_server(port) as second:
            self.assertEqual(second.server_port, port)

    def test_start_keeps_first_successful_listener(self):
        with patch.object(app, "Server", wraps=app.Server) as factory:
            port, server = app.start_server()
        try:
            self.assertEqual(port, server.server_port)
            self.assertEqual(factory.call_count, len({c.args[0] for c in factory.call_args_list}))
            self.assertNotEqual(app.pick_free_port(port), port)
        finally:
            server.shutdown()
            server.server_close()

    def test_bad_port_and_unrelated_errors(self):
        for port in (-1, 65536):
            with self.assertRaises(ValueError):
                app._bind_server(port)
        with patch.object(app, "Server", side_effect=OSError(errno.EMFILE, "full")) as factory:
            with self.assertRaisesRegex(OSError, "full"):
                app._bind_server()
            factory.assert_called_once()

    def test_exhaustion_stops_at_last_port(self):
        with patch.object(app, "Server", side_effect=OSError(errno.EADDRINUSE, "busy")) as factory:
            with self.assertRaisesRegex(OSError, "65535"):
                app._bind_server(start=65534)
            self.assertEqual(factory.call_count, 2)

    def test_failed_thread_start_closes_listener(self):
        with patch.object(app, "_bind_server") as bind, patch.object(app.threading, "Thread") as thread:
            thread.return_value.start.side_effect = RuntimeError("thread unavailable")
            with self.assertRaises(RuntimeError):
                app.start_server()
            bind.return_value.server_close.assert_called_once()


class WindowTests(unittest.TestCase):
    def setUp(self):
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        self.log = io.StringIO()
        stack.enter_context(contextlib.redirect_stdout(self.log))
        stack.enter_context(contextlib.redirect_stderr(self.log))
        self.url = "http://127.0.0.1:1234/#private-example"
        self.web = MagicMock()
        self.web.settings = {}
        self.event = self.web.create_window.return_value.events.initialized
        self.registry = MagicMock()
        self.registry.HKEY_LOCAL_MACHINE = 1
        self.registry.HKEY_CURRENT_USER = 2
        self.registry.OpenKey.side_effect = lambda hive, key: contextlib.nullcontext((hive, key))
        self.available = True
        self.release = 528040

        def read(handle, name):
            if name == "Release":
                return self.release, 4
            if self.available and handle[0] == 1 and "F3017226" in handle[1]:
                return "131.0.2903.86", 1
            raise FileNotFoundError

        self.registry.QueryValueEx.side_effect = read
        self.browser = Mock(return_value=True)
        self.box = Mock()
        ctypes = MagicMock()
        ctypes.windll.user32.MessageBoxW = self.box
        stack.enter_context(patch.dict(sys.modules, webview=self.web, winreg=self.registry,
                                       webbrowser=Mock(open=self.browser), ctypes=ctypes))
        stack.enter_context(patch.dict(os.environ, PYWEBVIEW_GUI=""))
        stack.enter_context(patch.object(app.sys, "platform", "win32"))
        self.wait = stack.enter_context(patch.object(app.threading, "Event")).return_value.wait

    def fallback(self):
        self.assertEqual(app._launch_window(1234, self.url), 0)
        self.browser.assert_called_once_with(self.url)
        self.wait.assert_called_once()
        self.assertNotIn(self.url, self.log.getvalue())

    def test_close_native(self):
        self.assertEqual(app._launch_window(1234, self.url), 0)
        self.web.start.assert_called_once()
        self.browser.assert_not_called()
        self.wait.assert_not_called()

    def test_no_runtime(self):
        self.available = False
        self.fallback()
        self.web.create_window.assert_not_called()
        self.registry.SetValueEx.assert_not_called()

    def test_unsupported_dotnet(self):
        self.release = 394801
        self.fallback()
        self.web.start.assert_not_called()

    def test_forced_mshtml(self):
        os.environ["PYWEBVIEW_GUI"] = "mshtml"
        self.fallback()
        self.web.start.assert_not_called()

    def test_renderer_rejected(self):
        decisions = []
        self.web.start.side_effect = lambda: decisions.append(
            self.event.__iadd__.call_args.args[0]("mshtml"))
        self.fallback()
        self.assertEqual(decisions, [False])

    def test_missing_pywebview(self):
        with patch.dict(sys.modules, webview=None):
            self.fallback()

    def test_native_failure(self):
        self.web.start.side_effect = RuntimeError(self.url)
        self.fallback()

    def test_custom_runtime(self):
        self.web.settings["WEBVIEW2_RUNTIME_PATH"] = "custom"
        self.available = False
        self.test_close_native()
        self.registry.OpenKey.assert_not_called()

    def test_browser_failure(self):
        self.available = False
        for failure in (None, OSError(self.url)):
            self.browser.side_effect = failure
            self.browser.return_value = False
            self.assertEqual(app._launch_window(1234, self.url), 1)
        self.assertEqual(self.box.call_count, 2)
        self.assertNotIn(self.url, self.log.getvalue() + str(self.box.call_args_list))
        self.wait.assert_not_called()

    def simulate_completion(self, success, closing=False):
        win = self.web.create_window.return_value
        before = win.events.before_show
        event = win.native.webview.CoreWebView2InitializationCompleted
        win.events.closing.is_set.return_value = closing
        win.events.closed.is_set.return_value = False

        def start():
            before.__iadd__.call_args.args[0]()
            event.__iadd__.call_args.args[0](None, Mock(IsSuccess=success))

        self.web.start.side_effect = start

    def test_async_failure(self):
        self.simulate_completion(False)
        with patch.object(app.threading, "Thread") as worker:
            self.fallback()
            worker.assert_called_once_with(target=self.web.create_window.return_value.destroy, daemon=True)
            worker.return_value.start.assert_called_once()

    def test_close_during_startup(self):
        self.simulate_completion(False, closing=True)
        self.test_close_native()

    def test_async_success(self):
        self.simulate_completion(True)
        self.test_close_native()

    def test_no_window(self):
        with patch.object(sys, "argv", ["studio", "--no-window", "--port", "1234"]), \
                patch.object(app.os.path, "isfile", return_value=True), \
                patch.object(app, "Server"), patch.object(app.threading, "Thread"):
            self.assertEqual(app.main(), 0)
        self.web.start.assert_not_called()
        self.browser.assert_not_called()
        self.wait.assert_called_once()


if __name__ == "__main__":
    unittest.main()

