"""Non-blocking Unix domain socket JSON-line server for pertinax-panel."""

from __future__ import annotations

import json
import os
import socket
from pathlib import Path
from typing import Any, Callable


class PanelServer:
    def __init__(self, sock_path: Path, glib: Any, handler: Callable[[dict[str, Any]], dict[str, Any]]) -> None:
        self.sock_path = sock_path
        self.glib = glib
        self.handler = handler
        self.clients: dict[int, tuple[socket.socket, bytes, int]] = {}
        self.srv: socket.socket | None = None

    def start(self) -> None:
        self.sock_path.parent.mkdir(parents=True, exist_ok=True)
        os.chmod(self.sock_path.parent, 0o700)
        self.sock_path.unlink(missing_ok=True)
        srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        srv.bind(str(self.sock_path))
        os.chmod(self.sock_path, 0o600)
        srv.listen(16)
        srv.setblocking(False)
        self.srv = srv
        self.glib.io_add_watch(srv.fileno(), self.glib.IO_IN, self._on_accept)

    def _on_accept(self, _fd: int, _cond: int) -> bool:
        if self.srv is None:
            return False
        try:
            conn, _ = self.srv.accept()
            conn.setblocking(False)
            wid = self.glib.io_add_watch(
                conn.fileno(), self.glib.IO_IN | self.glib.IO_HUP | self.glib.IO_ERR, self._on_client
            )
            self.clients[conn.fileno()] = (conn, b"", wid)
        except OSError:
            pass
        return True

    def _close_client(self, fd: int) -> None:
        entry = self.clients.pop(fd, None)
        if entry:
            conn, _buf, wid = entry
            self.glib.source_remove(wid)
            try:
                conn.close()
            except OSError:
                pass

    def _on_client(self, fd: int, cond: int) -> bool:
        entry = self.clients.get(fd)
        if not entry:
            return False
        conn, buf, wid = entry
        if cond & self.glib.IO_IN:
            try:
                chunk = conn.recv(65536)
            except BlockingIOError:
                return True
            except OSError:
                self._close_client(fd)
                return False
            if not chunk:
                self._close_client(fd)
                return False
            buf += chunk
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                try:
                    resp = self.handler(json.loads(line.decode("utf-8")))
                except Exception as exc:
                    resp = {"ok": False, "error": str(exc)}
                try:
                    conn.sendall((json.dumps(resp) + "\n").encode("utf-8"))
                except OSError:
                    self._close_client(fd)
                    return False
            self.clients[fd] = (conn, buf, wid)
        if cond & (self.glib.IO_HUP | self.glib.IO_ERR):
            self._close_client(fd)
            return False
        return True

    def close(self) -> None:
        for fd in list(self.clients):
            self._close_client(fd)
        if self.srv is not None:
            try:
                self.srv.close()
            except Exception:
                pass
            self.srv = None
        self.sock_path.unlink(missing_ok=True)
