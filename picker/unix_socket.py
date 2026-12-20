"""Safe AF_UNIX socket directory validation, active-socket guard, and inode cleanup."""

from __future__ import annotations

import errno
import os
import socket
import stat
from pathlib import Path


def _verify_socket_parent(parent: Path) -> None:
    if not parent.exists():
        parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    pst = os.lstat(parent)
    if not stat.S_ISDIR(pst.st_mode):
        raise RuntimeError(f"Picker socket parent is not a directory: {parent}")
    if pst.st_uid != os.getuid():
        raise RuntimeError(f"Picker socket parent not owned by uid {os.getuid()}: {parent}")
    if pst.st_mode & 0o022:
        raise RuntimeError(
            f"Picker socket parent must not be group/world writable "
            f"(mode {stat.S_IMODE(pst.st_mode):o}): {parent}"
        )


def _remove_stale_socket(path: Path) -> None:
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        return
    if not stat.S_ISSOCK(st.st_mode):
        raise RuntimeError(f"Refusing to overwrite non-socket path: {path}")
    probe = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    probe.settimeout(0.5)
    try:
        probe.connect(str(path))
    except OSError as exc:
        if exc.errno == errno.ECONNREFUSED:
            path.unlink()
            return
        raise RuntimeError(f"Cannot safely replace existing socket {path}: {exc}") from exc
    else:
        raise RuntimeError(f"Picker socket already active: {path}")
    finally:
        probe.close()


def bind_unix_socket(sock_path: str | Path) -> tuple[socket.socket, int]:
    """Validate parent ownership, guard active sockets, and bind a 0600 AF_UNIX socket."""
    path = Path(sock_path)
    _verify_socket_parent(path.parent)
    _remove_stale_socket(path)
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    old_umask = os.umask(0o177)
    try:
        sock.bind(str(path))
    finally:
        os.umask(old_umask)
    os.chmod(path, 0o600)
    sock.listen(128)
    sock.setblocking(False)
    bound_inode = os.lstat(path).st_ino
    return sock, bound_inode


def cleanup_unix_socket(sock_path: str | Path, bound_inode: int) -> None:
    """Unlink socket path only if it is still a socket matching our bound inode."""
    path = Path(sock_path)
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        return
    if stat.S_ISSOCK(st.st_mode) and st.st_ino == bound_inode:
        try:
            path.unlink()
        except OSError:
            pass
