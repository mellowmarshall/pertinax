from __future__ import annotations

import hashlib
import re
from pathlib import Path

_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_RESERVED_IDS = {"current", "previous", "promotions_frozen"}


def valid_bundle_id(bundle_id: str) -> bool:
    return bool(_ID_RE.match(bundle_id)) and bundle_id not in _RESERVED_IDS


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
