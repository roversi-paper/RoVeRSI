"""JSON records on disk: atomic writes, so an interrupted run never leaves a half-written file."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import tempfile


def utc():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def encode(value):
    """UTF-8 JSON with LF line endings on every platform. Text that UTF-8 cannot encode (a lone
    surrogate in a model's output) is written with ASCII escapes instead, so it reads back unchanged."""
    try:
        return json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False).encode("utf-8")
    except UnicodeEncodeError:
        return json.dumps(value, ensure_ascii=True, indent=2, allow_nan=False).encode("ascii")


def write(path, value):
    path = Path(path)
    data = encode(value)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(dir=path.parent, prefix=".", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
        os.replace(temp, path)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)


def sha256(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def rank(*parts):
    """Deterministic pseudo-random order key (used to pick tasks without a random generator)."""
    return sha256("|".join(map(str, parts)))
