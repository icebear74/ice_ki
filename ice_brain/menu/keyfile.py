"""Provision a persistent encryption key without printing it."""

import base64
import os
from pathlib import Path
import stat
import sys
import tempfile


def read_key(path):
    path = Path(path)
    if path.is_symlink():
        raise ValueError("Encryption key must not be a symbolic link.")
    info = path.stat()
    if not stat.S_ISREG(info.st_mode) or info.st_mode & 0o077:
        raise ValueError("Encryption key must be a regular file with owner-only permissions.")
    key = path.read_bytes().strip()
    if len(key) != 44 or len(base64.b64decode(key, altchars=b"-_", validate=True)) != 32:
        raise ValueError("Invalid encryption key; existing key was not replaced.")
    return key


def ensure_key(path, require_existing=False):
    path = Path(path)
    if path.exists() or path.is_symlink():
        read_key(path)
        if os.geteuid() == 0 and path.stat().st_uid != 10001:
            raise ValueError("Encryption key must belong to UID 10001; owner was not changed.")
        return
    if require_existing:
        raise ValueError("Encrypted settings exist but their key is missing. Restore the original key.")
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".key-", delete=False) as output:
            temporary = Path(output.name)
            os.fchmod(output.fileno(), 0o400)
            if os.geteuid() == 0:
                os.fchown(output.fileno(), 10001, 10001)
            output.write(base64.urlsafe_b64encode(os.urandom(32)))
            output.flush()
            os.fsync(output.fileno())
        try:
            os.link(temporary, path)
        except FileExistsError:
            read_key(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    try:
        ensure_key(sys.argv[1], require_existing=sys.argv[2] != "0")
    except (OSError, ValueError) as exc:
        sys.exit(str(exc))
