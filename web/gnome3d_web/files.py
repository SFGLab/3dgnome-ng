"""The write of a file that another request may read at the same moment."""

from __future__ import annotations

import os
import secrets
from pathlib import Path


def write_whole(path: Path, text: str) -> None:
    """Writes a file under a second name and renames it. A reader has the file before the write
    or the file after it. A file written in place is empty for a moment. Two writers of one file
    have a second name each."""
    tmp = path.with_name(f"{path.name}.{secrets.token_hex(4)}.tmp")
    tmp.write_text(text)
    os.replace(tmp, path)
