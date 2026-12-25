"""Validate and publish single-file uploads without overwriting queued inputs."""

import os
import re
from pathlib import Path, PureWindowsPath
from tempfile import NamedTemporaryFile

from app.config import PROJECT_ROOT
from app.ingest.loader import IGNORED_FILENAMES, resolve_allowed_local_path

UPLOAD_EXTENSIONS = {".md", ".txt", ".json", ".py"}
PROTECTED_REPOS = {"cloud-postmortems", "httpx", "red-team-fixtures"}


def upload_destination(repo: str, filename: str, allowed_roots: list[str]) -> Path:
    if not re.fullmatch(r"[a-z0-9_-]{1,128}", repo) or PureWindowsPath(repo).is_reserved():
        raise ValueError("Use 1–128 lowercase letters, digits, hyphens or underscores.")
    if repo in PROTECTED_REPOS:
        raise ValueError("Choose a new repository name for uploaded documents.")
    name = Path(filename.replace("\\", "/")).name
    if (
        not name
        or len(name.encode()) > 255
        or ".." in name
        or name.endswith((" ", "."))
        or re.search(r'[<>:"|?*\x00-\x1f]', name)
        or PureWindowsPath(name).is_reserved()
    ):
        raise ValueError("Invalid document filename.")
    if Path(name).suffix.lower() not in UPLOAD_EXTENSIONS or name.lower() in IGNORED_FILENAMES:
        raise ValueError("Choose a .md, .txt, .json or .py source document.")
    path = PROJECT_ROOT / "corpus" / "uploads" / repo / name
    resolved = resolve_allowed_local_path(str(path), allowed_roots, base_dir=PROJECT_ROOT)
    if resolved != path:
        raise ValueError("Upload destination cannot follow a link.")
    return path


def store_upload(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete_on_close=False) as staging:
        temp = Path(staging.name)
        staging.write(data)
        staging.close()
        try:
            os.link(temp, path)
        except FileExistsError:
            if (
                path.is_symlink()
                or not path.is_file()
                or path.stat().st_size != len(data)
                or path.read_bytes() != data
            ):
                raise FileExistsError("Filename already used. Choose a new name.") from None
