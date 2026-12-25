"""Allowlisted local directory / HTTPS Git loader, SHA-256 hasher, and source classifier."""

from __future__ import annotations

import datetime as dt
import hashlib
import re
import subprocess
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlparse

import yaml

from app.config import PROJECT_ROOT

SourceType = Literal["docs", "code", "postmortem"]

ALLOWED_EXTENSIONS = frozenset(
    {".md", ".mdx", ".py", ".ts", ".tsx", ".js", ".go", ".sql", ".yaml", ".json", ".txt"}
)
DOCS_EXTENSIONS = frozenset({".md", ".mdx", ".txt"})
IGNORED_DIRS = frozenset(
    {".git", "node_modules", ".venv", "__pycache__", "dist", "build"}
)
IGNORED_FILENAMES = frozenset({"package-lock.json", "uv.lock", "yarn.lock"})
MAX_FILE_SIZE_BYTES = 1024 * 1024  # 1 MB
MAX_SINGLE_FILE_BYTES = 2 * 1024 * 1024

POSTMORTEM_PATH_TOKENS = (
    "postmortem",
    "post-mortem",
    "incident",
    "outage",
    "anomaly_collection",
)
POSTMORTEM_FRONTMATTER_KEYS = ("incident_date", "root_cause", "provider")
FRONTMATTER_METADATA_KEYS = (
    "date",
    "incident_date",
    "service",
    "provider",
    "severity",
    "root_cause",
    "source_url",
    "title",
)

_FRONTMATTER_RE = re.compile(r"\A---[ \t]*\r?\n(.*?)\r?\n---[ \t]*(?:\r?\n|\Z)", re.DOTALL)
_FIRST_H1_RE = re.compile(r"^#\s+(.+?)\s*$", re.MULTILINE)


@dataclass(frozen=True)
class LoadedDocument:
    """Validated, decoded source document ready for chunking and persistence."""

    repo: str
    rel_path: str
    source_type: SourceType
    title: str | None
    source_url: str | None
    sha256: str
    content: str
    metadata: dict[str, Any] = field(default_factory=dict)
    abs_path: Path | None = None


def estimate_tokens(text: str) -> int:
    """Fast, deterministic token estimate consistent across all chunking strategies."""
    if not text:
        return 0
    return max(1, len(text) // 4)


def sha256_text(text: str) -> str:
    """Compute SHA-256 hex digest of UTF-8 text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def is_binary_bytes(raw: bytes) -> bool:
    """Return True if raw file bytes look binary."""
    return b"\x00" in raw


def _json_safe(value: Any) -> Any:
    if isinstance(value, (dt.date, dt.datetime)):
        return value.isoformat()
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_json_safe(v) for v in value]
    return value


def parse_yaml_frontmatter(text: str) -> tuple[dict[str, Any], str, int]:
    """Parse optional YAML frontmatter from Markdown text.

    Returns ``(metadata, body_text, body_start_line)`` where ``body_start_line`` is
    the 1-indexed line number in ``text`` corresponding to the first line of ``body_text``.
    """
    match = _FRONTMATTER_RE.match(text)
    if not match:
        return {}, text, 1

    raw_yaml = match.group(1)
    try:
        parsed = yaml.safe_load(raw_yaml)
    except yaml.YAMLError:
        return {}, text, 1

    if not isinstance(parsed, dict):
        return {}, text, 1

    metadata: dict[str, Any] = {}
    for key in FRONTMATTER_METADATA_KEYS:
        if key in parsed and parsed[key] is not None:
            metadata[key] = _json_safe(parsed[key])

    body = text[match.end() :]
    body_start_line = text[: match.end()].count("\n") + 1
    return metadata, body, body_start_line


def classify_source_type(
    rel_path: str,
    frontmatter: dict[str, Any] | None = None,
    *,
    repo_name: str | None = None,
    source_root: str | Path | None = None,
    source_type_override: SourceType | None = None,
) -> SourceType:
    """Classify a document into 'postmortem', 'docs', or 'code'."""
    if source_type_override is not None:
        return source_type_override

    normalized_rel = rel_path.replace("\\", "/")
    hints = [normalized_rel.lower()]
    if repo_name:
        hints.append(repo_name.lower())
    if source_root is not None:
        hints.append(str(source_root).replace("\\", "/").lower())

    if any(token in hint for hint in hints for token in POSTMORTEM_PATH_TOKENS):
        return "postmortem"

    if frontmatter and any(frontmatter.get(k) for k in POSTMORTEM_FRONTMATTER_KEYS):
        return "postmortem"

    ext = Path(normalized_rel).suffix.lower()
    if ext in DOCS_EXTENSIONS:
        return "docs"

    return "code"


def _extract_title(
    rel_path: str,
    source_type: SourceType,
    content: str,
    frontmatter: dict[str, Any],
) -> str:
    fm_title = frontmatter.get("title")
    if isinstance(fm_title, str) and fm_title.strip():
        return fm_title.strip()

    if source_type in ("docs", "postmortem"):
        _, body, _ = parse_yaml_frontmatter(content)
        heading_match = _FIRST_H1_RE.search(body)
        if heading_match:
            return heading_match.group(1).strip()

    return Path(rel_path).stem


def is_https_git_url(value: str) -> bool:
    """Return True if value looks like an HTTP(S)/Git URL rather than a local path."""
    stripped = value.strip()
    return "://" in stripped or stripped.startswith("git@")


def validate_git_url(url: str) -> str:
    """Allow strictly HTTPS Git repository URLs and reject flag-like inputs."""
    cleaned = url.strip()
    if not cleaned or cleaned.startswith("-"):
        raise ValueError(f"Invalid Git URL: {url!r}")
    if any(ch.isspace() for ch in cleaned):
        raise ValueError(f"Git URL must not contain whitespace: {url!r}")

    parsed = urlparse(cleaned)
    if parsed.scheme.lower() != "https":
        raise ValueError(f"Only https:// Git URLs are allowed, got: {url!r}")
    if not parsed.netloc or not parsed.path or parsed.path == "/":
        raise ValueError(f"Git URL must include host and repository path: {url!r}")

    return cleaned


def clone_git_repo(url: str, dest: Path) -> Path:
    """Shallow-clone an HTTPS Git repository without shell interpolation."""
    validated_url = validate_git_url(url)
    result = subprocess.run(
        ["git", "clone", "--depth", "1", validated_url, str(dest)],
        shell=False,
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        stderr = result.stderr.strip() or result.stdout.strip()
        raise RuntimeError(f"git clone failed ({result.returncode}): {stderr}")
    return dest


def resolve_allowed_local_path(
    path_str: str,
    allowed_roots: list[str],
    base_dir: Path | None = None,
) -> Path:
    """Resolve a local path and enforce containment within INGEST_ALLOWED_ROOTS."""
    if not path_str or not path_str.strip():
        raise ValueError("Ingestion path must not be empty.")

    root_base = (base_dir or PROJECT_ROOT).resolve()
    raw_candidate = Path(path_str.strip())
    candidate = (
        raw_candidate.resolve()
        if raw_candidate.is_absolute()
        else (root_base / raw_candidate).resolve()
    )

    resolved_roots: list[Path] = []
    for entry in allowed_roots:
        stripped = entry.strip()
        if not stripped:
            continue
        root_path = Path(stripped)
        resolved_roots.append(
            root_path.resolve()
            if root_path.is_absolute()
            else (root_base / root_path).resolve()
        )

    if not resolved_roots:
        raise ValueError("INGEST_ALLOWED_ROOTS is empty; local ingestion is disabled.")

    for allowed_root in resolved_roots:
        try:
            candidate.relative_to(allowed_root)
            return candidate
        except ValueError:
            continue

    raise ValueError(
        f"Path {path_str!r} resolves outside allowlisted roots: {allowed_roots}"
    )


def _should_skip_file(file_path: Path, max_bytes: int) -> bool:
    if file_path.name in IGNORED_FILENAMES:
        return True
    if file_path.suffix.lower() not in ALLOWED_EXTENSIONS:
        return True
    try:
        if file_path.stat().st_size > max_bytes:
            return True
    except OSError:
        return True
    return False


def _load_single_file(
    file_path: Path,
    root_dir: Path,
    repo_name: str,
    source_url_prefix: str | None = None,
    source_type_override: SourceType | None = None,
    max_bytes: int = MAX_FILE_SIZE_BYTES,
) -> LoadedDocument | None:
    if _should_skip_file(file_path, max_bytes):
        return None

    try:
        raw = file_path.read_bytes()
    except OSError:
        return None

    if len(raw) > max_bytes or is_binary_bytes(raw):
        return None

    try:
        content = raw.decode("utf-8")
    except UnicodeDecodeError:
        return None

    if not content.strip():
        return None

    rel_path = file_path.relative_to(root_dir).as_posix()
    ext = file_path.suffix.lower()
    frontmatter: dict[str, Any] = {}
    if ext in DOCS_EXTENSIONS:
        frontmatter, _, _ = parse_yaml_frontmatter(content)

    source_type = classify_source_type(
        rel_path,
        frontmatter,
        repo_name=repo_name,
        source_root=root_dir,
        source_type_override=source_type_override,
    )
    title = _extract_title(rel_path, source_type, content, frontmatter)
    source_url = frontmatter.get("source_url")
    if not isinstance(source_url, str) or not source_url.strip():
        source_url = f"{source_url_prefix}/{rel_path}" if source_url_prefix else None

    return LoadedDocument(
        repo=repo_name,
        rel_path=rel_path,
        source_type=source_type,
        title=title,
        source_url=source_url,
        sha256=sha256_text(content),
        content=content,
        metadata=frontmatter,
        abs_path=file_path,
    )


def load_directory_documents(
    target_path: Path,
    repo_name: str,
    *,
    source_url_prefix: str | None = None,
    source_type_override: SourceType | None = None,
) -> list[LoadedDocument]:
    """Load all eligible documents from a local directory or single file."""
    if not target_path.exists():
        raise FileNotFoundError(f"Ingestion path does not exist: {target_path}")

    if target_path.is_file():
        doc = _load_single_file(
            target_path,
            target_path.parent,
            repo_name,
            max_bytes=MAX_SINGLE_FILE_BYTES,
            source_url_prefix=source_url_prefix,
            source_type_override=source_type_override,
        )
        return [doc] if doc is not None else []

    documents: list[LoadedDocument] = []
    for path in sorted(
        target_path.rglob("*"),
        key=lambda p: p.relative_to(target_path).as_posix(),
    ):
        if not path.is_file():
            continue
        rel_parts = path.relative_to(target_path).parts
        if any(part in IGNORED_DIRS for part in rel_parts[:-1]):
            continue
        doc = _load_single_file(
            path,
            target_path,
            repo_name,
            source_url_prefix=source_url_prefix,
            source_type_override=source_type_override,
        )
        if doc is not None:
            documents.append(doc)

    return documents


@contextmanager
def prepare_source_path(
    path_or_url: str,
    allowed_roots: list[str],
    *,
    base_dir: Path | None = None,
) -> Iterator[tuple[Path, str | None]]:
    """Yield ``(local_path, source_url_prefix)`` for an allowlisted path or HTTPS Git URL."""
    if is_https_git_url(path_or_url):
        validated_url = validate_git_url(path_or_url)
        with tempfile.TemporaryDirectory(prefix="tracehub-clone-") as tmp_dir:
            repo_dir = Path(tmp_dir) / "repo"
            clone_git_repo(validated_url, repo_dir)
            yield repo_dir, validated_url.removesuffix(".git")
        return

    resolved = resolve_allowed_local_path(path_or_url, allowed_roots, base_dir=base_dir)
    yield resolved, None
