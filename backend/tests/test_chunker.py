"""Deterministic unit tests for loader security/classification and fixed/structured chunkers."""

from pathlib import Path

import pytest

from app.ingest.chunker import (
    CHARS_PER_TOKEN,
    chunk_document,
    chunk_fixed,
    chunk_structured,
)
from app.ingest.loader import (
    classify_source_type,
    load_directory_documents,
    resolve_allowed_local_path,
    validate_git_url,
)


def test_fixed_chunker_bounds_overlap_and_metadata() -> None:
    lines = [f"Line {i:03d}: " + ("x" * 70) for i in range(1, 101)]
    text = "\n".join(lines)

    chunks = chunk_fixed(
        text,
        base_metadata={"provider": "aws"},
        target_tokens=200,
        overlap_tokens=40,
    )

    assert len(chunks) >= 3
    for idx, ch in enumerate(chunks):
        assert ch.chunk_index == idx
        assert ch.chunk_strategy == "fixed"
        assert ch.heading_path is None
        assert ch.symbol_name is None
        assert ch.token_count <= 200
        assert ch.metadata["provider"] == "aws"
        assert ch.start_line >= 1
        assert ch.end_line >= ch.start_line

    # Verify adjacent windows genuinely overlap.
    expected_overlap_chars = 40 * CHARS_PER_TOKEN
    overlap_slice = chunks[0].content[-min(len(chunks[0].content), expected_overlap_chars) :]
    assert overlap_slice[:40] in chunks[1].content


def test_fixed_chunker_rejects_invalid_overlap() -> None:
    with pytest.raises(ValueError, match="overlap_tokens"):
        chunk_fixed("some content", target_tokens=100, overlap_tokens=100)


def test_markdown_heading_hierarchy_and_frontmatter_inheritance() -> None:
    md = """---
incident_date: 2026-05-12
provider: aws
service: s3
severity: sev1
root_cause: typo in removal command
---
# Retry Policy

Overview of client retries.

## HTTP 429 Backoff

Wait using the retry-after header before retrying.

### Jitter Rules

Add jitter to avoid thundering herds.

## Timeouts

Separate connect and read timeouts.
"""
    chunks = chunk_structured(md, rel_path="postmortems/s3-outage.md")

    by_heading = {ch.heading_path: ch for ch in chunks}
    assert "Retry Policy" in by_heading
    assert "Retry Policy > HTTP 429 Backoff" in by_heading
    assert "Retry Policy > HTTP 429 Backoff > Jitter Rules" in by_heading
    assert "Retry Policy > Timeouts" in by_heading

    # Frontmatter inherits onto every chunk and line numbers reflect original file offsets.
    backoff = by_heading["Retry Policy > HTTP 429 Backoff"]
    assert backoff.metadata["provider"] == "aws"
    assert backoff.metadata["incident_date"] == "2026-05-12"
    assert backoff.metadata["service"] == "s3"
    assert backoff.start_line == 12
    assert backoff.end_line >= backoff.start_line


def test_markdown_fenced_code_block_never_split_and_ignores_fake_headings() -> None:
    code_lines = [f"# fake heading {i}\nprint('line {i} payload value')" for i in range(40)]
    md = (
        "# Setup\n\n"
        "Intro paragraph before the fence.\n\n"
        "```python\n"
        + "\n".join(code_lines)
        + "\n```\n\n"
        "## Next Section\n\n"
        "Closing notes.\n"
    )
    chunks = chunk_structured(md, rel_path="docs/setup.md", target_tokens=150, overlap_tokens=30)

    # None of the fake `# fake heading` lines inside the fence should appear in heading_path.
    assert all(
        ch.heading_path is None or "fake heading" not in ch.heading_path
        for ch in chunks
    )

    fence_chunks = [ch for ch in chunks if "```python" in ch.content]
    assert len(fence_chunks) == 1
    assert fence_chunks[0].content.strip().endswith("```")
    assert "print('line 0 payload value')" in fence_chunks[0].content
    assert "print('line 39 payload value')" in fence_chunks[0].content
    assert any(ch.heading_path == "Setup > Next Section" for ch in chunks)


def test_markdown_oversized_section_splits_on_paragraphs() -> None:
    paragraphs = [f"Paragraph {i}: " + ("alpha beta gamma delta " * 12) for i in range(6)]
    md = "# Architecture\n\n" + "\n\n".join(paragraphs) + "\n"

    chunks = chunk_structured(md, rel_path="docs/arch.md", target_tokens=160, overlap_tokens=40)

    assert len(chunks) >= 3
    assert all(ch.heading_path == "Architecture" for ch in chunks)
    assert all(ch.start_line >= 1 and ch.end_line >= ch.start_line for ch in chunks)


def test_python_ast_extracts_symbols_exact_lines_and_imports() -> None:
    source = """import asyncio
from typing import Any

def helper(x: int) -> int:
    return x + 1

async def fetch(url: str) -> str:
    await asyncio.sleep(0)
    return url

class Client:
    def send(self, req: Any) -> str:
        return str(req)
"""
    chunks = chunk_structured(source, rel_path="httpx/_client.py")

    symbols = {ch.symbol_name: ch for ch in chunks}
    assert set(symbols.keys()) == {"helper", "fetch", "Client"}

    assert (symbols["helper"].start_line, symbols["helper"].end_line) == (4, 5)
    assert (symbols["fetch"].start_line, symbols["fetch"].end_line) == (7, 9)
    assert (symbols["Client"].start_line, symbols["Client"].end_line) == (11, 13)
    assert "import asyncio" in symbols["helper"].metadata["imports"]


def test_python_oversized_class_splits_into_methods() -> None:
    body_a = "\n".join(f"        val_{i} = {i} * 123456" for i in range(25))
    body_b = "\n".join(f"        res_{i} = {i} + 987654" for i in range(25))
    source = (
        "class AsyncClient:\n"
        "    \"\"\"Client docstring.\"\"\"\n\n"
        "    def connect(self) -> None:\n"
        f"{body_a}\n\n"
        "    async def send(self) -> None:\n"
        f"{body_b}\n"
    )

    chunks = chunk_structured(source, rel_path="client.py", target_tokens=180, overlap_tokens=30)
    names = [ch.symbol_name for ch in chunks]
    assert "AsyncClient.connect" in names
    assert "AsyncClient.send" in names


def test_python_syntax_error_and_oversized_function_fallback() -> None:
    broken = "def broken(:\n    return 1\n" * 10
    broken_chunks = chunk_structured(broken, rel_path="broken.py")
    assert len(broken_chunks) >= 1
    assert broken_chunks[0].symbol_name is None
    assert broken_chunks[0].metadata.get("ast_fallback") is True
    assert broken_chunks[0].start_line == 1

    long_body = "\n".join(f"    item_{i} = 'value_{i}_' + 'z' * 40" for i in range(40))
    oversized = f"def huge_func():\n{long_body}\n"
    func_chunks = chunk_structured(
        oversized,
        rel_path="huge.py",
        target_tokens=150,
        overlap_tokens=30,
    )
    assert len(func_chunks) >= 2
    assert all(ch.symbol_name == "huge_func" for ch in func_chunks)
    assert func_chunks[0].start_line == 1
    assert func_chunks[-1].end_line == 41
    assert func_chunks[1].start_line < func_chunks[0].end_line


def test_other_code_and_sql_regex_anchors() -> None:
    ts_code = (
        "export async function retryFetch(url: string) {\n"
        "  return fetch(url);\n"
        "}\n\n"
        "export class RateLimiter {\n"
        "  limit = 10;\n"
        "}\n"
    )
    ts_chunks = chunk_structured(ts_code, rel_path="web/src/client.ts")
    assert [ch.symbol_name for ch in ts_chunks] == ["retryFetch", "RateLimiter"]

    sql_code = (
        "CREATE TABLE IF NOT EXISTS documents (\n"
        "  id UUID PRIMARY KEY\n"
        ");\n\n"
        "CREATE INDEX IF NOT EXISTS idx_docs ON documents (id);\n"
    )
    sql_chunks = chunk_structured(sql_code, rel_path="migrations/001.sql")
    assert [ch.symbol_name for ch in sql_chunks] == ["documents", "idx_docs"]


def test_loader_security_classification_and_filtering(tmp_path: Path) -> None:
    allowed = tmp_path / "corpus"
    outside = tmp_path / "secret"
    allowed.mkdir()
    outside.mkdir()
    (outside / "secret.txt").write_text("top secret", encoding="utf-8")

    # Allowlist enforcement rejects traversal outside root.
    with pytest.raises(ValueError, match="outside allowlisted roots"):
        resolve_allowed_local_path(
            "../secret/secret.txt",
            allowed_roots=["corpus"],
            base_dir=tmp_path,
        )
    resolved = resolve_allowed_local_path(
        "corpus",
        allowed_roots=["corpus"],
        base_dir=tmp_path,
    )
    assert resolved == allowed.resolve()

    # HTTPS-only Git URL validation.
    assert (
        validate_git_url("https://github.com/encode/httpx.git")
        == "https://github.com/encode/httpx.git"
    )
    for bad in (
        "http://github.com/encode/httpx.git",
        "ssh://git@github.com/encode/httpx.git",
        "file:///etc/passwd",
        "--upload-pack=sh https://github.com/a/b",
        "https://github.com/",
    ):
        with pytest.raises(ValueError):
            validate_git_url(bad)

    # Source classification rules.
    assert classify_source_type("docs/guide.md") == "docs"
    assert classify_source_type("src/client.py") == "code"
    assert classify_source_type("incidents/2025-dns.md") == "postmortem"
    assert classify_source_type("notes/summary.md", {"root_cause": "bad deploy"}) == "postmortem"

    # Directory filtering skips ignored dirs, lockfiles, and binary files.
    (allowed / "README.md").write_text("# Hello\n\nWorld.\n", encoding="utf-8")
    (allowed / "app.py").write_text("def run():\n    return True\n", encoding="utf-8")
    (allowed / "package-lock.json").write_text("{}", encoding="utf-8")
    (allowed / "blob.txt").write_bytes(b"hello\x00world")
    node_mods = allowed / "node_modules"
    node_mods.mkdir()
    (node_mods / "ignored.js").write_text("function x() {}", encoding="utf-8")

    docs = load_directory_documents(allowed, "sample-repo")
    assert [d.rel_path for d in docs] == ["README.md", "app.py"]

    fixed_chunks = chunk_document(docs[0], "fixed")
    structured_chunks = chunk_document(docs[1], "structured")
    assert fixed_chunks[0].chunk_strategy == "fixed"
    assert structured_chunks[0].symbol_name == "run"
