"""Fixed and structure-aware chunkers (Markdown headings, Python AST, code regex anchors)."""

from __future__ import annotations

import ast
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from app.ingest.loader import LoadedDocument, SourceType, estimate_tokens, parse_yaml_frontmatter

ChunkStrategy = Literal["fixed", "structured"]

CHARS_PER_TOKEN = 4
FIXED_TARGET_TOKENS = 500
FIXED_OVERLAP_TOKENS = 60
STRUCTURED_TARGET_TOKENS = 450
STRUCTURED_OVERLAP_TOKENS = 60

_ATX_HEADING_RE = re.compile(r"^(#{1,3})[ \t]+(.+?)\s*#*\s*$")
_FENCE_RE = re.compile(r"^[ \t]*(`{3,}|~{3,})")

_TS_JS_ANCHOR_RE = re.compile(
    r"^(?:export\s+(?:default\s+)?(?:async\s+)?"
    r"(?:function|class|const|interface|type)\s+([A-Za-z0-9_$]+)"
    r"|(?:async\s+)?function\s+([A-Za-z0-9_$]+)"
    r"|class\s+([A-Za-z0-9_$]+))"
)
_GO_ANCHOR_RE = re.compile(
    r"^(?:func\s+(?:\([^)]+\)\s*)?([A-Za-z0-9_]+)|type\s+([A-Za-z0-9_]+))"
)
_SQL_ANCHOR_RE = re.compile(
    r"^CREATE\s+(?:OR\s+REPLACE\s+)?(?:TABLE|VIEW|INDEX|FUNCTION)\s+"
    r"(?:IF\s+NOT\s+EXISTS\s+)?([A-Za-z0-9_.\"]+)",
    re.IGNORECASE,
)
_YAML_KEY_RE = re.compile(r"^([A-Za-z0-9_.-]+):\s*(?:#.*)?$|^([A-Za-z0-9_.-]+):\s+\S")


@dataclass(frozen=True)
class ChunkDraft:
    """Intermediate chunk produced before embedding and Postgres insertion."""

    content: str
    chunk_index: int
    chunk_strategy: ChunkStrategy
    heading_path: str | None
    symbol_name: str | None
    start_line: int
    end_line: int
    token_count: int
    metadata: dict[str, Any] = field(default_factory=dict)


def _line_windows(
    lines: list[str],
    base_line: int,
    *,
    target_tokens: int,
    overlap_tokens: int,
) -> list[tuple[str, int, int]]:
    """Split a list of lines into overlapping windows preserving exact 1-indexed line numbers."""
    if not lines:
        return []

    target_chars = max(1, target_tokens * CHARS_PER_TOKEN)
    overlap_chars = max(0, min(overlap_tokens * CHARS_PER_TOKEN, target_chars - 1))

    windows: list[tuple[str, int, int]] = []
    start = 0
    total = len(lines)

    while start < total:
        end = start
        char_count = 0
        while end < total:
            line_len = len(lines[end]) + 1
            if end > start and char_count + line_len > target_chars:
                break
            char_count += line_len
            end += 1

        content = "\n".join(lines[start:end]).strip("\n")
        if content.strip():
            windows.append((content, base_line + start, base_line + end - 1))

        if end >= total:
            break

        # Walk backward to retain ~overlap_chars of trailing context while guaranteeing progress.
        next_start = end
        retained = 0
        while next_start > start + 1 and retained < overlap_chars:
            next_start -= 1
            retained += len(lines[next_start]) + 1
        start = next_start if next_start > start else end

    return windows


def _split_markdown_blocks(lines: list[str], base_line: int) -> list[tuple[list[str], int]]:
    """Group Markdown lines into paragraph blocks without ever splitting inside fenced code."""
    blocks: list[tuple[list[str], int]] = []
    current: list[str] = []
    block_start = base_line
    in_fence = False
    fence_char = ""
    fence_len = 0

    for offset, line in enumerate(lines):
        lineno = base_line + offset
        fence_match = _FENCE_RE.match(line)
        if fence_match:
            marker = fence_match.group(1)
            if not in_fence:
                in_fence = True
                fence_char = marker[0]
                fence_len = len(marker)
            elif marker[0] == fence_char and len(marker) >= fence_len:
                in_fence = False
                fence_char = ""
                fence_len = 0

        if not in_fence and not line.strip():
            if current:
                blocks.append((current, block_start))
                current = []
            continue

        if not current:
            block_start = lineno
        current.append(line)

    if current:
        blocks.append((current, block_start))

    return blocks


def _chunk_markdown_section(
    section_lines: list[str],
    base_line: int,
    *,
    target_tokens: int,
    overlap_tokens: int,
) -> list[tuple[str, int, int]]:
    """Chunk a single Markdown section on paragraph boundaries without breaking code fences."""
    raw_text = "\n".join(section_lines)
    if not raw_text.strip():
        return []

    if estimate_tokens(raw_text) <= target_tokens:
        stripped_start = 0
        while stripped_start < len(section_lines) and not section_lines[stripped_start].strip():
            stripped_start += 1
        stripped_end = len(section_lines)
        while stripped_end > stripped_start and not section_lines[stripped_end - 1].strip():
            stripped_end -= 1
        return [
            (
                "\n".join(section_lines[stripped_start:stripped_end]),
                base_line + stripped_start,
                base_line + stripped_end - 1,
            )
        ]

    blocks = _split_markdown_blocks(section_lines, base_line)
    target_chars = target_tokens * CHARS_PER_TOKEN
    overlap_chars = overlap_tokens * CHARS_PER_TOKEN

    results: list[tuple[str, int, int]] = []
    idx = 0
    while idx < len(blocks):
        blk_lines, blk_start = blocks[idx]
        blk_text = "\n".join(blk_lines)
        if len(blk_text) > target_chars:
            has_fence = any(_FENCE_RE.match(ln) for ln in blk_lines)
            if has_fence:
                # Keep fenced code block intact as a single chunk rather than splitting mid-fence.
                results.append((blk_text, blk_start, blk_start + len(blk_lines) - 1))
            else:
                results.extend(
                    _line_windows(
                        blk_lines,
                        blk_start,
                        target_tokens=target_tokens,
                        overlap_tokens=overlap_tokens,
                    )
                )
            idx += 1
            continue

        group_start_idx = idx
        group_parts: list[tuple[list[str], int]] = []
        char_count = 0
        while idx < len(blocks):
            b_lines, b_start = blocks[idx]
            b_text = "\n".join(b_lines)
            addition = len(b_text) + (2 if group_parts else 0)
            if group_parts and char_count + addition > target_chars:
                break
            group_parts.append((b_lines, b_start))
            char_count += addition
            idx += 1

        content = "\n\n".join("\n".join(b_lines) for b_lines, _ in group_parts)
        s_line = group_parts[0][1]
        last_lines, last_start = group_parts[-1]
        e_line = last_start + len(last_lines) - 1
        results.append((content, s_line, e_line))

        if idx >= len(blocks):
            break

        # Carry trailing whole blocks as overlap without splitting fences or looping.
        next_idx = idx
        retained = 0
        while next_idx > group_start_idx + 1 and retained < overlap_chars:
            candidate_len = len("\n".join(blocks[next_idx - 1][0])) + 2
            if retained + candidate_len > target_chars // 2:
                break
            next_idx -= 1
            retained += candidate_len
        idx = next_idx if next_idx > group_start_idx else idx

    return results


def chunk_fixed(
    text: str,
    *,
    base_metadata: dict[str, Any] | None = None,
    target_tokens: int = FIXED_TARGET_TOKENS,
    overlap_tokens: int = FIXED_OVERLAP_TOKENS,
) -> list[ChunkDraft]:
    """Flatten text into fixed-size character windows with token overlap."""
    if not text.strip():
        return []
    if overlap_tokens >= target_tokens:
        raise ValueError("overlap_tokens must be strictly less than target_tokens")

    window_chars = target_tokens * CHARS_PER_TOKEN
    step_chars = (target_tokens - overlap_tokens) * CHARS_PER_TOKEN
    meta = dict(base_metadata) if base_metadata else {}

    chunks: list[ChunkDraft] = []
    pos = 0
    total = len(text)

    while pos < total:
        end = min(total, pos + window_chars)
        raw_slice = text[pos:end]
        if raw_slice.strip():
            leading_ws = len(raw_slice) - len(raw_slice.lstrip())
            trailing_ws = len(raw_slice) - len(raw_slice.rstrip())
            trimmed_start = pos + leading_ws
            trimmed_end = end - trailing_ws
            content = text[trimmed_start:trimmed_end]
            start_line = text.count("\n", 0, trimmed_start) + 1
            end_line = text.count("\n", 0, max(trimmed_start, trimmed_end - 1)) + 1
            chunks.append(
                ChunkDraft(
                    content=content,
                    chunk_index=len(chunks),
                    chunk_strategy="fixed",
                    heading_path=None,
                    symbol_name=None,
                    start_line=start_line,
                    end_line=end_line,
                    token_count=estimate_tokens(content),
                    metadata=dict(meta),
                )
            )
        if end >= total:
            break
        pos += step_chars

    return chunks


def _chunk_markdown(
    text: str,
    *,
    base_metadata: dict[str, Any] | None = None,
    target_tokens: int = STRUCTURED_TARGET_TOKENS,
    overlap_tokens: int = STRUCTURED_OVERLAP_TOKENS,
) -> list[ChunkDraft]:
    frontmatter, body, body_start_line = parse_yaml_frontmatter(text)
    merged_meta = {**frontmatter, **(base_metadata or {})}
    lines = body.splitlines()

    sections: list[tuple[str | None, list[str], int]] = []
    heading_stack: list[tuple[int, str]] = []
    current_lines: list[str] = []
    section_start = body_start_line
    current_heading_path: str | None = None

    in_fence = False
    fence_char = ""
    fence_len = 0

    for offset, line in enumerate(lines):
        lineno = body_start_line + offset
        fence_match = _FENCE_RE.match(line)
        if fence_match:
            marker = fence_match.group(1)
            if not in_fence:
                in_fence = True
                fence_char = marker[0]
                fence_len = len(marker)
            elif marker[0] == fence_char and len(marker) >= fence_len:
                in_fence = False
                fence_char = ""
                fence_len = 0

        heading_match = None if in_fence else _ATX_HEADING_RE.match(line)
        if heading_match:
            if any(ln.strip() for ln in current_lines):
                sections.append((current_heading_path, current_lines, section_start))
            level = len(heading_match.group(1))
            title = heading_match.group(2).strip()
            heading_stack = [(lvl, t) for lvl, t in heading_stack if lvl < level]
            heading_stack.append((level, title))
            current_heading_path = " > ".join(t for _, t in heading_stack)
            current_lines = [line]
            section_start = lineno
        else:
            if not current_lines:
                section_start = lineno
            current_lines.append(line)

    if any(ln.strip() for ln in current_lines):
        sections.append((current_heading_path, current_lines, section_start))

    chunks: list[ChunkDraft] = []
    for heading_path, sec_lines, sec_start in sections:
        pieces = _chunk_markdown_section(
            sec_lines,
            sec_start,
            target_tokens=target_tokens,
            overlap_tokens=overlap_tokens,
        )
        for content, s_line, e_line in pieces:
            chunks.append(
                ChunkDraft(
                    content=content,
                    chunk_index=len(chunks),
                    chunk_strategy="structured",
                    heading_path=heading_path,
                    symbol_name=None,
                    start_line=s_line,
                    end_line=e_line,
                    token_count=estimate_tokens(content),
                    metadata=dict(merged_meta),
                )
            )
    return chunks


def _node_start_line(node: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef) -> int:
    if node.decorator_list:
        return min(dec.lineno for dec in node.decorator_list)
    return node.lineno


def _extract_python_imports(tree: ast.Module, lines: list[str]) -> list[str]:
    imports: list[str] = []
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)) and node.end_lineno is not None:
            segment = "\n".join(lines[node.lineno - 1 : node.end_lineno]).strip()
            if segment:
                imports.append(segment)
        if len(imports) >= 15:
            break
    return imports


def _emit_python_symbol_chunks(
    lines: list[str],
    start_line: int,
    end_line: int,
    symbol_name: str,
    meta: dict[str, Any],
    *,
    target_tokens: int,
    overlap_tokens: int,
) -> list[ChunkDraft]:
    sym_lines = lines[start_line - 1 : end_line]
    sym_text = "\n".join(sym_lines).strip("\n")
    if not sym_text.strip():
        return []

    if estimate_tokens(sym_text) <= target_tokens:
        return [
            ChunkDraft(
                content=sym_text,
                chunk_index=0,
                chunk_strategy="structured",
                heading_path=None,
                symbol_name=symbol_name,
                start_line=start_line,
                end_line=end_line,
                token_count=estimate_tokens(sym_text),
                metadata=dict(meta),
            )
        ]

    windows = _line_windows(
        sym_lines,
        start_line,
        target_tokens=target_tokens,
        overlap_tokens=overlap_tokens,
    )
    return [
        ChunkDraft(
            content=content,
            chunk_index=0,
            chunk_strategy="structured",
            heading_path=None,
            symbol_name=symbol_name,
            start_line=s_line,
            end_line=e_line,
            token_count=estimate_tokens(content),
            metadata=dict(meta),
        )
        for content, s_line, e_line in windows
    ]


def _chunk_python(
    text: str,
    *,
    base_metadata: dict[str, Any] | None = None,
    target_tokens: int = STRUCTURED_TARGET_TOKENS,
    overlap_tokens: int = STRUCTURED_OVERLAP_TOKENS,
) -> list[ChunkDraft]:
    lines = text.splitlines()
    meta = dict(base_metadata) if base_metadata else {}

    try:
        tree = ast.parse(text)
    except SyntaxError:
        windows = _line_windows(
            lines,
            1,
            target_tokens=target_tokens,
            overlap_tokens=overlap_tokens,
        )
        return [
            ChunkDraft(
                content=content,
                chunk_index=idx,
                chunk_strategy="structured",
                heading_path=None,
                symbol_name=None,
                start_line=s_line,
                end_line=e_line,
                token_count=estimate_tokens(content),
                metadata={**meta, "ast_fallback": True},
            )
            for idx, (content, s_line, e_line) in enumerate(windows)
        ]

    imports = _extract_python_imports(tree, lines)
    if imports:
        meta["imports"] = imports

    drafts: list[ChunkDraft] = []
    for node in tree.body:
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        if node.end_lineno is None:
            continue

        s_line = _node_start_line(node)
        e_line = node.end_lineno
        node_text = "\n".join(lines[s_line - 1 : e_line])

        if isinstance(node, ast.ClassDef) and estimate_tokens(node_text) > target_tokens:
            methods = [
                child
                for child in node.body
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef))
                and child.end_lineno is not None
            ]
            if methods:
                first_method_start = _node_start_line(methods[0])
                if first_method_start > s_line:
                    header_lines = lines[s_line - 1 : first_method_start - 1]
                    header_text = "\n".join(header_lines).strip()
                    if header_text:
                        drafts.append(
                            ChunkDraft(
                                content=header_text,
                                chunk_index=0,
                                chunk_strategy="structured",
                                heading_path=None,
                                symbol_name=node.name,
                                start_line=s_line,
                                end_line=first_method_start - 1,
                                token_count=estimate_tokens(header_text),
                                metadata=dict(meta),
                            )
                        )
                for method in methods:
                    m_start = _node_start_line(method)
                    m_end = method.end_lineno
                    if m_end is None:
                        continue
                    drafts.extend(
                        _emit_python_symbol_chunks(
                            lines,
                            m_start,
                            m_end,
                            f"{node.name}.{method.name}",
                            meta,
                            target_tokens=target_tokens,
                            overlap_tokens=overlap_tokens,
                        )
                    )
                continue

        drafts.extend(
            _emit_python_symbol_chunks(
                lines,
                s_line,
                e_line,
                node.name,
                meta,
                target_tokens=target_tokens,
                overlap_tokens=overlap_tokens,
            )
        )

    if not drafts:
        windows = _line_windows(
            lines,
            1,
            target_tokens=target_tokens,
            overlap_tokens=overlap_tokens,
        )
        drafts = [
            ChunkDraft(
                content=content,
                chunk_index=0,
                chunk_strategy="structured",
                heading_path=None,
                symbol_name=None,
                start_line=s_line,
                end_line=e_line,
                token_count=estimate_tokens(content),
                metadata=dict(meta),
            )
            for content, s_line, e_line in windows
        ]

    return [
        ChunkDraft(
            content=d.content,
            chunk_index=idx,
            chunk_strategy=d.chunk_strategy,
            heading_path=d.heading_path,
            symbol_name=d.symbol_name,
            start_line=d.start_line,
            end_line=d.end_line,
            token_count=d.token_count,
            metadata=d.metadata,
        )
        for idx, d in enumerate(drafts)
    ]


def _match_code_anchor(line: str, ext: str) -> str | None:
    if ext in {".ts", ".tsx", ".js"}:
        match = _TS_JS_ANCHOR_RE.match(line)
        return next((g for g in match.groups() if g), None) if match else None
    if ext == ".go":
        match = _GO_ANCHOR_RE.match(line)
        return next((g for g in match.groups() if g), None) if match else None
    if ext == ".sql":
        match = _SQL_ANCHOR_RE.match(line)
        return match.group(1) if match else None
    if ext in {".yaml", ".yml"}:
        match = _YAML_KEY_RE.match(line)
        return next((g for g in match.groups() if g), None) if match else None
    return None


def _chunk_other_code(
    text: str,
    ext: str,
    *,
    base_metadata: dict[str, Any] | None = None,
    target_tokens: int = STRUCTURED_TARGET_TOKENS,
    overlap_tokens: int = STRUCTURED_OVERLAP_TOKENS,
) -> list[ChunkDraft]:
    lines = text.splitlines()
    meta = dict(base_metadata) if base_metadata else {}

    blocks: list[tuple[str | None, list[str], int]] = []
    current_symbol: str | None = None
    current_lines: list[str] = []
    block_start = 1

    for idx, line in enumerate(lines, start=1):
        anchor_sym = _match_code_anchor(line, ext)
        if anchor_sym is not None:
            if any(ln.strip() for ln in current_lines):
                blocks.append((current_symbol, current_lines, block_start))
            current_symbol = anchor_sym
            current_lines = [line]
            block_start = idx
        else:
            if not current_lines:
                block_start = idx
            current_lines.append(line)

    if any(ln.strip() for ln in current_lines):
        blocks.append((current_symbol, current_lines, block_start))

    drafts: list[ChunkDraft] = []
    for sym, blk_lines, blk_start in blocks:
        blk_text = "\n".join(blk_lines).strip("\n")
        if not blk_text.strip():
            continue
        if estimate_tokens(blk_text) <= target_tokens:
            drafts.append(
                ChunkDraft(
                    content=blk_text,
                    chunk_index=len(drafts),
                    chunk_strategy="structured",
                    heading_path=None,
                    symbol_name=sym,
                    start_line=blk_start,
                    end_line=blk_start + len(blk_lines) - 1,
                    token_count=estimate_tokens(blk_text),
                    metadata=dict(meta),
                )
            )
        else:
            for content, s_line, e_line in _line_windows(
                blk_lines,
                blk_start,
                target_tokens=target_tokens,
                overlap_tokens=overlap_tokens,
            ):
                drafts.append(
                    ChunkDraft(
                        content=content,
                        chunk_index=len(drafts),
                        chunk_strategy="structured",
                        heading_path=None,
                        symbol_name=sym,
                        start_line=s_line,
                        end_line=e_line,
                        token_count=estimate_tokens(content),
                        metadata=dict(meta),
                    )
                )

    return drafts


def _format_json_record(record_id: str, value: Any) -> str:
    """Format a postmortem JSON incident record cleanly while skipping empty fields."""
    if not isinstance(value, dict):
        return f"record_id: {record_id}\n{json.dumps(value, ensure_ascii=False)}"

    lines = [f"record_id: {record_id}"]
    for key, val in value.items():
        if val is None:
            continue
        if isinstance(val, str):
            cleaned = val.strip()
            if not cleaned:
                continue
            lines.append(f"{key}: {cleaned}")
        elif isinstance(val, list):
            non_empty = [str(item).strip() for item in val if str(item).strip()]
            if non_empty:
                lines.append(f"{key}: {', '.join(non_empty)}")
        else:
            lines.append(f"{key}: {json.dumps(val, ensure_ascii=False)}")
    return "\n".join(lines)


def _extract_json_records(data: Any) -> list[tuple[str, Any]]:
    """Extract (record_id, payload) pairs from supported postmortem JSON shapes."""
    if isinstance(data, list):
        records: list[tuple[str, Any]] = []
        for idx, item in enumerate(data):
            if isinstance(item, dict):
                rec_id = item.get("id") or item.get("record_id") or f"record-{idx}"
            else:
                rec_id = f"record-{idx}"
            records.append((str(rec_id), item))
        return records

    if isinstance(data, dict):
        # Single-key wrapper around a list of incident dicts: {"incidents": [...]}
        if len(data) == 1:
            only_key, only_val = next(iter(data.items()))
            if isinstance(only_val, list):
                records = []
                for idx, item in enumerate(only_val):
                    if isinstance(item, dict):
                        rec_id = (
                            item.get("id")
                            or item.get("record_id")
                            or f"{only_key}-{idx}"
                        )
                    else:
                        rec_id = f"{only_key}-{idx}"
                    records.append((str(rec_id), item))
                return records

        # Dict-of-objects schema (e.g., anomaly_collection AWS/Azure/Google JSONs)
        return [(str(key), val) for key, val in data.items()]

    return []


def _split_text_windows(
    text: str,
    *,
    target_chars: int,
    overlap_chars: int,
) -> list[str]:
    """Split a long record into overlapping character windows preferring whitespace breaks."""
    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= target_chars:
        return [cleaned]

    safe_overlap = max(0, min(overlap_chars, target_chars - 1))
    step = target_chars - safe_overlap
    parts: list[str] = []
    pos = 0
    total = len(cleaned)

    while pos < total:
        end = min(total, pos + target_chars)
        if end < total:
            # Prefer snapping backward to whitespace inside the last 15% of the window.
            snap_floor = pos + int(target_chars * 0.85)
            ws_pos = cleaned.rfind(" ", snap_floor, end)
            nl_pos = cleaned.rfind("\n", snap_floor, end)
            best_break = max(ws_pos, nl_pos)
            if best_break > pos:
                end = best_break

        piece = cleaned[pos:end].strip()
        if piece:
            parts.append(piece)

        if end >= total:
            break
        next_pos = max(pos + 1, end - safe_overlap)
        if next_pos <= pos:
            next_pos = pos + step
        pos = next_pos

    return parts


def chunk_postmortem_json(
    text: str,
    *,
    base_metadata: dict[str, Any] | None = None,
    target_tokens: int = STRUCTURED_TARGET_TOKENS,
    overlap_tokens: int = STRUCTURED_OVERLAP_TOKENS,
) -> list[ChunkDraft]:
    """Chunk structured postmortem JSON files record-by-record with overlap fallback."""
    if not text.strip():
        return []

    meta_base = dict(base_metadata) if base_metadata else {}
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return _chunk_other_code(
            text,
            ".json",
            base_metadata=meta_base,
            target_tokens=target_tokens,
            overlap_tokens=overlap_tokens,
        )

    records = _extract_json_records(data)
    if not records:
        return _chunk_other_code(
            text,
            ".json",
            base_metadata=meta_base,
            target_tokens=target_tokens,
            overlap_tokens=overlap_tokens,
        )

    target_chars = max(1, target_tokens * CHARS_PER_TOKEN)
    overlap_chars = max(0, min(overlap_tokens * CHARS_PER_TOKEN, target_chars - 1))
    total_lines = max(1, text.count("\n") + 1)

    # Locate approximate start/end lines for each record key in the raw JSON text.
    record_spans: list[tuple[int, int]] = []
    search_cursor = 0
    key_starts: list[int] = []
    for rec_id, _ in records:
        pattern = re.compile(rf'"{re.escape(rec_id)}"\s*:')
        match = pattern.search(text, search_cursor)
        if match is None:
            match = pattern.search(text)
        if match is not None:
            key_starts.append(text.count("\n", 0, match.start()) + 1)
            search_cursor = max(search_cursor, match.end())
        else:
            key_starts.append(1)

    for idx, start_line in enumerate(key_starts):
        if idx + 1 < len(key_starts) and key_starts[idx + 1] > start_line:
            end_line = key_starts[idx + 1] - 1
        elif idx + 1 < len(key_starts):
            end_line = start_line
        else:
            end_line = total_lines
        record_spans.append((start_line, max(start_line, end_line)))

    drafts: list[ChunkDraft] = []
    for (rec_id, rec_val), (s_line, e_line) in zip(records, record_spans, strict=True):
        formatted = _format_json_record(rec_id, rec_val)
        pieces = _split_text_windows(
            formatted,
            target_chars=target_chars,
            overlap_chars=overlap_chars,
        )
        rec_meta = {**meta_base, "record_id": rec_id}
        if isinstance(rec_val, dict):
            if rec_val.get("title"):
                rec_meta["record_title"] = str(rec_val["title"])
            if rec_val.get("time"):
                rec_meta["incident_date"] = str(rec_val["time"])

        for piece in pieces:
            drafts.append(
                ChunkDraft(
                    content=piece,
                    chunk_index=len(drafts),
                    chunk_strategy="structured",
                    heading_path=rec_id,
                    symbol_name=rec_id,
                    start_line=s_line,
                    end_line=e_line,
                    token_count=estimate_tokens(piece),
                    metadata=dict(rec_meta),
                )
            )

    return drafts


def chunk_structured(
    text: str,
    *,
    rel_path: str,
    source_type: SourceType | None = None,
    base_metadata: dict[str, Any] | None = None,
    target_tokens: int = STRUCTURED_TARGET_TOKENS,
    overlap_tokens: int = STRUCTURED_OVERLAP_TOKENS,
) -> list[ChunkDraft]:
    """Chunk text using format-specific structure (Markdown, Python AST, or regex anchors)."""
    if not text.strip():
        return []
    if overlap_tokens >= target_tokens:
        raise ValueError("overlap_tokens must be strictly less than target_tokens")

    ext = Path(rel_path).suffix.lower()
    if ext == ".json" and source_type == "postmortem":
        return chunk_postmortem_json(
            text,
            base_metadata=base_metadata,
            target_tokens=target_tokens,
            overlap_tokens=overlap_tokens,
        )
    if ext in {".md", ".mdx", ".txt"}:
        return _chunk_markdown(
            text,
            base_metadata=base_metadata,
            target_tokens=target_tokens,
            overlap_tokens=overlap_tokens,
        )
    if ext == ".py":
        return _chunk_python(
            text,
            base_metadata=base_metadata,
            target_tokens=target_tokens,
            overlap_tokens=overlap_tokens,
        )
    return _chunk_other_code(
        text,
        ext,
        base_metadata=base_metadata,
        target_tokens=target_tokens,
        overlap_tokens=overlap_tokens,
    )


def chunk_document(doc: LoadedDocument, strategy: ChunkStrategy) -> list[ChunkDraft]:
    """Dispatch document chunking for either 'fixed' or 'structured' strategy."""
    if strategy == "fixed":
        return chunk_fixed(doc.content, base_metadata=doc.metadata)
    if strategy == "structured":
        return chunk_structured(
            doc.content,
            rel_path=doc.rel_path,
            source_type=doc.source_type,
            base_metadata=doc.metadata,
        )
    raise ValueError(f"Unsupported chunk strategy: {strategy!r}")
