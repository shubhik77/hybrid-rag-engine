"""Multi-format document parsers with structure extraction and SHA-256 hashing."""

from __future__ import annotations

import hashlib
import json
import re
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Literal

from hybrid_rag.models import ParsedDocument, ParsedSection, RawDocument

_MD_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*?)\s*#*$")


def compute_content_hash(content: str) -> str:
    """Compute a deterministic SHA-256 hash over normalized UTF-8 content."""
    normalized = content.replace("\r\n", "\n").replace("\r", "\n").strip()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


class _StructuredHTMLParser(HTMLParser):
    """Stdlib HTML parser that strips non-content tags and preserves headings."""

    _SKIP_TAGS = {"script", "style", "noscript", "svg", "template"}
    _BLOCK_TAGS = {"p", "div", "li", "tr", "br", "section", "article", "blockquote", "pre"}
    _HEADING_TAGS = {"h1": 1, "h2": 2, "h3": 3, "h4": 4, "h5": 5, "h6": 6}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._skip_depth = 0
        self._in_title = False
        self._current_heading_level: int | None = None
        self._heading_buffer: list[str] = []
        self._title_parts: list[str] = []
        self._heading_stack: list[tuple[int, str]] = []
        self._section_buffer: list[str] = []
        self.sections: list[ParsedSection] = []

    @property
    def title(self) -> str:
        return " ".join("".join(self._title_parts).split()).strip()

    def _flush_section(self) -> None:
        text = self._clean_text("".join(self._section_buffer))
        self._section_buffer.clear()
        if text:
            path = [h for _, h in self._heading_stack]
            level = self._heading_stack[-1][0] if self._heading_stack else 0
            self.sections.append(ParsedSection(heading_path=path, text=text, level=level))

    @staticmethod
    def _clean_text(raw: str) -> str:
        lines = [" ".join(line.split()) for line in raw.splitlines()]
        non_empty = [line for line in lines if line]
        return "\n".join(non_empty).strip()

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t in self._SKIP_TAGS:
            self._skip_depth += 1
            return
        if self._skip_depth > 0:
            return
        if t == "title":
            self._in_title = True
        elif t in self._HEADING_TAGS:
            self._flush_section()
            self._current_heading_level = self._HEADING_TAGS[t]
            self._heading_buffer.clear()
        elif t in self._BLOCK_TAGS:
            self._section_buffer.append("\n")

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in self._SKIP_TAGS:
            self._skip_depth = max(0, self._skip_depth - 1)
            return
        if self._skip_depth > 0:
            return
        if t == "title":
            self._in_title = False
        elif t in self._HEADING_TAGS and self._current_heading_level is not None:
            heading_text = " ".join("".join(self._heading_buffer).split()).strip()
            level = self._current_heading_level
            self._current_heading_level = None
            self._heading_buffer.clear()
            if heading_text:
                while self._heading_stack and self._heading_stack[-1][0] >= level:
                    self._heading_stack.pop()
                self._heading_stack.append((level, heading_text))
        elif t in self._BLOCK_TAGS:
            self._section_buffer.append("\n")

    def handle_data(self, data: str) -> None:
        if self._skip_depth > 0:
            return
        if self._in_title:
            self._title_parts.append(data)
        elif self._current_heading_level is not None:
            self._heading_buffer.append(data)
        else:
            self._section_buffer.append(data)

    def finalize(self) -> list[ParsedSection]:
        self._flush_section()
        return self.sections


class DocumentParser:
    """Multi-format parser supporting Markdown, Plain Text, JSON, and HTML."""

    _EXT_MAP: dict[str, Literal["markdown", "text", "json", "html"]] = {
        ".md": "markdown",
        ".markdown": "markdown",
        ".mdx": "markdown",
        ".txt": "text",
        ".log": "text",
        ".json": "json",
        ".html": "html",
        ".htm": "html",
    }

    def detect_content_type(
        self, raw: RawDocument
    ) -> Literal["markdown", "text", "json", "html"]:
        """Resolve content type from explicit setting, filename extension, or content heuristics."""
        if raw.content_type != "auto":
            return raw.content_type

        if raw.filename:
            ext = Path(raw.filename).suffix.lower()
            if ext in self._EXT_MAP:
                return self._EXT_MAP[ext]

        stripped = raw.content.lstrip()
        if stripped.startswith(("{", "[")):
            try:
                json.loads(stripped)
                return "json"
            except json.JSONDecodeError:
                pass
        if re.match(r"^(<!DOCTYPE\s+html|<html\b|<head\b|<body\b|<div\b|<h1\b)", stripped, re.I):
            return "html"
        if re.search(r"^#{1,6}\s+\S+", raw.content, re.MULTILINE):
            return "markdown"
        return "text"

    def parse(self, raw: RawDocument) -> ParsedDocument:
        """Parse a raw document into structured sections and normalized text."""
        content_type = self.detect_content_type(raw)
        content_hash = compute_content_hash(raw.content)
        normalized = raw.content.replace("\r\n", "\n").replace("\r", "\n")

        if content_type == "markdown":
            title, sections = self._parse_markdown(normalized, fallback_title=raw.title or raw.doc_id)
        elif content_type == "html":
            title, sections = self._parse_html(normalized, fallback_title=raw.title or raw.doc_id)
        elif content_type == "json":
            title, sections = self._parse_json(normalized, fallback_title=raw.title or raw.doc_id)
        else:
            title, sections = self._parse_text(normalized, fallback_title=raw.title or raw.doc_id)

        if raw.title:
            title = raw.title

        plain_text = "\n\n".join(sec.text for sec in sections if sec.text.strip()).strip()
        if not plain_text:
            plain_text = normalized.strip()
            sections = [ParsedSection(heading_path=[title], text=plain_text, level=0)]

        metadata = dict(raw.metadata)
        metadata.setdefault("title", title)
        metadata.setdefault("content_type", content_type)
        if raw.filename:
            metadata.setdefault("filename", raw.filename)

        return ParsedDocument(
            doc_id=raw.doc_id,
            title=title,
            content_type=content_type,
            plain_text=plain_text,
            sections=sections,
            content_hash=content_hash,
            metadata=metadata,
        )

    def _parse_markdown(self, text: str, fallback_title: str) -> tuple[str, list[ParsedSection]]:
        """Parse markdown while preserving hierarchical heading breadcrumbs."""
        lines = text.split("\n")
        heading_stack: list[tuple[int, str]] = []
        buffer: list[str] = []
        sections: list[ParsedSection] = []
        doc_title: str | None = None
        in_code_block = False

        def flush() -> None:
            body = "\n".join(buffer).strip()
            buffer.clear()
            if body:
                path = [h for _, h in heading_stack]
                level = heading_stack[-1][0] if heading_stack else 0
                sections.append(ParsedSection(heading_path=path, text=body, level=level))

        for line in lines:
            stripped = line.strip()
            if stripped.startswith("```"):
                in_code_block = not in_code_block
                buffer.append(line)
                continue

            if not in_code_block:
                match = _MD_HEADING_RE.match(stripped)
                if match:
                    flush()
                    level = len(match.group(1))
                    heading = match.group(2).strip()
                    if doc_title is None and level == 1:
                        doc_title = heading
                    while heading_stack and heading_stack[-1][0] >= level:
                        heading_stack.pop()
                    heading_stack.append((level, heading))
                    continue

            buffer.append(line)

        flush()
        title = doc_title or (sections[0].heading_path[0] if sections and sections[0].heading_path else fallback_title)
        return title, sections

    def _parse_html(self, text: str, fallback_title: str) -> tuple[str, list[ParsedSection]]:
        """Strip HTML tags/scripts/styles, extract <title>, and preserve heading hierarchy."""
        parser = _StructuredHTMLParser()
        parser.feed(text)
        parser.close()
        sections = parser.finalize()
        title = parser.title or (
            sections[0].heading_path[0] if sections and sections[0].heading_path else fallback_title
        )
        return title, sections

    def _parse_json(self, text: str, fallback_title: str) -> tuple[str, list[ParsedSection]]:
        """Parse JSON into structured key-path sections."""
        data = json.loads(text)
        title = fallback_title
        sections: list[ParsedSection] = []

        if isinstance(data, dict):
            for key in ("title", "name", "subject", "id"):
                if isinstance(data.get(key), str) and data[key].strip():
                    title = data[key].strip()
                    break

            for key, value in data.items():
                flattened = self._flatten_json_value(value, prefix=str(key))
                if flattened:
                    sections.append(
                        ParsedSection(
                            heading_path=[title, str(key)],
                            text="\n".join(flattened),
                            level=1,
                        )
                    )
        elif isinstance(data, list):
            for idx, item in enumerate(data):
                flattened = self._flatten_json_value(item, prefix=f"item[{idx}]")
                if flattened:
                    sections.append(
                        ParsedSection(
                            heading_path=[title, f"item_{idx}"],
                            text="\n".join(flattened),
                            level=1,
                        )
                    )
        else:
            sections.append(ParsedSection(heading_path=[title], text=str(data), level=0))

        return title, sections

    def _flatten_json_value(self, value: Any, prefix: str = "") -> list[str]:
        """Recursively render JSON structures into readable key: value lines."""
        lines: list[str] = []
        if isinstance(value, dict):
            for k, v in value.items():
                new_prefix = f"{prefix}.{k}" if prefix else str(k)
                lines.extend(self._flatten_json_value(v, new_prefix))
        elif isinstance(value, list):
            if all(not isinstance(item, (dict, list)) for item in value):
                joined = ", ".join(str(item) for item in value)
                lines.append(f"{prefix}: {joined}")
            else:
                for idx, item in enumerate(value):
                    new_prefix = f"{prefix}[{idx}]"
                    lines.extend(self._flatten_json_value(item, new_prefix))
        elif value is not None:
            lines.append(f"{prefix}: {value}")
        return lines

    def _parse_text(self, text: str, fallback_title: str) -> tuple[str, list[ParsedSection]]:
        """Parse plain text into paragraph-grouped sections."""
        cleaned = text.strip()
        first_line = cleaned.splitlines()[0].strip() if cleaned else fallback_title
        title = fallback_title if len(first_line) > 100 or not first_line else first_line
        sections = [ParsedSection(heading_path=[title], text=cleaned, level=0)] if cleaned else []
        return title, sections
