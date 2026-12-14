"""Extract and chunk PDF text for later search indexing."""

import argparse
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import pymupdf

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DEFAULT_OUTPUT_FILE = PROJECT_ROOT / "data" / "processed" / "chunks.jsonl"


class PDFIngestionError(Exception):
    """Raised when a PDF cannot be read or contains no extractable text."""


class OCRRequiredError(PDFIngestionError):
    """Raised when a PDF page contains images but no extractable text."""


def extract_pdf_pages(pdf_path: str | Path) -> list[dict[str, str | int]]:
    """Extract text from each non-empty page, retaining its original PDF source."""
    path = Path(pdf_path)
    if not path.is_file():
        raise PDFIngestionError(f"PDF not found or not a file: {path}")

    try:
        document = pymupdf.open(path)
        with document:
            if document.page_count == 0:
                raise PDFIngestionError(f"PDF has no pages: {path}")

            title_value = (document.metadata or {}).get("title")
            title = title_value.strip() if isinstance(title_value, str) else ""
            pages: list[dict[str, str | int]] = []
            image_only_pages: list[int] = []

            for page_number, page in enumerate(document, start=1):
                text = page.get_text("text").strip()
                if not text:
                    if page.get_images(full=True):
                        image_only_pages.append(page_number)
                    continue

                page_data: dict[str, str | int] = {
                    "source_file": path.name,
                    "page_number": page_number,
                    "text": text,
                }
                if title:
                    page_data["document_title"] = title
                pages.append(page_data)

            if image_only_pages:
                page_list = ", ".join(str(number) for number in image_only_pages)
                raise OCRRequiredError(
                    f"OCR is required for image-only page(s) {page_list} in '{path.name}'."
                )
            if not pages:
                raise PDFIngestionError(f"PDF contains no extractable text: {path}")
            return pages
    except (pymupdf.FileDataError, OSError, RuntimeError) as exc:
        raise PDFIngestionError(f"Could not read PDF '{path}': {exc}") from exc


def _split_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    chunks: list[str] = []
    words = list(re.finditer(r"\S+", text))
    start_word = 0

    while start_word < len(words):
        end_word = start_word + 1
        while (
            end_word < len(words)
            and words[end_word].end() - words[start_word].start() <= chunk_size
        ):
            end_word += 1

        start = words[start_word].start()
        end = words[end_word - 1].end()
        chunks.append(text[start:end].strip())
        if end_word == len(words):
            break

        next_start = start_word + 1
        overlap_start = end - overlap
        while next_start < end_word and words[next_start].end() <= overlap_start:
            next_start += 1
        start_word = next_start

    return chunks


def chunk_pages(
    pages: Sequence[dict[str, str | int]],
    chunk_size: int = 1000,
    overlap: int = 200,
) -> list[dict[str, str | int | dict[str, str | int]]]:
    """Split pages independently into ChromaDB-ready text and metadata records."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero.")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be at least zero and smaller than chunk_size.")

    chunks: list[dict[str, str | int | dict[str, str | int]]] = []
    for page in pages:
        source_file = page["source_file"]
        page_number = page["page_number"]
        page_text = page["text"]
        for chunk_number, text in enumerate(
            _split_text(str(page_text), chunk_size, overlap), start=1
        ):
            metadata: dict[str, str | int] = {
                "source_file": str(source_file),
                "page_number": int(page_number),
                "chunk_number": chunk_number,
            }
            if "document_title" in page:
                metadata["document_title"] = str(page["document_title"])
            chunks.append(
                {
                    "id": f"{source_file}:page-{page_number}:chunk-{chunk_number}",
                    "text": text,
                    "metadata": metadata,
                }
            )
    return chunks


@dataclass(frozen=True)
class _SourceLine:
    text: str
    source_file: str
    page_number: int
    document_title: str | None
    document_part: str


_SECTION_NUMBER_RE = re.compile(r"^\s*(\d{1,3}[A-Za-z]?)\s*[.)]\s*(.*?)\s*$")
_SUBSECTION_RE = re.compile(r"^\s*\(\s*\d+[A-Za-z]?\s*\)(?:\s|$)")
_TOC_HEADER_RE = re.compile(
    r"^(?:ARRANGEMENT OF SECTIONS|TABLE OF CONTENTS?|CONTENTS|INDEX OF SECTIONS)[:.]?$",
    re.IGNORECASE,
)
_AMENDMENT_HEADER_RE = re.compile(
    r"^(?:AMENDMENT HISTORY|HISTORY OF AMENDMENTS|LIST OF AMENDMENTS)$",
    re.IGNORECASE,
)


def _section_heading_at(
    lines: Sequence[str],
    line_index: int,
) -> tuple[str, str] | None:
    """Return a section number and title only for a heading-shaped line."""
    match = _SECTION_NUMBER_RE.match(lines[line_index])
    if match is None:
        return None

    section_number = match.group(1)
    candidates = [match.group(2).strip()]
    cursor = line_index + 1
    for _ in range(8):
        candidate_text = " ".join(part for part in candidates if part).strip()
        separator = re.search(
            r"(?:[.．]\s*[—–-]|[—–]|(?<=\s)-)\s*", candidate_text
        )
        if separator is not None:
            title = candidate_text[:separator.start()].strip().rstrip(".")
            return (section_number, title) if title else None

        if cursor >= len(lines):
            break
        following = lines[cursor].strip()
        if not following:
            cursor += 1
            continue
        if _SUBSECTION_RE.match(following):
            title = candidate_text.rstrip(".").strip()
            return (section_number, title) if title else None
        if _SECTION_NUMBER_RE.match(following):
            break
        candidates.append(following)
        cursor += 1

    candidate_text = " ".join(part for part in candidates if part).strip()
    separator = re.search(
        r"(?:[.．]\s*[—–-]|[—–]|(?<=\s)-)\s*", candidate_text
    )
    if separator is not None:
        title = candidate_text[:separator.start()].strip().rstrip(".")
        return (section_number, title) if title else None
    return None


def _find_section_headings(lines: Sequence[str]) -> list[tuple[int, str, str]]:
    headings: list[tuple[int, str, str]] = []
    for line_index in range(len(lines)):
        heading = _section_heading_at(lines, line_index)
        if heading is not None:
            headings.append((line_index, heading[0], heading[1]))
    return headings


def classify_document_part(page_text: str) -> str:
    """Conservatively classify a page without discarding any of its text."""
    lines = [line.strip() for line in page_text.splitlines() if line.strip()]
    leading_lines = lines[:8]
    if any(_TOC_HEADER_RE.fullmatch(line) for line in leading_lines):
        return "table_of_contents"
    if any(_AMENDMENT_HEADER_RE.fullmatch(line) for line in leading_lines):
        return "amendment_history"
    if _find_section_headings(lines) or any(
        _SUBSECTION_RE.match(line) for line in lines
    ):
        return "operative_text"
    return "unknown"


def _looks_like_toc_continuation(page_text: str) -> bool:
    """Recognize a contents-list page only while a TOC has already started."""
    lines = [line.strip() for line in page_text.splitlines() if line.strip()]
    entries = [
        line
        for line in lines
        if _SECTION_NUMBER_RE.match(line) and line.rstrip().endswith(".")
    ]
    return len(entries) >= 3 and not any(
        _SUBSECTION_RE.match(line) for line in lines
    )


def _classify_pages(
    pages: Sequence[dict[str, str | int]],
) -> list[str]:
    parts: list[str] = []
    in_table_of_contents = False
    for page in pages:
        text = str(page["text"])
        part = classify_document_part(text)
        leading_lines = [
            line.strip() for line in text.splitlines() if line.strip()
        ][:8]
        explicit_toc = any(
            _TOC_HEADER_RE.fullmatch(line) for line in leading_lines
        )
        if explicit_toc:
            in_table_of_contents = True
        elif in_table_of_contents:
            if _looks_like_toc_continuation(text):
                part = "table_of_contents"
            elif _find_section_headings(text.splitlines()):
                in_table_of_contents = False
            else:
                in_table_of_contents = False
        parts.append(part)
    return parts


def _join_source_lines(
    lines: Sequence[_SourceLine],
) -> tuple[str, list[tuple[int, int, _SourceLine]]]:
    text_parts: list[str] = []
    spans: list[tuple[int, int, _SourceLine]] = []
    offset = 0
    for index, line in enumerate(lines):
        if index:
            text_parts.append("\n")
            offset += 1
        text_parts.append(line.text)
        spans.append((offset, offset + len(line.text), line))
        offset += len(line.text)
    return "".join(text_parts), spans


def _split_legal_text(
    text: str,
    chunk_size: int,
    overlap: int,
) -> list[tuple[str, int, int]]:
    """Split oversized text at paragraph/sentence boundaries before words."""
    words = list(re.finditer(r"\S+", text))
    if not words:
        return []

    result: list[tuple[str, int, int]] = []
    start_word = 0
    while start_word < len(words):
        max_end_word = start_word + 1
        while (
            max_end_word < len(words)
            and words[max_end_word].end() - words[start_word].start() <= chunk_size
        ):
            max_end_word += 1

        end_word = max_end_word
        if max_end_word < len(words):
            paragraph_ends: list[int] = []
            sentence_ends: list[int] = []
            for candidate in range(start_word + 1, max_end_word + 1):
                previous = words[candidate - 1]
                following = words[candidate] if candidate < len(words) else None
                if following is None:
                    continue
                separator = text[previous.end():following.start()]
                if re.search(r"\n\s*\n", separator):
                    paragraph_ends.append(candidate)
                elif previous.group().rstrip("\"')]}").endswith((".", "!", "?")):
                    sentence_ends.append(candidate)
            if paragraph_ends:
                end_word = paragraph_ends[-1]
            elif sentence_ends:
                end_word = sentence_ends[-1]

        start = words[start_word].start()
        end = words[end_word - 1].end()
        result.append((text[start:end].strip(), start, end))
        if end_word == len(words):
            break

        next_start = start_word + 1
        overlap_start = end - overlap
        while next_start < end_word and words[next_start].end() <= overlap_start:
            next_start += 1
        start_word = next_start

    return result


def _page_bounds_for_range(
    spans: Sequence[tuple[int, int, _SourceLine]],
    start: int,
    end: int,
) -> tuple[int, int]:
    touched = [
        line.page_number
        for line_start, line_end, line in spans
        if line_start < end and line_end > start
    ]
    if not touched:
        raise ValueError("Text chunk did not map to any source PDF page.")
    return touched[0], touched[-1]


def _split_source_lines(
    lines: Sequence[_SourceLine],
    chunk_size: int,
    overlap: int,
) -> list[tuple[str, int, int]]:
    text, spans = _join_source_lines(lines)
    return [
        (chunk_text, *_page_bounds_for_range(spans, start, end))
        for chunk_text, start, end in _split_legal_text(text, chunk_size, overlap)
    ]


def _subsection_units(lines: Sequence[_SourceLine]) -> list[list[_SourceLine]]:
    units: list[list[_SourceLine]] = []
    current: list[_SourceLine] = []
    for line in lines:
        if _SUBSECTION_RE.match(line.text) and current:
            units.append(current)
            current = []
        current.append(line)
    if current:
        units.append(current)
    if len(units) > 1 and not _SUBSECTION_RE.match(units[0][0].text):
        units[1] = units[0] + units[1]
        del units[0]
    return units


def _section_pieces(
    lines: Sequence[_SourceLine],
    chunk_size: int,
    overlap: int,
) -> list[tuple[str, int, int]]:
    units = _subsection_units(lines)
    pieces: list[tuple[str, int, int]] = []
    current: list[_SourceLine] = []
    for unit in units:
        candidate = current + unit
        candidate_text, _ = _join_source_lines(candidate)
        if len(candidate_text) <= chunk_size:
            current = candidate
            continue

        if current:
            pieces.extend(_split_source_lines(current, chunk_size, overlap))
            current = []
        unit_text, _ = _join_source_lines(unit)
        if len(unit_text) > chunk_size:
            pieces.extend(_split_source_lines(unit, chunk_size, overlap))
        else:
            current = unit

    if current:
        pieces.extend(_split_source_lines(current, chunk_size, overlap))
    return pieces


def chunk_pages_by_section(
    pages: Sequence[dict[str, str | int]],
    chunk_size: int = 1000,
    overlap: int = 200,
) -> list[dict[str, str | int | dict[str, str | int]]]:
    """
    Create experimental section-aware chunks from extracted PDF pages.

    Each input page must contain ``source_file``, a positive ``page_number``,
    and extracted ``text``; ``document_title`` is optional. Output records
    have the same ``id``/``text``/``metadata`` shape as ``chunk_pages``.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero.")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be at least zero and smaller than chunk_size.")

    for index, page in enumerate(pages, start=1):
        if (
            not isinstance(page.get("source_file"), str)
            or not page["source_file"].strip()
            or isinstance(page.get("page_number"), bool)
            or not isinstance(page.get("page_number"), int)
            or page["page_number"] < 1
            or not isinstance(page.get("text"), str)
        ):
            raise ValueError(f"Invalid extracted page at item {index}.")

    parts = _classify_pages(pages)
    chunks: list[dict[str, str | int | dict[str, str | int]]] = []
    section_occurrences: dict[tuple[str, str], int] = {}
    loose_segment_number = 0
    active_section: dict[str, object] | None = None

    def emit_section() -> None:
        nonlocal active_section
        if active_section is None:
            return
        source_file = str(active_section["source_file"])
        section_number = str(active_section["section_number"])
        heading = str(active_section["section_heading"])
        lines = active_section["lines"]
        assert isinstance(lines, list)
        key = (source_file, section_number)
        occurrence = section_occurrences.get(key, 0) + 1
        section_occurrences[key] = occurrence
        for chunk_number, (text, page_start, page_end) in enumerate(
            _section_pieces(lines, chunk_size, overlap), start=1
        ):
            metadata: dict[str, str | int] = {
                "source_file": source_file,
                "page_number": page_start,
                "page_end": page_end,
                "chunk_number": chunk_number,
                "section_number": section_number,
                "section_heading": heading,
                "document_part": "operative_text",
            }
            title = next(
                (line.document_title for line in lines if line.document_title),
                None,
            )
            if title:
                metadata["document_title"] = title
            chunks.append(
                {
                    "id": (
                        f"{source_file}:section-{section_number}:"
                        f"occurrence-{occurrence}:chunk-{chunk_number}"
                    ),
                    "text": text,
                    "metadata": metadata,
                }
            )
        active_section = None

    def emit_loose(lines: Sequence[_SourceLine], document_part: str) -> None:
        nonlocal loose_segment_number
        if not lines:
            return
        loose_segment_number += 1
        source_file = lines[0].source_file
        for chunk_number, (text, page_start, page_end) in enumerate(
            _split_source_lines(lines, chunk_size, overlap), start=1
        ):
            metadata: dict[str, str | int] = {
                "source_file": source_file,
                "page_number": page_start,
                "page_end": page_end,
                "chunk_number": chunk_number,
                "document_part": document_part,
            }
            title = next(
                (line.document_title for line in lines if line.document_title),
                None,
            )
            if title:
                metadata["document_title"] = title
            chunks.append(
                {
                    "id": (
                        f"{source_file}:unsectioned-{loose_segment_number}:"
                        f"chunk-{chunk_number}"
                    ),
                    "text": text,
                    "metadata": metadata,
                }
            )

    for page, page_part in zip(pages, parts):
        source_file = str(page["source_file"])
        page_number = int(page["page_number"])
        title_value = page.get("document_title")
        title = title_value if isinstance(title_value, str) else None
        page_lines = [
            _SourceLine(line, source_file, page_number, title, page_part)
            for line in str(page["text"]).split("\n")
        ]

        if active_section is not None and (
            active_section["source_file"] != source_file
            or page_number != int(active_section["last_page"]) + 1
        ):
            emit_section()

        if page_part in {"table_of_contents", "amendment_history"}:
            emit_section()
            emit_loose(page_lines, page_part)
            continue

        raw_lines = [line.text for line in page_lines]
        headings = _find_section_headings(raw_lines)
        if not headings:
            if active_section is not None:
                active_lines = active_section["lines"]
                assert isinstance(active_lines, list)
                active_lines.extend(page_lines)
                active_section["last_page"] = page_number
            else:
                emit_loose(page_lines, "unknown")
            continue

        first_heading_index = headings[0][0]
        prefix = page_lines[:first_heading_index]
        if active_section is not None:
            active_lines = active_section["lines"]
            assert isinstance(active_lines, list)
            active_lines.extend(prefix)
            active_section["last_page"] = page_number
            emit_section()
        elif prefix:
            emit_loose(prefix, "unknown")

        for heading_index, (line_index, section_number, section_heading) in enumerate(headings):
            next_index = (
                headings[heading_index + 1][0]
                if heading_index + 1 < len(headings)
                else len(page_lines)
            )
            if active_section is not None:
                emit_section()
            active_section = {
                "source_file": source_file,
                "section_number": section_number,
                "section_heading": section_heading,
                "lines": page_lines[line_index:next_index],
                "last_page": page_number,
            }

    emit_section()
    return chunks


def chunk_pages_by_paragraph(
    pages: Sequence[dict[str, str | int]],
    chunk_size: int = 1200,
    overlap: int = 0,
) -> list[dict[str, str | int | dict[str, str | int]]]:
    """Create an experimental paragraph-grouped chunk set."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero.")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be at least zero and smaller than chunk_size.")

    for index, page in enumerate(pages, start=1):
        if (
            not isinstance(page.get("source_file"), str)
            or not page["source_file"].strip()
            or isinstance(page.get("page_number"), bool)
            or not isinstance(page.get("page_number"), int)
            or page["page_number"] < 1
            or not isinstance(page.get("text"), str)
        ):
            raise ValueError(f"Invalid extracted page at item {index}.")

    sections = chunk_pages_by_section(pages, chunk_size=chunk_size * 4, overlap=0)
    chunks: list[dict[str, str | int | dict[str, str | int]]] = []
    occurrence_by_source_section: dict[tuple[str, str], int] = {}

    for section in sections:
        metadata = dict(section["metadata"])
        section_number = metadata.get("section_number")
        if not isinstance(section_number, str):
            source_file = str(metadata["source_file"])
            loose_number = len([
                chunk for chunk in chunks
                if str(chunk["metadata"].get("source_file")) == source_file
                and "paragraph_group" in chunk["metadata"]
            ]) + 1
            pieces = _split_source_lines(
                [
                    _SourceLine(
                        line,
                        source_file,
                        int(metadata["page_number"]),
                        str(metadata.get("document_title")) if metadata.get("document_title") else None,
                        str(metadata["document_part"]),
                    )
                    for line in str(section["text"]).splitlines()
                    if line.strip()
                ],
                chunk_size,
                overlap,
            )
            for chunk_number, (text, page_start, page_end) in enumerate(pieces, start=1):
                chunk_metadata = dict(metadata)
                chunk_metadata.update({
                    "page_number": page_start,
                    "page_end": page_end,
                    "chunk_number": chunk_number,
                    "paragraph_group": loose_number,
                })
                chunks.append({
                    "id": f"{source_file}:paragraph-unsectioned-{loose_number}:chunk-{chunk_number}",
                    "text": text,
                    "metadata": chunk_metadata,
                })
            continue

        source_file = str(metadata["source_file"])
        key = (source_file, section_number)
        occurrence = occurrence_by_source_section.get(key, 0) + 1
        occurrence_by_source_section[key] = occurrence
        heading = str(metadata.get("section_heading", "")).strip()
        heading_text = f"{section_number}. {heading}" if heading else f"{section_number}."
        lines = [
            _SourceLine(
                line,
                source_file,
                int(metadata["page_number"]),
                str(metadata.get("document_title")) if metadata.get("document_title") else None,
                "operative_text",
            )
            for line in str(section["text"]).splitlines()
            if line.strip()
        ]

        units: list[list[_SourceLine]] = _subsection_units(lines)
        grouped: list[list[_SourceLine]] = []
        current: list[_SourceLine] = []
        for unit in units:
            candidate = current + unit
            candidate_text = "\n".join([heading_text] + [line.text for line in candidate])
            if len(candidate_text) <= chunk_size:
                current = candidate
            else:
                if current:
                    grouped.append(current)
                unit_text = "\n".join([heading_text] + [line.text for line in unit])
                if len(unit_text) > chunk_size:
                    pieces = _split_source_lines(unit, chunk_size, overlap)
                    split_lines: list[_SourceLine] = []
                    for piece_text, page_start, page_end in pieces:
                        split_lines = [
                            _SourceLine(
                                piece_text,
                                source_file,
                                page_start,
                                str(metadata.get("document_title")) if metadata.get("document_title") else None,
                                "operative_text",
                            )
                        ]
                        grouped.append(split_lines)
                else:
                    current = unit
        if current:
            grouped.append(current)

        for chunk_number, group in enumerate(grouped, start=1):
            group_text = "\n".join([line.text for line in group])
            if not group_text.strip():
                continue
            text = group_text
            source_lines = [line for line in group]
            page_start = min(line.page_number for line in source_lines)
            page_end = max(line.page_number for line in source_lines)
            chunk_metadata = dict(metadata)
            chunk_metadata.update({
                "page_number": page_start,
                "page_end": page_end,
                "chunk_number": chunk_number,
                "paragraph_group": chunk_number,
                "section_number": section_number,
                "section_heading": heading,
                "document_part": "operative_text",
            })
            chunks.append({
                "id": (
                    f"{source_file}:paragraph-section-{section_number}:"
                    f"occurrence-{occurrence}:chunk-{chunk_number}"
                ),
                "text": text,
                "metadata": chunk_metadata,
            })
    return chunks


def ingest_pdf(
    pdf_path: str | Path,
    chunk_size: int = 1000,
    overlap: int = 200,
) -> list[dict[str, str | int | dict[str, str | int]]]:
    """Extract one PDF and return page-preserving chunks."""
    return chunk_pages(extract_pdf_pages(pdf_path), chunk_size, overlap)


def write_chunks(
    chunks: Sequence[dict[str, str | int | dict[str, str | int]]],
    output_path: str | Path,
) -> None:
    """Write one JSON record per line for straightforward later indexing."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as output_file:
        for chunk in chunks:
            output_file.write(json.dumps(chunk, ensure_ascii=False) + "\n")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Extract and chunk text from PDFs in a directory."
    )
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_FILE)
    parser.add_argument("--chunk-size", type=int, default=1000)
    parser.add_argument("--overlap", type=int, default=200)
    args = parser.parse_args(argv)

    if args.chunk_size <= 0:
        parser.error("--chunk-size must be greater than zero.")
    if args.overlap < 0 or args.overlap >= args.chunk_size:
        parser.error("--overlap must be at least zero and smaller than --chunk-size.")
    if not args.input_dir.is_dir():
        print(f"Input directory does not exist: {args.input_dir}", file=sys.stderr)
        return 1

    pdf_paths = sorted(args.input_dir.glob("*.pdf"))
    if not pdf_paths:
        print(f"No PDF files found in {args.input_dir}.")

    chunks: list[dict[str, str | int | dict[str, str | int]]] = []
    failures = 0
    for pdf_path in pdf_paths:
        try:
            chunks.extend(ingest_pdf(pdf_path, args.chunk_size, args.overlap))
            print(f"Processed {pdf_path.name}.")
        except PDFIngestionError as exc:
            failures += 1
            print(f"Error: {exc}", file=sys.stderr)

    try:
        write_chunks(chunks, args.output)
    except OSError as exc:
        print(f"Could not write output '{args.output}': {exc}", file=sys.stderr)
        return 1

    print(f"Wrote {len(chunks)} chunk(s) to {args.output}.")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
