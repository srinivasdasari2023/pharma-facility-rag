"""Read controlled documents and split them into sections."""

import re
from pathlib import Path

import yaml
from pypdf import PdfReader

from facility_rag.models import Chunk, DocumentMeta

FRONT_MATTER = re.compile(r"\A---\n(.*?)\n---\n(.*)\Z", re.DOTALL)
MARKDOWN_SECTION = re.compile(r"^## +(.+)$", re.MULTILINE)
PDF_SECTION = re.compile(r"^(\d+\. +[A-Z][^\n]{2,80})$", re.MULTILINE)
MAX_CHARS = 1500


class DocumentError(ValueError):
    """A document cannot be indexed safely."""


def load(path: Path) -> tuple[DocumentMeta, list[Chunk]]:
    """Load a Markdown file, or a PDF with a `<name>.pdf.yaml` metadata file beside it."""
    if path.suffix == ".md":
        match = FRONT_MATTER.match(path.read_text(encoding="utf-8"))
        if match is None:
            raise DocumentError(f"{path.name}: the metadata block is missing")
        meta = parse_meta(path.name, match[1])
        chunks = split_sections(match[2], MARKDOWN_SECTION)
    elif path.suffix == ".pdf":
        sidecar = metadata_file(path)
        if not sidecar.exists():
            raise DocumentError(f"{path.name}: {sidecar.name} is missing")
        meta = parse_meta(path.name, sidecar.read_text(encoding="utf-8"))
        chunks = load_pdf(path)
    else:
        raise DocumentError(f"{path.name}: unsupported file type")
    if not chunks:
        raise DocumentError(f"{path.name}: no text could be read")
    return meta, chunks


def metadata_file(path: Path) -> Path:
    return path.with_name(path.name + ".yaml")


def parse_meta(name: str, text: str) -> DocumentMeta:
    try:
        return DocumentMeta.model_validate(yaml.safe_load(text))
    except (yaml.YAMLError, ValueError) as error:
        raise DocumentError(f"{name}: invalid metadata: {error}") from error


def load_pdf(path: Path) -> list[Chunk]:
    """Split a PDF by numbered headings. A section that crosses a page yields a chunk per page."""
    chunks: list[Chunk] = []
    section = "Introduction"
    for number, page in enumerate(PdfReader(path).pages, start=1):
        for chunk in split_sections(page.extract_text(), PDF_SECTION, section):
            section = chunk.section
            chunks.append(chunk.model_copy(update={"page": number}))
    return chunks


def split_sections(
    text: str, heading: re.Pattern[str], current: str = "Introduction"
) -> list[Chunk]:
    """Split at headings. Text before the first heading belongs to the `current` section."""
    parts = heading.split(text)
    sections = [(current, parts[0]), *zip(parts[1::2], parts[2::2], strict=True)]
    chunks = []
    for name, body in sections:
        # The document title is already in the metadata.
        body = re.sub(r"^# .*$", "", body, flags=re.MULTILINE).strip()
        chunks += [Chunk(section=name.strip(), text=part) for part in split_long(body)]
    return chunks


def split_long(text: str) -> list[str]:
    """Split text over MAX_CHARS at paragraph ends, or at sentence ends in a long paragraph."""
    if not text:
        return []
    pieces: list[str] = []
    for paragraph in re.split(r"\n\s*\n", text):
        if len(paragraph) <= MAX_CHARS:
            pieces.append(paragraph)
        else:
            pieces += re.split(r"(?<=[.!?])\s+", paragraph)
    parts = [pieces[0]]
    for piece in pieces[1:]:
        if len(parts[-1]) + len(piece) + 2 <= MAX_CHARS:
            parts[-1] += "\n\n" + piece
        else:
            parts.append(piece)
    return parts
