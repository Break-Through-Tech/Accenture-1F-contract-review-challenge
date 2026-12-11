"""Extract review text and page locations from local uploads."""

from io import BytesIO
from pathlib import Path
from zipfile import BadZipFile, ZipFile

from docx import Document
from docx.opc.exceptions import PackageNotFoundError
from docx.table import Table
from lxml.etree import XMLSyntaxError
from pypdf import PdfReader
from pypdf.errors import PyPdfError

MAX_UPLOAD_BYTES = 12 * 1024 * 1024
MAX_TEXT_BYTES = 4 * 1024 * 1024


def pdf_text(contents):
    reader = PdfReader(BytesIO(contents))
    if reader.is_encrypted:
        raise ValueError("Save an unlocked copy of this PDF and try again.")

    text_parts, page_ranges, empty_pages = [], [], []
    offset = 0
    byte_count = 0
    for number, page in enumerate(reader.pages, start=1):
        page_text = page.extract_text().strip()
        if not page_text:
            empty_pages.append(number)
            continue
        if text_parts:
            offset += 2
            byte_count += 2
        byte_count += len(page_text.encode("utf-8"))
        if byte_count > MAX_TEXT_BYTES:
            raise ValueError("The extracted text exceeds the 4 MB limit.")
        page_ranges.append({"page": number, "start": offset, "end": offset + len(page_text)})
        offset += len(page_text)
        text_parts.append(page_text)

    if not text_parts:
        raise ValueError("This PDF has no selectable text. Upload a searchable PDF or paste the contract text.")
    notes = []
    if empty_pages:
        page_list = ", ".join(map(str, empty_pages[:15]))
        if len(empty_pages) > 15:
            page_list += f", and {len(empty_pages) - 15} more"
        notes.append(f"No text was extracted from PDF pages {page_list}. Check those pages in the original.")
    return "\n\n".join(text_parts), page_ranges, notes


def word_blocks(container):
    for block in container.iter_inner_content():
        if isinstance(block, Table):
            seen_cells = set()
            for row in block.rows:
                for cell in row.cells:
                    if cell._tc not in seen_cells:
                        seen_cells.add(cell._tc)
                        yield from word_blocks(cell)
        elif block.text.strip():
            yield block.text


def word_text(contents):
    stream = BytesIO(contents)
    with ZipFile(stream) as archive:
        expanded_bytes = sum(part.file_size for part in archive.infolist())
    if expanded_bytes > 48 * 1024 * 1024:
        raise ValueError("The expanded Word file is too large. Upload a smaller document.")
    stream.seek(0)
    return "\n\n".join(word_blocks(Document(stream)))


def extract_upload(filename, contents):
    """Return a document's title, flattened text, and original PDF page ranges."""
    name = Path(filename).name
    extension = Path(name).suffix.lower()
    try:
        if extension == ".pdf":
            text, page_ranges, notes = pdf_text(contents)
        elif extension == ".docx":
            text, page_ranges, notes = word_text(contents), [], []
        elif extension == ".txt":
            text, page_ranges, notes = contents.decode("utf-8-sig"), [], []
        else:
            raise ValueError("Choose a PDF, DOCX, or TXT file.")
    except UnicodeDecodeError as exc:
        raise ValueError("Save the TXT file as UTF-8 and try again.") from exc
    except (BadZipFile, PackageNotFoundError, XMLSyntaxError, KeyError, PyPdfError) as exc:
        raise ValueError("This file could not be read. Open and resave it, then try again.") from exc

    if not text.strip() or "\0" in text:
        raise ValueError("This file has no readable contract text.")
    if len(text.encode("utf-8")) > MAX_TEXT_BYTES:
        raise ValueError("The extracted text exceeds the 4 MB limit.")
    return Path(name).stem[:200], text, page_ranges, notes
