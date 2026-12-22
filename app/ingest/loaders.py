import os
import uuid
from app.ingest.parsers import parse_pdf, parse_docx, parse_html, parse_txt

PARSERS = {
    ".pdf": parse_pdf,
    ".docx": parse_docx,
    ".html": parse_html,
    ".htm": parse_html,
    ".txt": parse_txt,
}


def ingest_file(file_path: str):
    file_path = os.path.abspath(file_path)
    ext = os.path.splitext(file_path)[1].lower()
    parser = PARSERS.get(ext)
    if parser is None:
        return None

    return {
        "doc_id": str(uuid.uuid4()),
        "file_path": file_path,
        "text": parser(file_path),
    }
