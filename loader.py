import re
from pathlib import Path

from schemas import Document


def clean_text(text: str) -> str:
    """Clean and normalize document text."""

    text = text.replace("\r\n", "\n").replace("\r", "\n")

    text = re.sub(r"[ \t]+", " ", text)

    lines = [
        line.strip()
        for line in text.splitlines()
        if line.strip()
    ]

    return "\n".join(lines)


def load_documents(directory: str | Path) -> list[Document]:
    """Load text documents from the knowledge base."""

    directory = Path(directory)

    if not directory.is_dir():
        raise FileNotFoundError(
            f"Knowledge base not found: {directory}"
        )

    documents = []

    for file_path in sorted(directory.glob("*.txt")):

        raw_text = file_path.read_text(encoding="utf-8")

        cleaned_text = clean_text(raw_text)

        if not cleaned_text:
            continue

        document = Document(
            document_id=file_path.stem,
            source=file_path.name,
            text=cleaned_text
        )

        documents.append(document)

    return documents