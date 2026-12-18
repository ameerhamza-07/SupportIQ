
import json
import hashlib

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]

KNOWLEDGE_DIR = PROJECT_ROOT / "knowledge_base"


def parse_markdown_sections(text):

    title = None
    sections = []

    current_heading = None
    current_lines = []

    for raw_line in text.splitlines():

        line = raw_line.strip()

        if line.startswith("# "):

            if title is not None:
                raise ValueError("Multiple document titles.")

            title = line[2:].strip()

        elif line.startswith("## "):

            if current_heading is not None:

                content = " ".join(current_lines).strip()

                if not content:
                    raise ValueError("Empty document section.")

                sections.append({
                    "heading": current_heading,
                    "text": content
                })

            current_heading = line[3:].strip()

            if not current_heading:
                raise ValueError("Empty section heading.")

            current_lines = []

        elif line:

            if current_heading is None:
                raise ValueError("Text outside a section.")

            current_lines.append(line)

    if current_heading is not None:

        content = " ".join(current_lines).strip()

        if not content:
            raise ValueError("Empty document section.")

        sections.append({
            "heading": current_heading,
            "text": content
        })

    if not title or not sections:
        raise ValueError("Invalid policy document.")

    headings = [
        section["heading"]
        for section in sections
    ]

    if len(headings) != len(set(headings)):
        raise ValueError("Duplicate section headings.")

    return title, sections


def load_knowledge_documents(
    knowledge_dir=KNOWLEDGE_DIR
):

    knowledge_dir = Path(knowledge_dir).resolve()

    manifest_path = knowledge_dir / "manifest.json"

    manifest = json.loads(
        manifest_path.read_text(encoding="utf-8")
    )

    documents = []

    seen_ids = set()

    for entry in manifest["documents"]:

        document_id = entry["document_id"]

        if document_id in seen_ids:
            raise ValueError("Duplicate document ID.")

        path = (
            knowledge_dir / entry["filename"]
        ).resolve()

        if path.parent != knowledge_dir:
            raise ValueError("Invalid document path.")

        actual_hash = hashlib.sha256(
            path.read_bytes()
        ).hexdigest()

        if actual_hash != entry["sha256"]:

            raise ValueError(
                f"Document fingerprint mismatch: "
                f"{document_id}"
            )

        title, sections = parse_markdown_sections(
            path.read_text(encoding="utf-8")
        )

        if title != entry["title"]:
            raise ValueError("Document title mismatch.")

        if len(sections) != entry["sections"]:
            raise ValueError("Section count mismatch.")

        documents.append({
            **entry,
            "source": (
                f"knowledge_base/{entry['filename']}"
            ),
            "sections": sections
        })

        seen_ids.add(document_id)

    if len(documents) != manifest["document_count"]:
        raise ValueError("Document count mismatch.")

    return documents
