"""Read local documents and produce traceable, tokenizer-aware chunks."""

from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path
import re
import unicodedata


@dataclass(frozen=True)
class Document:
    source: str
    title: str
    text: str


@dataclass(frozen=True)
class Chunk:
    id: str
    source: str
    title: str
    section: str
    text: str
    token_start: int
    token_end: int

    @property
    def search_text(self) -> str:
        return f"{self.title}\n{self.section}\n{self.text}"

    def to_dict(self) -> dict:
        return asdict(self)


def load_documents(directory: Path) -> list[Document]:
    if not directory.is_dir():
        raise ValueError(f"Document directory does not exist: {directory}")
    documents = []
    for path in sorted(directory.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in {".md", ".txt"}:
            continue
        text = unicodedata.normalize("NFKC", path.read_text(encoding="utf-8-sig"))
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        text = "\n".join(re.sub(r"[ \t]+", " ", line).strip() for line in text.splitlines()).strip()
        if not text:
            continue
        title_match = re.search(r"^# (.+)$", text, flags=re.MULTILINE)
        title = title_match.group(1) if title_match else path.stem.replace("_", " ").title()
        documents.append(Document(path.relative_to(directory).as_posix(), title, text))
    if not documents:
        raise ValueError("No nonempty UTF-8 .md or .txt documents found.")
    return documents


def corpus_fingerprint(documents: list[Document]) -> str:
    """Hash normalized content and relative names, independent of machine paths."""
    import json
    payload = [(doc.source, doc.text) for doc in documents]
    return sha256(json.dumps(payload, ensure_ascii=False).encode()).hexdigest()


def sections(document: Document):
    heading, body = "Overview", []
    for line in document.text.splitlines():
        match = re.match(r"^#{1,6}\s+(.+)$", line)
        if match:
            if "\n".join(body).strip():
                yield heading, "\n".join(body).strip()
            heading, body = match.group(1), []
        else:
            body.append(line)
    if "\n".join(body).strip():
        yield heading, "\n".join(body).strip()


def chunk_documents(documents, tokenizer, max_sequence_length: int,
                    chunk_size: int = 160, overlap: int = 32) -> list[Chunk]:
    """Window within sections; offsets refer to body tokens, with an exclusive end.

    Preserve original text using fast-tokenizer character offsets. Reserve space
    for title, heading and special tokens, then verify the complete encoder input.
    """
    if chunk_size < 8 or not 0 <= overlap < chunk_size:
        raise ValueError("chunk_size must be >= 8 and 0 <= overlap < chunk_size.")
    chunks = []
    for document in documents:
        for section_index, (heading, text) in enumerate(sections(document)):
            header_size = len(tokenizer.encode(f"{document.title}\n{heading}\n", add_special_tokens=False))
            size = min(chunk_size, max_sequence_length - header_size - tokenizer.num_special_tokens_to_add())
            if size <= overlap:
                raise ValueError(f"Title/heading too long for chunk overlap in {document.source}.")
            offsets = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
            start = 0
            while start < len(offsets):
                end = min(start + size, len(offsets))
                body = text[offsets[start][0]:offsets[end - 1][1]]
                identity = f"{document.source}:{section_index}:{start}:{end}:{body}"
                chunk = Chunk(sha256(identity.encode()).hexdigest()[:16], document.source,
                              document.title, heading, body, start, end)
                if len(tokenizer.encode(chunk.search_text)) > max_sequence_length:
                    raise ValueError(f"Encoder input exceeds token budget in {document.source}.")
                chunks.append(chunk)
                if end == len(offsets):
                    break
                start = end - overlap
    if not chunks:
        raise ValueError("Documents contain no indexable text beneath their headings.")
    return chunks
