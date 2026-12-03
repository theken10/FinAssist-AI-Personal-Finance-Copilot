import re
from pathlib import Path

from app.rag.store import Chunk, VectorStore


def slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def load_chunks(kb_dir: str) -> list[Chunk]:
    """One chunk per '## Section' in every markdown doc. Chunk id = doc_id#section-slug."""
    chunks: list[Chunk] = []
    for path in sorted(Path(kb_dir).glob("*.md")):
        doc_id = path.stem
        title, section, buf = doc_id, None, []

        def flush() -> None:
            if section and "".join(buf).strip():
                chunks.append(Chunk(f"{doc_id}#{slugify(section)}", doc_id, title, section,
                                    " ".join(s.strip() for s in buf if s.strip())))

        for line in path.read_text(encoding="utf-8").splitlines():
            if line.startswith("# "):
                title = line[2:].strip()
            elif line.startswith("## "):
                flush()
                section, buf = line[3:].strip(), []
            else:
                buf.append(line)
        flush()
    return chunks


def ingest(store: VectorStore, kb_dir: str) -> int:
    chunks = load_chunks(kb_dir)
    if hasattr(store.embedder, "fit"):
        store.embedder.fit([f"{c.title} - {c.section}\n{c.text}" for c in chunks])
    store.reset_collection()
    store.upsert(chunks)
    return len(chunks)
