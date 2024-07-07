import json
from dataclasses import dataclass
from pathlib import Path
from typing import List

@dataclass(frozen=True)
class Document:
    doc_id: str
    title: str
    text: str
    source: str | None = None
    published_at: str | None = None

def load_documents(path: Path) -> List[Document]:
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at {path}")

    docs = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            if not obj.get("doc_id") or not obj.get("title") or not obj.get("text"):
                continue
            docs.append(
                Document(
                    doc_id=obj["doc_id"],
                    title=obj["title"],
                    text=obj["text"],
                    source=obj.get("source"),
                    published_at=obj.get("published_at"),
                )
            )
    return docs