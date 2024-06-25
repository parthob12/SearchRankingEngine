import json
from pathlib import Path
from datetime import datetime
from datasets import load_dataset

def main():
    out = Path("datasets/news.jsonl")
    out.parent.mkdir(exist_ok=True)
    ds = load_dataset("ag_news", split="train")
    limit = 1200
    now = datetime.utcnow().isoformat() + "Z"
    with out.open("w", encoding="utf-8") as f:
        for i in range(limit):
            row = ds[i]
            obj = {
                "doc_id": f"ag_{i}",
                "title": row["title"],
                "text": row["text"],
                "source": "AG News",
                "published_at": now,
            }
            f.write(json.dumps(obj) + "\n")

if __name__ == "__main__":
    main()