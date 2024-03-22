from pydantic import BaseModel
from pathlib import Path

class Settings(BaseModel):
    project_name: str = "Search Ranking Engine"
    dataset_path: Path = Path("datasets/news.jsonl")

settings = Settings()