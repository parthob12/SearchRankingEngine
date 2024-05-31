Search Ranking Engine

Setup:
1. python -m venv .venv
2. source .venv/bin/activate
3. pip install -r requirements.txt
4. python scripts/setup_nltk.py

Build Dataset:
python scripts/make_dataset_agnews.py

Build Index:
python scripts/build_index.py

Run API:
uvicorn app.main:app --reload

Run Tests:
pytest -q

Evaluate:
python scripts/evaluate.py