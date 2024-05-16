from app.search.preprocess import ensure_nltk_data

if __name__ == "__main__":
    ensure_nltk_data()
    print("NLTK setup complete")