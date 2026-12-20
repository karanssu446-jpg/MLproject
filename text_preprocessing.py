"""Shared, importable email text cleaning function for training and prediction."""
import re

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS


def clean_text(text):
    """Lowercase, remove non-letter characters and English stopwords."""
    text = str(text).lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    words = [word for word in text.split() if word not in ENGLISH_STOP_WORDS]
    return " ".join(words)
