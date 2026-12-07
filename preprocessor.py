"""Text cleaning and preparation for topic modeling."""

from __future__ import annotations

import html
import re
import string

import nltk
import pandas as pd
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize


EMOJI_RE = re.compile(
    "["
    "\U0001F600-\U0001F64F"
    "\U0001F300-\U0001F5FF"
    "\U0001F680-\U0001F6FF"
    "\U0001F1E0-\U0001F1FF"
    "\U00002700-\U000027BF"
    "\U000024C2-\U0001F251"
    "]+",
    flags=re.UNICODE,
)
URL_RE = re.compile(r"(https?://\S+|www\.\S+)", flags=re.IGNORECASE)
HTML_RE = re.compile(r"<[^>]+>")
NUMBER_RE = re.compile(r"\d+" )


def ensure_nltk_resources() -> None:
    """Download required NLTK resources only if they are absent."""
    for resource, package in (
        ("tokenizers/punkt", "punkt"),
        ("tokenizers/punkt_tab", "punkt_tab"),
        ("corpora/stopwords", "stopwords"),
        ("corpora/wordnet", "wordnet"),
    ):
        try:
            nltk.data.find(resource)
        except LookupError:
            nltk.download(package, quiet=True)


def clean_text(text: str, custom_stopwords: set[str] | None = None) -> str:
    """Clean one review and return a space-separated list of lemma tokens."""
    ensure_nltk_resources()
    value = "" if pd.isna(text) else str(text)
    value = html.unescape(value)
    value = URL_RE.sub(" ", value)
    value = HTML_RE.sub(" ", value)
    value = EMOJI_RE.sub(" ", value)
    value = NUMBER_RE.sub(" ", value)
    value = value.lower()
    value = value.translate(str.maketrans("", "", string.punctuation))

    tokens = word_tokenize(value)
    base_stopwords = set(stopwords.words("english"))
    extra_stopwords = {item.strip().lower() for item in (custom_stopwords or set()) if item.strip()}
    base_stopwords.update(extra_stopwords)
    lemmatizer = WordNetLemmatizer()

    cleaned = [
        lemmatizer.lemmatize(token)
        for token in tokens
        if token not in base_stopwords and len(token) >= 3 and token.isalpha()
    ]
    return " ".join(cleaned)


def preprocess_reviews(
    frame: pd.DataFrame,
    custom_stopwords: str | set[str] | None = None,
) -> tuple[pd.DataFrame, dict[str, float | int]]:
    """Clean review text and return retained data with summary statistics."""
    if isinstance(custom_stopwords, str):
        custom_set = {
            item.strip().lower()
            for item in custom_stopwords.split(",")
            if item.strip()
        }
    else:
        custom_set = set(custom_stopwords or [])

    cleaned_frame = frame.copy()
    original_count = len(cleaned_frame)
    cleaned_frame["cleaned_text"] = cleaned_frame["review_text"].apply(
        lambda text: clean_text(text, custom_set)
    )
    cleaned_frame = cleaned_frame.loc[
        cleaned_frame["cleaned_text"].str.strip().astype(bool)
    ].copy()

    word_lists = cleaned_frame["cleaned_text"].str.split()
    vocabulary = {token for words in word_lists for token in words}
    average_words = (
        float(word_lists.map(len).mean()) if len(cleaned_frame) else 0.0
    )
    stats: dict[str, float | int] = {
        "original_count": original_count,
        "retained_count": len(cleaned_frame),
        "vocabulary_size": len(vocabulary),
        "average_word_count": average_words,
    }
    return cleaned_frame, stats
