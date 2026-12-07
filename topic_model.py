"""LDA and LSA topic modeling utilities."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.decomposition import LatentDirichletAllocation, PCA, TruncatedSVD
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer


def fit_topic_model(
    texts: pd.Series | list[str],
    model_type: str = "LDA",
    n_topics: int = 5,
    n_top_words: int = 10,
    max_df: float = 0.95,
    min_df: int = 2,
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, object, object]:
    """Fit LDA or LSA and return keywords, assignments, coordinates, and fitted objects."""
    documents = [str(text) for text in texts if str(text).strip()]
    if not documents:
        raise ValueError("No text documents are available for topic modeling.")

    n_topics = max(1, min(int(n_topics), len(documents)))
    n_top_words = max(1, int(n_top_words))
    effective_min_df = min_df
    try:
        if len(documents) < 2:
            effective_min_df = 1
    except TypeError:
        effective_min_df = 1

    if model_type.upper().startswith("LSA"):
        vectorizer = TfidfVectorizer(
            max_df=max_df,
            min_df=effective_min_df,
            stop_words=None,
        )
        try:
            matrix = vectorizer.fit_transform(documents)
        except ValueError:
            vectorizer = TfidfVectorizer(
                max_df=max_df,
                min_df=1,
                stop_words=None,
            )
            matrix = vectorizer.fit_transform(documents)
        components_limit = max(1, min(n_topics, matrix.shape[1]))
        if components_limit < n_topics:
            n_topics = components_limit
        model = TruncatedSVD(n_components=n_topics, random_state=42)
    else:
        vectorizer = CountVectorizer(
            max_df=max_df,
            min_df=effective_min_df,
            stop_words=None,
        )
        try:
            matrix = vectorizer.fit_transform(documents)
        except ValueError:
            vectorizer = CountVectorizer(
                max_df=max_df,
                min_df=1,
                stop_words=None,
            )
            matrix = vectorizer.fit_transform(documents)
        n_topics = max(1, min(n_topics, matrix.shape[1], len(documents)))
        model = LatentDirichletAllocation(
            n_components=n_topics,
            random_state=42,
            learning_method="batch",
            max_iter=20,
        )

    if matrix.shape[0] == 0 or matrix.shape[1] == 0:
        raise ValueError("The text corpus is too small or contains no usable terms.")

    document_topics = model.fit_transform(matrix)
    feature_names = np.asarray(vectorizer.get_feature_names_out())

    keywords_rows: list[dict[str, object]] = []
    for topic_index, topic in enumerate(model.components_):
        top_indices = topic.argsort()[::-1][:n_top_words]
        for rank, feature_index in enumerate(top_indices, start=1):
            weight = float(topic[feature_index])
            keywords_rows.append(
                {
                    "topic": topic_index,
                    "topic_label": f"Topic {topic_index + 1}",
                    "rank": rank,
                    "keyword": str(feature_names[feature_index]),
                    "weight": weight,
                }
            )
    keywords = pd.DataFrame(keywords_rows)

    dominant = np.argmax(document_topics, axis=1)
    scores = document_topics[np.arange(len(documents)), dominant]
    assignments = pd.DataFrame(
        {
            "dominant_topic": dominant,
            "topic_label": [f"Topic {topic + 1}" for topic in dominant],
            "topic_score": scores,
        }
    )

    coordinate_count = min(2, document_topics.shape[1], document_topics.shape[0])
    if coordinate_count >= 2:
        coordinates = PCA(n_components=2, random_state=42).fit_transform(document_topics)
    elif coordinate_count == 1:
        coordinates = np.column_stack(
            [document_topics[:, 0], np.zeros(len(document_topics))]
        )
    else:
        coordinates = np.zeros((len(documents), 2))

    return keywords, assignments, coordinates, model, vectorizer
