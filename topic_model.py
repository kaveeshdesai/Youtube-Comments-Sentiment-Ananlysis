from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List

from sklearn.decomposition import LatentDirichletAllocation
from sklearn.feature_extraction.text import CountVectorizer


@dataclass
class TopicSummary:
    title: str
    keywords: List[str]
    example: str


def _vectorize(comments: List[str]):
    vectorizer = CountVectorizer(
        stop_words="english",
        lowercase=True,
        ngram_range=(1, 2),
        max_features=3000,
        min_df=2,
    )
    dtm = vectorizer.fit_transform(comments)
    return vectorizer, dtm


def generate_topic_summaries(
    comments: Iterable[str],
    num_topics: int = 4,
    words_per_topic: int = 4,
) -> List[TopicSummary]:
    """Extract topic keywords and representative example comments."""
    cleaned = [c.strip() for c in comments if c and c.strip()]
    if not cleaned:
        return []

    try:
        vectorizer, dtm = _vectorize(cleaned)
    except ValueError:
        return []

    if dtm.shape[1] == 0:
        return []

    lda = LatentDirichletAllocation(
        n_components=max(1, num_topics),
        learning_method="online",
        random_state=0,
        max_iter=15,
    )

    try:
        lda.fit(dtm)
    except ValueError:
        return []

    topic_weights = lda.transform(dtm)
    feature_names = vectorizer.get_feature_names_out()

    topics: List[TopicSummary] = []
    for idx, topic in enumerate(lda.components_):
        top_indices = topic.argsort()[: -words_per_topic - 1 : -1]
        keywords = [feature_names[i] for i in top_indices]

        # Choose a representative comment with highest probability for this topic
        if topic_weights.size > 0:
            top_comment_idx = topic_weights[:, idx].argmax()
            example = cleaned[top_comment_idx]
        else:
            example = ""

        topics.append(
            TopicSummary(
                title=f"Topic {idx + 1}",
                keywords=keywords,
                example=example,
            )
        )

    return topics


def extract_topics(
    comments: Iterable[str],
    num_topics: int = 4,
    words_per_topic: int = 4,
) -> List[str]:
    """Backward-compatible: return topic lines combining keywords and example."""
    summaries = generate_topic_summaries(comments, num_topics=num_topics, words_per_topic=words_per_topic)
    formatted: List[str] = []
    for summary in summaries:
        example_snippet = summary.example[:140] + ("…" if len(summary.example) > 140 else "")
        formatted.append(f"{summary.title}: {', '.join(summary.keywords)} — e.g., \"{example_snippet}\"")
    return formatted
