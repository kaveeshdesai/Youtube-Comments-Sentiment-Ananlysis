import re
from collections import Counter
from typing import Iterable, List, Tuple


# Basic lexicon derived from common positive/negative expressions.
POSITIVE_WORDS = {
    "love", "great", "awesome", "good", "nice", "amazing", "best", "cool",
    "fantastic", "wonderful", "excellent", "enjoy", "liked", "like", "helpful",
    "insightful", "beautiful", "fun", "funny", "wow", "brilliant"
}

NEGATIVE_WORDS = {
    "bad", "worst", "awful", "boring", "dislike", "hate", "terrible",
    "issue", "problem", "waste", "fake", "poor", "annoying", "bug",
    "broken", "slow", "confusing", "disappointed", "disappointing", "sad"
}

STOPWORDS = {
    "the", "and", "a", "to", "of", "in", "on", "for", "is", "it", "this",
    "that", "with", "was", "are", "be", "as", "at", "have", "has", "i",
    "you", "he", "she", "they", "we", "but", "if", "so", "or", "an", "my",
    "me", "our", "your", "from", "by", "not", "what", "why", "how", "can",
    "will", "would", "could", "should"
}


def _tokenize(text: str) -> List[str]:
    tokens = re.findall(r"[a-zA-Z']+", text.lower())
    return [t for t in tokens if t not in STOPWORDS and len(t) > 2]


def score_sentiment(text: str) -> float:
    """Compute a simple sentiment score based on lexicon hits."""
    tokens = _tokenize(text)
    if not tokens:
        return 0.0
    positives = sum(1 for t in tokens if t in POSITIVE_WORDS)
    negatives = sum(1 for t in tokens if t in NEGATIVE_WORDS)
    # Normalize by token count to avoid bias from longer comments.
    return (positives - negatives) / len(tokens)


def label_sentiment(score: float) -> str:
    if score > 0.05:
        return "positive"
    if score < -0.05:
        return "negative"
    return "neutral"


def analyze_comments(comments: Iterable[str]) -> List[Tuple[str, float, str]]:
    """Return list of tuples: (comment, score, label)."""
    analysis = []
    for comment in comments:
        score = score_sentiment(comment)
        label = label_sentiment(score)
        analysis.append((comment, score, label))
    return analysis


def common_comment(comments: Iterable[str]) -> str:
    normalized = [c.strip() for c in comments if c and c.strip()]
    if not normalized:
        return ""
    most_common, _ = Counter(normalized).most_common(1)[0]
    return most_common


def common_themes(comments: Iterable[str], top_n: int = 4) -> List[str]:
    tokens = []
    for comment in comments:
        tokens.extend(_tokenize(comment))
    if not tokens:
        return []
    top_terms = [word for word, _ in Counter(tokens).most_common(top_n)]
    return top_terms
