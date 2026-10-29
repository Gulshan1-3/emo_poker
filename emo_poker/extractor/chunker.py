"""Semantic chunking and affective relevance filtering for long poker transcripts."""

import re
from dataclasses import dataclass
from typing import List, Set


@dataclass
class TextChunk:
    chunk_index: int
    text: str
    word_count: int
    relevance_score: float
    matched_keywords: List[str]


class TranscriptChunker:
    """Splits transcripts into overlapping chunks and filters for poker emotional content."""

    AFFECTIVE_KEYWORDS: Set[str] = {
        # Triggers
        "bad beat", "cooler", "river", "suck out", "suck-out", "two-outer",
        "downswing", "drawdown", "stacked", "lost", "cooler", "flip",
        # Emotional / Affective States
        "tilt", "tilted", "tilting", "steaming", "frustrated", "frustration",
        "angry", "anger", "revenge", "injustice", "hate losing", "desperation",
        "scared", "fear", "anxiety", "ego", "shame", "chasing", "gamble",
        # Regulation & Mental Game
        "mental game", "reappraisal", "breathe", "breathing", "reset",
        "expected value", "+ev", "-ev", "variance", "discipline", "composure",
        "patience", "long run", "long term", "sample size", "process", "routine"
    }

    def __init__(self, chunk_size_words: int = 400, overlap_words: int = 80):
        self.chunk_size_words = chunk_size_words
        self.overlap_words = overlap_words

    def chunk_text(self, text: str) -> List[TextChunk]:
        """Split text into overlapping word windows and compute affective relevance."""
        words = text.split()
        if not words:
            return []

        chunks: List[TextChunk] = []
        step = max(1, self.chunk_size_words - self.overlap_words)
        chunk_idx = 0

        for i in range(0, len(words), step):
            chunk_words = words[i : i + self.chunk_size_words]
            chunk_str = " ".join(chunk_words)
            score, matches = self.score_affective_relevance(chunk_str)

            chunks.append(
                TextChunk(
                    chunk_index=chunk_idx,
                    text=chunk_str,
                    word_count=len(chunk_words),
                    relevance_score=score,
                    matched_keywords=matches,
                )
            )
            chunk_idx += 1

            if i + self.chunk_size_words >= len(words):
                break

        return chunks

    def score_affective_relevance(self, text: str) -> tuple[float, List[str]]:
        """Score text by density and variety of poker psychology keywords."""
        lower_text = text.lower()
        matched = []
        for kw in self.AFFECTIVE_KEYWORDS:
            if " " in kw:
                if kw in lower_text:
                    matched.append(kw)
            else:
                if re.search(r"\b" + re.escape(kw) + r"\b", lower_text):
                    matched.append(kw)

        # Base score on unique keywords matched
        # 1 match -> ~0.20, 3 matches -> ~0.50, 5+ matches -> ~0.80+
        num_matches = len(matched)
        if num_matches == 0:
            return 0.0, []

        score = min(1.0, 0.15 + (num_matches * 0.13))
        return round(score, 3), matched

    def filter_high_signal_chunks(
        self, chunks: List[TextChunk], min_relevance_score: float = 0.25
    ) -> List[TextChunk]:
        """Keep only chunks that meet or exceed minimum affective relevance threshold."""
        return [c for c in chunks if c.relevance_score >= min_relevance_score]
