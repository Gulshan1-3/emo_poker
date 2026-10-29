"""Deck representation for poker simulation."""

import random
from typing import Iterable, List, Optional, Sequence

from emo_poker.engine.card import Card, Rank, Suit


class Deck:
    """Standard 52-card playing deck with deterministic shuffling support."""

    def __init__(self, rng: Optional[random.Random] = None):
        self._rng = rng or random.Random()
        self._cards: List[Card] = []
        self.reset()

    def reset(self) -> None:
        """Reset the deck with all 52 cards."""
        self._cards = [Card.from_id(i) for i in range(52)]

    def shuffle(self) -> None:
        """Shuffle the deck using the internal random generator."""
        self._rng.shuffle(self._cards)

    def draw(self, n: int = 1) -> List[Card]:
        """Draw n cards from the top of the deck."""
        if n > len(self._cards):
            raise ValueError(f"Cannot draw {n} cards from deck with {len(self._cards)} remaining.")
        drawn = self._cards[:n]
        self._cards = self._cards[n:]
        return drawn

    def draw_one(self) -> Card:
        """Draw a single card."""
        return self.draw(1)[0]

    def remove(self, cards: Sequence[Card]) -> None:
        """Remove specified cards from the deck (e.g. dealt hole cards / board)."""
        card_ids = {c.id for c in cards}
        self._cards = [c for c in self._cards if c.id not in card_ids]

    @property
    def remaining_count(self) -> int:
        return len(self._cards)

    @property
    def remaining_cards(self) -> List[Card]:
        return list(self._cards)
