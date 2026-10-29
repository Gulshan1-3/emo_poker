"""Card representation and utilities for poker simulation."""

from enum import IntEnum
from typing import List, Tuple, Union


class Suit(IntEnum):
    CLUBS = 0
    DIAMONDS = 1
    HEARTS = 2
    SPADES = 3

    @property
    def symbol(self) -> str:
        return ["♣", "♦", "♥", "♠"][self.value]

    @property
    def char(self) -> str:
        return ["c", "d", "h", "s"][self.value]

    @classmethod
    def from_char(cls, char: str) -> "Suit":
        char = char.lower()
        mapping = {"c": cls.CLUBS, "d": cls.DIAMONDS, "h": cls.HEARTS, "s": cls.SPADES}
        if char not in mapping:
            raise ValueError(f"Invalid suit character: {char}")
        return mapping[char]


class Rank(IntEnum):
    TWO = 2
    THREE = 3
    FOUR = 4
    FIVE = 5
    SIX = 6
    SEVEN = 7
    EIGHT = 8
    NINE = 9
    TEN = 10
    JACK = 11
    QUEEN = 12
    KING = 13
    ACE = 14

    @property
    def char(self) -> str:
        chars = {
            2: "2", 3: "3", 4: "4", 5: "5", 6: "6", 7: "7", 8: "8",
            9: "9", 10: "T", 11: "J", 12: "Q", 13: "K", 14: "A"
        }
        return chars[self.value]

    @classmethod
    def from_char(cls, char: str) -> "Rank":
        char = char.upper()
        mapping = {
            "2": cls.TWO, "3": cls.THREE, "4": cls.FOUR, "5": cls.FIVE,
            "6": cls.SIX, "7": cls.SEVEN, "8": cls.EIGHT, "9": cls.NINE,
            "T": cls.TEN, "10": cls.TEN, "J": cls.JACK, "Q": cls.QUEEN,
            "K": cls.KING, "A": cls.ACE
        }
        if char not in mapping:
            raise ValueError(f"Invalid rank character: {char}")
        return mapping[char]


class Card:
    """Represents a standard playing card with rank and suit."""

    __slots__ = ("rank", "suit", "_id")

    def __init__(self, rank: Union[Rank, int], suit: Union[Suit, int]):
        self.rank = Rank(rank)
        self.suit = Suit(suit)
        # ID 0..51: (rank - 2) * 4 + suit
        self._id = (int(self.rank) - 2) * 4 + int(self.suit)

    @property
    def id(self) -> int:
        return self._id

    @classmethod
    def from_id(cls, card_id: int) -> "Card":
        if not (0 <= card_id < 52):
            raise ValueError(f"Card ID must be between 0 and 51, got {card_id}")
        rank = (card_id // 4) + 2
        suit = card_id % 4
        return cls(rank, suit)

    @classmethod
    def from_str(cls, card_str: str) -> "Card":
        card_str = card_str.strip()
        if len(card_str) == 2:
            r_char, s_char = card_str[0], card_str[1]
        elif len(card_str) == 3 and card_str.startswith("10"):
            r_char, s_char = "T", card_str[2]
        else:
            raise ValueError(f"Cannot parse card string: '{card_str}'")
        return cls(Rank.from_char(r_char), Suit.from_char(s_char))

    @property
    def rank_char(self) -> str:
        return self.rank.char

    @property
    def suit_char(self) -> str:
        return self.suit.char

    def __repr__(self) -> str:
        return f"{self.rank.char}{self.suit.char}"

    def __str__(self) -> str:
        return f"{self.rank.char}{self.suit.char}"

    def __eq__(self, other: object) -> bool:
        if isinstance(other, Card):
            return self._id == other._id
        return False

    def __hash__(self) -> int:
        return self._id

    def __lt__(self, other: "Card") -> bool:
        return self._id < other._id
