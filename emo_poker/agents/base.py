"""Abstract base class for poker agents."""

from abc import ABC, abstractmethod
from typing import List, Optional

from emo_poker.engine.game import Action, HandSummary, PokerGame


class BasePokerAgent(ABC):
    """Abstract interface for all poker agents."""

    def __init__(self, name: str, player_id: int = 0):
        self.name = name
        self.player_id = player_id

    @abstractmethod
    def select_action(self, game: PokerGame, legal_actions: List[Action]) -> Action:
        """Select one action from the list of legal actions given current game state."""
        pass

    def observe_hand_result(self, summary: HandSummary) -> None:
        """Observe completed hand outcome for learning, telemetry, or emotional update."""
        pass

    def reset(self) -> None:
        """Reset internal session state."""
        pass
