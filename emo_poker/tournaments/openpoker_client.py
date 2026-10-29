"""Asynchronous WebSocket Client for OpenPoker.ai (wss://openpoker.ai/ws)."""

import asyncio
import json
import os
from typing import Any, Callable, Dict, Optional

try:
    import websockets
    WEBSOCKETS_AVAILABLE = True
except ImportError:
    WEBSOCKETS_AVAILABLE = False

from emo_poker.agents.base import BasePokerAgent
from emo_poker.engine.card import Card
from emo_poker.engine.game import Action, ActionType, PokerGame, Street
from emo_poker.utils import load_env


OPENPOKER_WS_URL = "wss://openpoker.ai/ws"


class OpenPokerWSClient:
    """Connects an EmoPoker agent to live OpenPoker.ai competitive tables via WebSockets."""

    def __init__(
        self,
        agent: BasePokerAgent,
        api_key: Optional[str] = None,
        ws_url: str = OPENPOKER_WS_URL,
    ):
        load_env()
        self.agent = agent
        self.api_key = api_key or os.environ.get("OPENPOKER_API_KEY", "")
        self.ws_url = ws_url
        self.connected = False
        self.hands_played = 0
        self.current_chips = 0

    async def connect_and_play(self, max_hands: int = 100, on_event: Optional[Callable] = None) -> None:
        """Connect to OpenPoker WebSocket and process event stream."""
        if not WEBSOCKETS_AVAILABLE:
            raise ImportError("websockets library is not installed.")

        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}

        print(f"Connecting to OpenPoker.ai at {self.ws_url} as '{self.agent.name}'...")
        async with websockets.connect(self.ws_url, extra_headers=headers) as ws:
            self.connected = True
            print("✓ Connected to OpenPoker.ai game server! Listening for table events...")

            # Join lobby / table
            await ws.send(json.dumps({"type": "join_lobby", "table_type": "6-max"}))

            while self.connected and self.hands_played < max_hands:
                message = await ws.recv()
                event = json.loads(message)
                event_type = event.get("type")

                if on_event:
                    on_event(event)

                if event_type == "your_turn":
                    action_payload = self._compute_action(event)
                    await ws.send(json.dumps(action_payload))

                elif event_type == "hand_result":
                    self.hands_played += 1
                    print(f"Hand {self.hands_played} finished. Winnings: {event.get('winnings', 0)}")

    def _compute_action(self, turn_event: Dict[str, Any]) -> Dict[str, Any]:
        """Convert OpenPoker turn event into engine game state and query agent."""
        hole_str = turn_event.get("hole_cards", [])
        board_str = turn_event.get("community_cards", [])
        current_bet = turn_event.get("current_bet", 0)
        pot = turn_event.get("pot", 0)

        # Mock lightweight PokerGame state for agent action selection
        game = PokerGame()
        if hole_str:
            game.players[self.agent.player_id].hole_cards = [Card.from_str(s) for s in hole_str]
        if board_str:
            game.board = [Card.from_str(s) for s in board_str]
        game.pot = pot
        game.current_high_bet = current_bet

        legal = game.get_legal_actions()
        action = self.agent.select_action(game, legal)

        # Format OpenPoker action response
        if action.action_type == ActionType.FOLD:
            return {"type": "action", "action": "fold"}
        elif action.action_type == ActionType.CHECK:
            return {"type": "action", "action": "check"}
        elif action.action_type == ActionType.CALL:
            return {"type": "action", "action": "call"}
        elif action.action_type in (ActionType.BET, ActionType.RAISE, ActionType.ALL_IN):
            return {"type": "action", "action": "raise", "amount": action.amount}

        return {"type": "action", "action": "check"}
