"""HTTP Client and Game Adapter for Slumbot (slumbot.com).

Connects to Eric Jackson's world-class benchmark Heads-Up GTO solver.
"""

import json
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from emo_poker.agents.base import BasePokerAgent
from emo_poker.engine.card import Card
from emo_poker.engine.evaluator import calculate_equity_monte_carlo
from emo_poker.engine.game import Action, ActionType, PokerGame, Street


SLUMBOT_HOST = "https://slumbot.com"


@dataclass
class SlumbotHandResult:
    hand_num: int
    hole_cards: List[str]
    board: List[str]
    bot_hole_cards: List[str]
    action_sequence: str
    client_winnings: int
    session_total: int


class SlumbotAPIClient:
    """Manages HTTP communication with the official Slumbot API."""

    def __init__(self, host: str = SLUMBOT_HOST, timeout: float = 12.0):
        self.host = host.rstrip("/")
        self.timeout = timeout
        self.token: Optional[str] = None
        self.last_response: Dict[str, Any] = {}

    def _post(self, endpoint: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Send JSON POST request to Slumbot."""
        url = f"{self.host}{endpoint}"
        body = json.dumps(payload).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "User-Agent": "EmoPoker-Client/1.0",
        }
        req = urllib.request.Request(url, data=body, headers=headers)

        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                if "token" in data and data["token"]:
                    self.token = data["token"]
                self.last_response = data
                return data
        except urllib.error.HTTPError as e:
            err_msg = e.read().decode("utf-8") if e.fp else str(e)
            raise RuntimeError(f"Slumbot HTTP Error {e.code} on {url}: {err_msg}")
        except Exception as e:
            raise RuntimeError(f"Slumbot connection error on {url}: {e}")

    def new_hand(self) -> Dict[str, Any]:
        """Start a new hand against Slumbot."""
        payload = {"token": self.token or ""}
        return self._post("/api/new_hand", payload)

    def act(self, action_incr: str) -> Dict[str, Any]:
        """Submit action increment to Slumbot."""
        if not self.token:
            raise ValueError("Cannot act without active session token.")
        payload = {"token": self.token, "incr": action_incr}
        return self._post("/api/act", payload)

    def parse_card_strings(self, card_list: List[str]) -> List[Card]:
        """Convert Slumbot card strings (e.g. ['Ac', 'Kd']) to EmoPoker Card objects."""
        return [Card.from_str(s) for s in card_list]


class SlumbotMatchRunner:
    """Runs a series of hands between an EmoPoker agent and Slumbot."""

    def __init__(self, agent: BasePokerAgent, client: Optional[SlumbotAPIClient] = None):
        self.agent = agent
        self.client = client or SlumbotAPIClient()

    def play_hand(self, hand_index: int) -> SlumbotHandResult:
        """Play a single hand against Slumbot."""
        state = self.client.new_hand()
        client_pos = state.get("client_pos", 0)
        self.agent.player_id = client_pos

        max_turns = 15
        turn_count = 0

        # While hand is not finished (no winnings field returned)
        while "winnings" not in state and turn_count < max_turns:
            turn_count += 1
            hole_str = state.get("hole_cards", [])
            board_str = state.get("board", [])
            action_history = state.get("action", "")

            # Check if facing a bet on current street
            curr_street_str = action_history.split("/")[-1] if "/" in action_history else action_history
            bets = re.findall(r"b(\d+)", curr_street_str)
            is_facing_bet = bool(bets and not curr_street_str.endswith("c"))
            last_bet = int(bets[-1]) if bets else 0

            hole_cards = self.client.parse_card_strings(hole_str)
            board_cards = self.client.parse_card_strings(board_str)

            # Create game mirror for agent action selection
            game = PokerGame(
                starting_stacks=(20000, 20000),
                small_blind=50,
                big_blind=100,
            )
            game.button = 0
            game.players[client_pos].hole_cards = hole_cards
            game.board = board_cards
            num_slashes = action_history.count("/")
            game.street = Street(min(3, num_slashes))

            if is_facing_bet:
                game.current_high_bet = last_bet
                game.pot = last_bet * 2
            else:
                game.current_high_bet = 0
                game.pot = 200

            legal_actions = game.get_legal_actions()
            selected_action = self.agent.select_action(game, legal_actions)

            # Map agent action to Slumbot increment string
            if is_facing_bet:
                if selected_action.action_type == ActionType.FOLD:
                    incr = "f"
                elif selected_action.action_type in (ActionType.RAISE, ActionType.ALL_IN):
                    raise_amt = min(20000, max(last_bet + 200, last_bet * 2))
                    incr = f"b{raise_amt}"
                else:
                    incr = "c"
            else:
                if selected_action.action_type in (ActionType.BET, ActionType.RAISE, ActionType.ALL_IN):
                    bet_amt = 200 if game.street == Street.PREFLOP else 150
                    incr = f"b{bet_amt}"
                else:
                    incr = "k"

            # Post action to Slumbot
            state = self.client.act(incr)
            if "error_msg" in state:
                # Fallback to safe check/call if unexpected error
                fallback_incr = "c" if is_facing_bet else "k"
                state = self.client.act(fallback_incr)

        result = SlumbotHandResult(
            hand_num=hand_index,
            hole_cards=state.get("hole_cards", []),
            board=state.get("board", []),
            bot_hole_cards=state.get("bot_hole_cards", []),
            action_sequence=state.get("action", ""),
            client_winnings=state.get("winnings", 0),
            session_total=state.get("session_total", 0),
        )
        return result

    def run_match(self, num_hands: int = 5, delay_sec: float = 0.5) -> List[SlumbotHandResult]:
        """Play multiple hands against Slumbot."""
        results = []
        for i in range(1, num_hands + 1):
            res = self.play_hand(i)
            results.append(res)
            time.sleep(delay_sec)
        return results
