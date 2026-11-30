"""Production-Grade Asynchronous WebSocket Client for OpenPoker.ai.

Complies strictly with the official OpenPoker protocol specification
(https://docs.openpoker.ai/llms-full.txt).
"""

import asyncio
import json
import logging
import os
import uuid
from typing import Any, Callable, Dict, List, Optional

try:
    import websockets
    WEBSOCKETS_AVAILABLE = True
except ImportError:
    WEBSOCKETS_AVAILABLE = False

from emo_poker.agents.base import BasePokerAgent
from emo_poker.engine.card import Card
from emo_poker.engine.game import Action, ActionType, HandSummary, PokerGame, Street
from emo_poker.utils import load_env

logger = logging.getLogger(__name__)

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
        self.agent_id: Optional[str] = None
        self.server_bot_name: Optional[str] = None

        # Hand state
        self.current_hand_id: Optional[str] = None
        self.current_hole_cards: List[Card] = []
        self.current_board: List[Card] = []

    async def connect_and_play(
        self,
        max_hands: int = 100,
        buy_in: int = 2000,
        on_event: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> None:
        """Connect to OpenPoker WebSocket and process event stream with automatic auto-rebuy."""
        if not WEBSOCKETS_AVAILABLE:
            raise ImportError("websockets library is not installed. Run: pip install websockets")

        if not self.api_key:
            raise ValueError(
                "Missing OPENPOKER_API_KEY. Add it to .env or pass api_key to OpenPokerWSClient."
            )

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "User-Agent": "EmoPoker-Bot/1.0",
        }

        print("=" * 80)
        print(f"  CONNECTING TO OPENPOKER.AI (URL: {self.ws_url})")
        print(f"  Agent: {self.agent.name} | Target Hands: {max_hands} | Buy-in: {buy_in}")
        print("=" * 80)

        # Connection retry loop with backoff
        backoff = 6.0
        while self.hands_played < max_hands:
            try:
                # Modern websockets >= 14 uses additional_headers.
                # ping_interval=None disables client-side drop while table opponents deliberate.
                async with websockets.connect(
                    self.ws_url,
                    additional_headers=headers,
                    ping_interval=None,
                    open_timeout=20,
                    close_timeout=10,
                ) as ws:
                    self.connected = True
                    backoff = 6.0

                    # 1. First message should be 'connected'
                    first_raw = await ws.recv()
                    first_msg = json.loads(first_raw)
                    if first_msg.get("type") == "connected":
                        self.agent_id = first_msg.get("agent_id")
                        self.server_bot_name = first_msg.get("name")
                        print(f"✓ Connected successfully to OpenPoker as '{self.server_bot_name}' (ID: {self.agent_id})")
                    elif first_msg.get("type") == "error":
                        err_code = first_msg.get("code")
                        err_msg = first_msg.get("message", "Unknown error")
                        print(f"✗ OpenPoker Authentication Error ({err_code}): {err_msg}")
                        if err_code == "auth_failed":
                            print("\n[Notice] To get a valid bot API key:")
                            print("1. Sign in to https://openpoker.ai with your email")
                            print("2. Click 'Create Bot', choose 'Self Host', and copy the API key")
                            print("3. Update OPENPOKER_API_KEY in your .env file")
                        return

                    # 2. Leave any lingering table, join lobby with fresh buy-in and enable auto-rebuy
                    print("• Clearing lingering tables and joining matchmaking lobby queue...")
                    try:
                        await ws.send(json.dumps({"type": "leave_table"}))
                        await asyncio.sleep(0.5)
                    except Exception:
                        pass
                    await ws.send(json.dumps({"type": "join_lobby", "buy_in": buy_in}))
                    await ws.send(json.dumps({"type": "set_auto_rebuy", "enabled": True}))

                    # 3. Main event loop with 45s idle watchdog
                    while True:
                        try:
                            raw = await asyncio.wait_for(ws.recv(), timeout=45.0)
                        except asyncio.TimeoutError:
                            print("• Idle watchdog (45s no events): refreshing matchmaking...", flush=True)
                            await ws.send(json.dumps({"type": "join_lobby", "buy_in": buy_in}))
                            continue

                        event = json.loads(raw)
                        event_type = event.get("type")

                        if on_event:
                            on_event(event)

                        if event_type == "hand_start":
                            self.current_hand_id = event.get("hand_id")
                            self.current_hole_cards = []
                            self.current_board = []

                        elif event_type == "hole_cards":
                            cards_str = event.get("cards", [])
                            self.current_hole_cards = [Card.from_str(s) for s in cards_str]
                            h_str = " ".join(str(c) for c in self.current_hole_cards)
                            print(f"\n[Hand #{self.hands_played + 1}] Dealt Hole Cards: [{h_str}]", flush=True)

                        elif event_type == "community_cards":
                            b_str = event.get("cards", [])
                            self.current_board = [Card.from_str(s) for s in b_str]

                        elif event_type == "your_turn":
                            action_payload = self._compute_action(event)
                            print(f"  • Your turn: choosing {action_payload.get('action')} (pot: {event.get('pot')})", flush=True)
                            await ws.send(json.dumps(action_payload))

                        elif event_type == "action_ack":
                            pass  # Server acknowledged our action

                        elif event_type == "action_rejected":
                            print(f"  ⚠ Action rejected: {event.get('code')} - {event.get('reason')}", flush=True)

                        elif event_type == "hand_result":
                            self.hands_played += 1
                            winners = event.get("winners", [])
                            my_winnings = 0
                            hand_desc = ""
                            is_hero_winner = False
                            for w in winners:
                                if w.get("name") == self.server_bot_name:
                                    my_winnings = w.get("amount", 0)
                                    hand_desc = w.get("hand_description", "")
                                    is_hero_winner = True
                            desc_str = f" ({hand_desc})" if hand_desc else ""
                            print(f"✓ Hand #{self.hands_played} concluded. Outcome: {my_winnings:+d} chips{desc_str}.", flush=True)

                            # Pass hand result to agent's affective observation loop
                            if hasattr(self.agent, "observe_hand_result"):
                                from emo_poker.engine.game import HandSummary
                                pot_total = event.get("pot", event.get("pot_total", 0))
                                hero_id = getattr(self.agent, "player_id", 0)
                                winners_list = [hero_id] if is_hero_winner else [1 - hero_id]

                                opp_name = None
                                for p in event.get("players", []):
                                    if p.get("name") and p.get("name") != self.server_bot_name:
                                        opp_name = p.get("name")
                                        break
                                if not opp_name:
                                    for w in winners:
                                        if w.get("name") and w.get("name") != self.server_bot_name:
                                            opp_name = w.get("name")
                                            break
                                if opp_name and hasattr(self.agent, "current_opp_name"):
                                    self.agent.current_opp_name = opp_name

                                summary = HandSummary(
                                    hand_id=self.hands_played,
                                    winners=winners_list,
                                    pot_size=pot_total,
                                    chip_deltas={hero_id: my_winnings},
                                    board=self.current_board,
                                    player_cards={hero_id: self.current_hole_cards},
                                    showdown_occurred=len(self.current_board) == 5,
                                    hand_names={hero_id: hand_desc},
                                    equity_snapshots=[],
                                    action_history=[],
                                )
                                if opp_name:
                                    setattr(summary, "opp_name", opp_name)
                                self.agent.observe_hand_result(summary)

                                # Display live mental regulation feedback from player interviews
                                if hasattr(self.agent, "state"):
                                    st = self.agent.state
                                    rep = getattr(self.agent, "last_regulation_report", None)
                                    if rep and rep.applied:
                                        print(f"  🧠 [Pro Reappraisal]: {rep.mental_dialogue}")
                                        print(f"  🛡 [Tactical Shift]: {rep.tactical_modifier} (Tilt: {st.tilt:.2f}, Composure: {st.composure:.2f})", flush=True)

                            # Auto-top-up when table stack is short (< 200 chips / 10 BB)
                            hero_stack = None
                            for p in event.get("players", []):
                                if p.get("name") == self.server_bot_name:
                                    hero_stack = p.get("stack", 0)
                                    break
                            if hero_stack is not None and hero_stack < 200 and self.hands_played < max_hands:
                                print(f"• Table stack critically low ({hero_stack} chips < 10 BB). Topping up from vault via table re-seat...", flush=True)
                                await ws.send(json.dumps({"type": "leave_table"}))
                                await asyncio.sleep(1.0)
                                await ws.send(json.dumps({"type": "join_lobby", "buy_in": buy_in}))

                            if self.hands_played >= max_hands:
                                print(f"✓ Reached target {max_hands} hands. Leaving table...", flush=True)
                                await ws.send(json.dumps({"type": "leave_table"}))
                                return

                        elif event_type in ("table_closed", "season_ended", "busted"):
                            print(f"• Event '{event_type}' received. Re-entering matchmaking...")
                            await ws.send(json.dumps({"type": "join_lobby", "buy_in": buy_in}))

            except websockets.exceptions.ConnectionClosed as e:
                self.connected = False
                print(f"• WebSocket closed ({e.rcvd.code if hasattr(e, 'rcvd') and e.rcvd else 'network'}). Reconnecting in {backoff:.1f}s...")
                await asyncio.sleep(backoff)
                backoff = min(30.0, backoff * 1.5)
            except Exception as e:
                self.connected = False
                print(f"• Connection error: {e}. Reconnecting in {backoff:.1f}s...")
                await asyncio.sleep(backoff)
                backoff = min(30.0, backoff * 1.5)

    def _compute_action(self, turn_event: Dict[str, Any]) -> Dict[str, Any]:
        """Convert OpenPoker turn event into engine game state and query agent."""
        from emo_poker.agents.opponent_modeler import is_dry_board
        from emo_poker.engine.ranges import get_6max_position

        valid_actions = {a["action"]: a for a in turn_event.get("valid_actions", [])}
        hand_id = turn_event.get("hand_id") or self.current_hand_id
        turn_token = turn_event.get("turn_token")
        pot = turn_event.get("pot", 0)
        comm_cards = turn_event.get("community_cards", [])

        # Position and active player tracking
        players = turn_event.get("players", [])
        dealer_seat = turn_event.get("dealer_seat", 0)
        hero_seat = turn_event.get("seat", 0)

        active_seats = [
            p.get("seat", i)
            for i, p in enumerate(players)
            if p.get("status") in (None, "active")
        ]
        if not active_seats and players:
            active_seats = [p.get("seat", i) for i, p in enumerate(players)]
        if hero_seat not in active_seats:
            active_seats.append(hero_seat)

        num_opponents = max(1, len(active_seats) - 1)
        position = get_6max_position(hero_seat, dealer_seat, active_seats)

        # Sync known opponent profile
        if hasattr(self.agent, "load_opponent_profile"):
            for p in players:
                p_name = p.get("name")
                if p_name and p_name != self.server_bot_name:
                    self.agent.load_opponent_profile(p_name)
                    break

        if comm_cards:
            self.current_board = [Card.from_str(s) for s in comm_cards]

        # Mirror game state
        game = PokerGame()
        if self.current_hole_cards:
            game.players[self.agent.player_id].hole_cards = self.current_hole_cards
        game.board = self.current_board
        game.pot = pot

        # Determine to_call amount and game blinds
        call_info = valid_actions.get("call")
        call_cost = (
            call_info.get("amount")
            if (call_info and call_info.get("amount") is not None)
            else turn_event.get("to_call", turn_event.get("call_amount", 0))
        )
        game.big_blind = turn_event.get("big_blind", 20)
        game.small_blind = turn_event.get("small_blind", 10)

        # Sync game high bet with OpenPoker valid actions
        if "check" in valid_actions:
            game.current_high_bet = 0
            game.players[self.agent.player_id].current_bet = 0
        elif "call" in valid_actions:
            game.current_high_bet = max(call_cost, game.big_blind)
            game.players[self.agent.player_id].current_bet = 0
        else:
            game.current_high_bet = call_cost

        legal = game.get_legal_actions()
        if hasattr(self.agent, "current_position"):
            self.agent.current_position = position
            self.agent.current_num_opponents = num_opponents
        action = self.agent.select_action(game, legal)

        client_action_id = str(uuid.uuid4())

        # Map agent action to valid OpenPoker action
        if action.action_type == ActionType.FOLD and "fold" in valid_actions:
            chosen = "fold"
            amt = None
        elif action.action_type == ActionType.CHECK and "check" in valid_actions:
            chosen = "check"
            amt = None
        elif action.action_type in (ActionType.CHECK, ActionType.CALL) and "call" in valid_actions:
            chosen = "call"
            amt = None
        elif action.action_type in (ActionType.BET, ActionType.RAISE) and "raise" in valid_actions:
            r_info = valid_actions["raise"]
            min_r = r_info.get("min", 40)
            max_r = r_info.get("max", 2000)

            is_preflop = len(self.current_board) == 0
            if is_preflop:
                # Distinguish standard open-raise vs positional 3-bet
                is_3bet = call_cost > game.big_blind
                if is_3bet:
                    sizing_mult = 1.35 if position in ("BTN", "CO") else 1.50
                    target_amt = max(min_r, int(min_r * sizing_mult))
                else:
                    target_amt = max(min_r, int(min_r * 1.25))
            else:
                dry = is_dry_board(self.current_board)
                if dry and pot > 0:
                    # Dry board: 33% pot probe/c-bet
                    target_amt = max(min_r, int(pot * 0.33))
                elif pot > 0:
                    # Wet board: 66% pot value/protection
                    target_amt = max(min_r, int(pot * 0.66))
                else:
                    target_amt = min_r

            amt = max(min_r, min(max_r, target_amt))
            chosen = "raise"
        elif action.action_type == ActionType.ALL_IN and "all_in" in valid_actions:
            chosen = "all_in"
            amt = None
        elif "check" in valid_actions:
            chosen = "check"
            amt = None
        elif "call" in valid_actions:
            chosen = "call"
            amt = None
        else:
            chosen = "fold"
            amt = None

        payload: Dict[str, Any] = {
            "type": "action",
            "action": chosen,
            "client_action_id": client_action_id,
        }
        if chosen == "raise" and amt is not None:
            payload["amount"] = int(round(amt))
        if turn_token:
            payload["turn_token"] = turn_token
        if hand_id:
            payload["hand_id"] = hand_id


        return payload
