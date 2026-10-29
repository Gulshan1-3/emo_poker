"""Feature encoding for Texas Hold'em game states and affective vectors."""

from typing import List, Optional, Tuple
import numpy as np
import torch

from emo_poker.affective.state import AffectiveState
from emo_poker.engine.card import Card
from emo_poker.engine.game import Action, ActionType, PokerGame, Street


# 5 Discrete action abstractions for neural policy
NUM_ACTIONS = 5
ACTION_FOLD = 0
ACTION_CHECK_CALL = 1
ACTION_MIN_BET_RAISE = 2
ACTION_POT_BET_RAISE = 3
ACTION_ALL_IN = 4

FEATURE_DIM = 52 + 52 + 4 + 6 + 4  # 118 dimensions


class StateEncoder:
    """Encodes game state and affective vector into a normalized PyTorch tensor."""

    @staticmethod
    def encode(
        game: PokerGame,
        player_id: int,
        affective_state: Optional[AffectiveState] = None,
    ) -> torch.Tensor:
        """Construct the 118-dimensional feature vector."""
        vec = np.zeros(FEATURE_DIM, dtype=np.float32)
        idx = 0

        # 1. Private Hole Cards (52-dim multi-hot)
        curr_player = game.players[player_id]
        for card in curr_player.hole_cards:
            vec[idx + card.id] = 1.0
        idx += 52

        # 2. Public Board Cards (52-dim multi-hot)
        for card in game.board:
            vec[idx + card.id] = 1.0
        idx += 52

        # 3. Street (4-dim one-hot: Preflop, Flop, Turn, River)
        street_val = min(3, int(game.street))
        vec[idx + street_val] = 1.0
        idx += 4

        # 4. Pot, Stacks, and Betting Dynamics (6 features)
        scale = 2000.0
        opp_player = game.players[1 - player_id]
        call_cost = max(0, game.current_high_bet - curr_player.current_bet)
        pot = float(game.pot)

        vec[idx] = min(1.0, pot / scale)
        vec[idx + 1] = min(1.0, float(call_cost) / scale)
        vec[idx + 2] = min(1.0, float(curr_player.stack) / scale)
        vec[idx + 3] = min(1.0, float(opp_player.stack) / scale)
        vec[idx + 4] = 1.0 if game.button == player_id else 0.0
        vec[idx + 5] = (call_cost / (pot + call_cost)) if (pot + call_cost) > 0 else 0.0
        idx += 6

        # 5. Affective State Vector [T, C, R, F] (4 features)
        if affective_state is not None:
            t, c, r, f = affective_state.get_vector()
            vec[idx] = t
            vec[idx + 1] = c
            vec[idx + 2] = r
            vec[idx + 3] = f
        else:
            # Default calm / neutral state
            vec[idx] = 0.0
            vec[idx + 1] = 0.8
            vec[idx + 2] = 0.5
            vec[idx + 3] = 0.0
        idx += 4

        assert idx == FEATURE_DIM
        return torch.from_numpy(vec)

    @staticmethod
    def get_action_mask(game: PokerGame, player_id: int) -> torch.Tensor:
        """Returns a binary boolean mask [5] where True indicates a legal discrete action."""
        curr = game.players[player_id]
        opp = game.players[1 - player_id]
        call_cost = game.current_high_bet - curr.current_bet

        mask = torch.zeros(NUM_ACTIONS, dtype=torch.bool)

        # Action 0: FOLD (legal only if facing a bet)
        if call_cost > 0:
            mask[ACTION_FOLD] = True

        # Action 1: CHECK or CALL (always legal when player has chips or is checking)
        mask[ACTION_CHECK_CALL] = True

        # Can only bet/raise if player has remaining chips beyond call cost and opponent not all in
        can_raise = (not opp.is_all_in) and (curr.stack > call_cost)

        # Action 2: MIN_BET / MIN_RAISE
        if can_raise:
            mask[ACTION_MIN_BET_RAISE] = True

        # Action 3: POT_BET / POT_RAISE
        if can_raise and curr.stack > (call_cost + game.big_blind * 2):
            mask[ACTION_POT_BET_RAISE] = True

        # Action 4: ALL_IN
        if can_raise and (curr.current_bet + curr.stack > game.current_high_bet):
            mask[ACTION_ALL_IN] = True

        return mask

    @staticmethod
    def discrete_action_to_engine_action(
        discrete_idx: int, game: PokerGame, player_id: int
    ) -> Action:
        """Map discrete index (0..4) to a concrete engine Action."""
        curr = game.players[player_id]
        call_cost = game.current_high_bet - curr.current_bet
        legal = game.get_legal_actions()

        if not legal:
            return Action(ActionType.CHECK)

        # Action 0: FOLD
        if discrete_idx == ACTION_FOLD:
            fold_act = next((a for a in legal if a.action_type == ActionType.FOLD), None)
            return fold_act or legal[0]

        # Action 1: CHECK or CALL
        elif discrete_idx == ACTION_CHECK_CALL:
            if call_cost == 0:
                check_act = next((a for a in legal if a.action_type == ActionType.CHECK), None)
                return check_act or legal[0]
            else:
                call_act = next((a for a in legal if a.action_type == ActionType.CALL), None)
                return call_act or legal[0]

        # Action 2: MIN_BET or MIN_RAISE
        elif discrete_idx == ACTION_MIN_BET_RAISE:
            bet_act = next((a for a in legal if a.action_type in (ActionType.BET, ActionType.RAISE)), None)
            return bet_act or legal[0]

        # Action 3: POT_BET or POT_RAISE (or standard raise)
        elif discrete_idx == ACTION_POT_BET_RAISE:
            bet_act = next((a for a in legal if a.action_type in (ActionType.BET, ActionType.RAISE)), None)
            all_in_act = next((a for a in legal if a.action_type == ActionType.ALL_IN), None)
            return bet_act or all_in_act or legal[0]

        # Action 4: ALL_IN
        elif discrete_idx == ACTION_ALL_IN:
            all_in_act = next((a for a in legal if a.action_type == ActionType.ALL_IN), None)
            raise_act = next((a for a in legal if a.action_type in (ActionType.RAISE, ActionType.BET)), None)
            return all_in_act or raise_act or legal[0]

        return legal[0]
