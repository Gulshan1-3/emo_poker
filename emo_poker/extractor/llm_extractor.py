"""Dual-Mode Structured Extractor for poker affective episodes.

Supports:
1. Gemini 3.8 Flash via the official `google-genai` SDK (when GEMINI_API_KEY is present)
2. Deterministic Heuristic Extractor (offline fallback)
"""

import json
import os
import re
from abc import ABC, abstractmethod
from typing import List, Optional

from emo_poker.extractor.chunker import TextChunk
from emo_poker.extractor.ontology import AffectiveEpisode, RegulationStrategy, TiltType

try:
    from google import genai
    from google.genai import types
    from pydantic import BaseModel
    GEMINI_AVAILABLE = True
except ImportError:
    GEMINI_AVAILABLE = False


class BaseAffectiveExtractor(ABC):
    """Abstract interface for extracting AffectiveEpisode instances from text chunks."""

    @abstractmethod
    def extract_episodes(
        self, chunk: TextChunk, source_player: str = "Unknown Pro", source_medium: str = "Interview"
    ) -> List[AffectiveEpisode]:
        pass


class HeuristicAffectiveExtractor(BaseAffectiveExtractor):
    """Deterministic regex & pattern-matching extractor used for offline testing and fallback."""

    def extract_episodes(
        self, chunk: TextChunk, source_player: str = "Unknown Pro", source_medium: str = "Interview"
    ) -> List[AffectiveEpisode]:
        text = chunk.text
        lower = text.lower()
        episodes: List[AffectiveEpisode] = []

        # 1. Determine primary tilt profile
        tilt = TiltType.NONE
        if any(w in lower for w in ["bad beat", "cooler", "suck out", "two-outer", "injustice", "rivered"]):
            tilt = TiltType.INJUSTICE
        elif any(w in lower for w in ["downswing", "drawdown", "down 900k", "down 100k", "desperation", "chasing"]):
            tilt = TiltType.DESPERATION
        elif any(w in lower for w in ["revenge", "push me around", "teach him", "spite", "3-bet wars"]):
            tilt = TiltType.REVENGE
        elif any(w in lower for w in ["hate losing", "fish", "idiot", "entitled"]):
            tilt = TiltType.HATE_LOSING
        elif any(w in lower for w in ["mistake", "shame", "bluff caught", "triple barrel", "donkey"]):
            tilt = TiltType.MISTAKE
        elif any(w in lower for w in ["run bad", "running bad", "multi-session"]):
            tilt = TiltType.RUN_BAD

        if tilt == TiltType.NONE:
            return []

        # 2. Determine regulation strategy
        strategy = RegulationStrategy.NONE
        if any(w in lower for w in ["expected value", "+ev", "variance", "long term", "long run", "reappraisal"]):
            strategy = RegulationStrategy.COGNITIVE_REAPPRAISAL
        elif any(w in lower for w in ["breathe", "breathing", "slow down", "pause", "shot clock", "reset"]):
            strategy = RegulationStrategy.RESPONSE_MODULATION
        elif any(w in lower for w in ["focus on opponent", "frequencies", "ego", "attentional"]):
            strategy = RegulationStrategy.ATTENTIONAL_DEPLOYMENT
        elif any(w in lower for w in ["leave the table", "step away", "sit out"]):
            strategy = RegulationStrategy.SITUATION_SELECTION

        # 3. Extract key sentence as regulation dialogue
        sentences = re.split(r"[.!?]+", text)
        dialogue = "Variance is natural; prioritize expected value over short-term chips."
        for s in sentences:
            s_clean = s.strip()
            if any(w in s_clean.lower() for w in ["ev", "variance", "reset", "breath", "long run", "rule", "decision"]):
                if len(s_clean) > 20:
                    dialogue = s_clean
                    break

        ep_id = f"ep_{abs(hash(chunk.text[:50])) % 100000:05d}"
        episodes.append(
            AffectiveEpisode(
                episode_id=ep_id,
                source_player=source_player,
                source_medium=source_medium,
                context_game_type="No-Limit Hold'em / High Stakes",
                trigger_summary=f"Detected {tilt.value} trigger from poker transcript discussion.",
                tilt_type=tilt,
                arousal_level=0.75,
                composure_level=0.45,
                instinctive_impulse="Compulsive aggression or desperate loss-chasing",
                regulation_strategy=strategy if strategy != RegulationStrategy.NONE else RegulationStrategy.COGNITIVE_REAPPRAISAL,
                regulation_dialogue=dialogue,
                executed_action="disciplined_strategic_action",
                strategic_adjustment="Consolidate range and enforce mathematical EV equilibrium.",
            )
        )
        return episodes


class GeminiAffectiveExtractor(BaseAffectiveExtractor):
    """Structured LLM Extractor using Gemini 3.8 Flash via official google-genai SDK."""

    def __init__(self, api_key: Optional[str] = None):
        if not GEMINI_AVAILABLE:
            raise ImportError("google-genai is not installed.")
        key = api_key or os.environ.get("GEMINI_API_KEY")
        if not key:
            raise ValueError("GEMINI_API_KEY is required for GeminiAffectiveExtractor.")
        self.client = genai.Client(api_key=key)
        self.model = "gemini-3.8-flash"

    def extract_episodes(
        self, chunk: TextChunk, source_player: str = "Unknown Pro", source_medium: str = "Interview"
    ) -> List[AffectiveEpisode]:
        system_instruction = (
            "You are an expert cognitive psychologist and poker theorist. "
            "Analyze interview transcripts from professional poker players and extract structured "
            "decision episodes based on Jared Tendler's 7 Tilt Profiles (injustice, hate_losing, "
            "mistake, revenge, entitlement, desperation, run_bad) and James Gross's Emotion "
            "Regulation strategies (cognitive_reappraisal, attentional_deployment, response_modulation, "
            "situation_selection). Extract the player's trigger, internal emotional state, stated "
            "mental dialogue/regulation rule, and strategic adjustment."
        )

        prompt = (
            f"Speaker: {source_player}\n"
            f"Source: {source_medium}\n"
            f"Transcript Segment:\n\"\"\"{chunk.text}\"\"\"\n\n"
            "Extract any emotional decisions or regulation strategies discussed into structured JSON."
        )

        try:
            # Call Gemini with structured output
            response = self.client.models.generate_content(
                model=self.model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=system_instruction,
                    response_mime_type="application/json",
                ),
            )
            data = json.loads(response.text)
            episodes: List[AffectiveEpisode] = []
            items = data if isinstance(data, list) else [data]
            for idx, item in enumerate(items):
                ep_id = f"{source_player.lower().replace(' ', '_')}_{chunk.chunk_index}_{idx}"
                item["episode_id"] = ep_id
                item["source_player"] = source_player
                item["source_medium"] = source_medium
                episodes.append(AffectiveEpisode.from_dict(item))
            return episodes
        except Exception as e:
            print(f"Gemini API extraction failed, using fallback: {e}")
            fallback = HeuristicAffectiveExtractor()
            return fallback.extract_episodes(chunk, source_player, source_medium)


class UnifiedAffectiveExtractor(BaseAffectiveExtractor):
    """Auto-detects available environment and routes to Gemini or Heuristic extractor."""

    def __init__(self, api_key: Optional[str] = None):
        key = api_key or os.environ.get("GEMINI_API_KEY")
        if GEMINI_AVAILABLE and key:
            self._extractor: BaseAffectiveExtractor = GeminiAffectiveExtractor(api_key=key)
            self.mode = "gemini-3.8-flash"
        else:
            self._extractor = HeuristicAffectiveExtractor()
            self.mode = "heuristic_fallback"

    def extract_episodes(
        self, chunk: TextChunk, source_player: str = "Unknown Pro", source_medium: str = "Interview"
    ) -> List[AffectiveEpisode]:
        return self._extractor.extract_episodes(chunk, source_player, source_medium)
