"""In-Memory Affective Episode Store and Semantic Retrieval Index."""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from emo_poker.extractor.ontology import AffectiveEpisode, RegulationStrategy, TiltType


class AffectiveEpisodeStore:
    """Stores, deduplicates, and retrieves professional emotion regulation episodes."""

    def __init__(self, jsonl_path: Optional[str] = None):
        if jsonl_path is None:
            base_dir = Path(__file__).resolve().parent.parent.parent
            jsonl_path = str(base_dir / "data" / "affective_episodes.jsonl")
        self.jsonl_path = Path(jsonl_path)
        self.episodes: List[AffectiveEpisode] = []
        if self.jsonl_path.exists():
            self.load()

    def load(self) -> int:
        """Load episodes from master JSONL file."""
        self.episodes = []
        with open(self.jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        self.episodes.append(AffectiveEpisode.from_dict(json.loads(line)))
                    except Exception as e:
                        pass
        return len(self.episodes)

    def save(self) -> None:
        """Save all episodes back to the JSONL file."""
        self.jsonl_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.jsonl_path, "w", encoding="utf-8") as f:
            for ep in self.episodes:
                f.write(json.dumps(ep.to_dict()) + "\n")

    def add_episodes(self, new_episodes: List[AffectiveEpisode], auto_save: bool = True) -> int:
        """Add new episodes with deduplication based on regulation dialogue."""
        existing_dialogues = {ep.regulation_dialogue.strip().lower() for ep in self.episodes}
        added = 0
        for ep in new_episodes:
            cleaned = ep.regulation_dialogue.strip().lower()
            if cleaned and cleaned not in existing_dialogues:
                self.episodes.append(ep)
                existing_dialogues.add(cleaned)
                added += 1
        if auto_save and added > 0:
            self.save()
        return added

    def retrieve(
        self,
        tilt_type: Optional[TiltType] = None,
        strategy: Optional[RegulationStrategy] = None,
        query_context: str = "",
        top_k: int = 3,
    ) -> List[Tuple[AffectiveEpisode, float]]:
        """Retrieve most contextually relevant regulation episodes ranked by similarity score."""
        if not self.episodes:
            return []

        candidates = self.episodes
        if tilt_type and tilt_type != TiltType.NONE:
            candidates = [ep for ep in candidates if ep.tilt_type == tilt_type] or candidates

        if strategy and strategy != RegulationStrategy.NONE:
            candidates = [ep for ep in candidates if ep.regulation_strategy == strategy] or candidates

        query_tokens = set(query_context.lower().split()) if query_context else set()

        scored: List[Tuple[AffectiveEpisode, float]] = []
        for ep in candidates:
            score = 1.0
            if query_tokens:
                ep_text = f"{ep.trigger_summary} {ep.regulation_dialogue} {ep.strategic_adjustment}".lower()
                ep_tokens = set(ep_text.split())
                intersection = len(query_tokens & ep_tokens)
                jaccard = intersection / max(1, len(query_tokens | ep_tokens))
                score += jaccard * 2.0

            scored.append((ep, score))

        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]

    def get_best_dialogue_for_tilt(self, tilt_type: TiltType, context: str = "") -> str:
        """Convenience method for agents to retrieve a quick mental self-talk rule."""
        results = self.retrieve(tilt_type=tilt_type, query_context=context, top_k=1)
        if results:
            ep, _ = results[0]
            return f"[{ep.source_player} Rule]: {ep.regulation_dialogue}"
        return "[Pro Rule]: Variance is natural; focus on long-run Expected Value."
