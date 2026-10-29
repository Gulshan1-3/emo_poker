"""Interview parser and dataset loader for poker affective episodes."""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from emo_poker.extractor.ontology import AffectiveEpisode, RegulationStrategy, TiltType


class InterviewDatasetLoader:
    """Loads, validates, and provides queries over interview-derived affective episodes."""

    def __init__(self, dataset_path: Optional[str] = None):
        if dataset_path is None:
            # Default to data/affective_episodes.jsonl
            base_dir = Path(__file__).resolve().parent.parent.parent
            dataset_path = str(base_dir / "data" / "affective_episodes.jsonl")
        self.dataset_path = Path(dataset_path)
        self.episodes: List[AffectiveEpisode] = []
        if self.dataset_path.exists():
            self.load()

    def load(self) -> List[AffectiveEpisode]:
        """Load episodes from JSONL file."""
        self.episodes = []
        with open(self.dataset_path, "r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    data = json.loads(line)
                    self.episodes.append(AffectiveEpisode.from_dict(data))
                except Exception as e:
                    print(f"Warning: Failed to parse line {line_no}: {e}")
        return self.episodes

    def get_by_tilt_type(self, tilt_type: TiltType) -> List[AffectiveEpisode]:
        """Filter episodes matching a specific Tendler tilt profile."""
        return [ep for ep in self.episodes if ep.tilt_type == tilt_type]

    def get_regulation_rules(self) -> Dict[TiltType, List[Dict[str, str]]]:
        """Compile an actionable rulebook of self-talk and tactical modifications by tilt type."""
        rulebook: Dict[TiltType, List[Dict[str, str]]] = {}
        for ep in self.episodes:
            if ep.tilt_type not in rulebook:
                rulebook[ep.tilt_type] = []
            rulebook[ep.tilt_type].append(
                {
                    "source": f"{ep.source_player} ({ep.source_medium})",
                    "strategy": ep.regulation_strategy.value,
                    "dialogue": ep.regulation_dialogue,
                    "adjustment": ep.strategic_adjustment,
                }
            )
        return rulebook

    def summary(self) -> Dict[str, Any]:
        """Compute statistical breakdown of the dataset."""
        tilt_counts: Dict[str, int] = {}
        reg_counts: Dict[str, int] = {}
        total_arousal = 0.0
        total_composure = 0.0

        for ep in self.episodes:
            tilt_counts[ep.tilt_type.value] = tilt_counts.get(ep.tilt_type.value, 0) + 1
            reg_counts[ep.regulation_strategy.value] = (
                reg_counts.get(ep.regulation_strategy.value, 0) + 1
            )
            total_arousal += ep.arousal_level
            total_composure += ep.composure_level

        n = len(self.episodes) or 1
        return {
            "total_episodes": len(self.episodes),
            "tilt_type_distribution": tilt_counts,
            "regulation_strategy_distribution": reg_counts,
            "mean_arousal": round(total_arousal / n, 3),
            "mean_composure": round(total_composure / n, 3),
        }
