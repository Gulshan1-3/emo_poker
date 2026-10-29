"""CLI Pipeline Runner for Ingesting Transcripts and Extracting Affective Episodes.

Usage:
    python3 experiments/run_extraction_pipeline.py --sample
    python3 experiments/run_extraction_pipeline.py --input-file data/raw_transcripts/galfond_downswings.txt
    python3 experiments/run_extraction_pipeline.py --youtube-url "https://www.youtube.com/watch?v=EXAMPLE" --player "Phil Galfond"
"""

import argparse
import sys
from pathlib import Path
from typing import List

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from emo_poker.extractor.chunker import TranscriptChunker
from emo_poker.extractor.llm_extractor import UnifiedAffectiveExtractor
from emo_poker.extractor.ontology import AffectiveEpisode, TiltType
from emo_poker.extractor.transcript_scraper import TranscriptScraper
from emo_poker.extractor.vector_store import AffectiveEpisodeStore


def parse_metadata_from_text(text: str) -> tuple[str, str, str]:
    """Extract optional SPEAKER, SOURCE, and TOPIC headers from text."""
    import re
    speaker = "Pro Player"
    source = "Interview / Podcast"

    speaker_match = re.search(r"^SPEAKER:\s*([^\n]+)", text, flags=re.MULTILINE)
    if speaker_match:
        speaker = speaker_match.group(1).strip()
        text = text.replace(speaker_match.group(0), "")

    source_match = re.search(r"^SOURCE:\s*([^\n]+)", text, flags=re.MULTILINE)
    if source_match:
        source = source_match.group(1).strip()
        text = text.replace(source_match.group(0), "")

    topic_match = re.search(r"^TOPIC:\s*([^\n]+)", text, flags=re.MULTILINE)
    if topic_match:
        text = text.replace(topic_match.group(0), "")

    return speaker, source, text.strip()


def process_transcript_text(
    raw_text: str,
    player: str,
    medium: str,
    extractor: UnifiedAffectiveExtractor,
    chunker: TranscriptChunker,
    min_relevance: float = 0.25,
) -> List[AffectiveEpisode]:
    """Chunk, filter, and extract decision episodes from raw text."""
    chunks = chunker.chunk_text(raw_text)
    high_signal = chunker.filter_high_signal_chunks(chunks, min_relevance_score=min_relevance)

    print(f"  • Total text chunks: {len(chunks)} | High-signal affective chunks: {len(high_signal)}")

    extracted_episodes: List[AffectiveEpisode] = []
    for chunk in high_signal:
        print(f"    - Processing Chunk {chunk.chunk_index} (Relevance: {chunk.relevance_score:.2f}, Keywords: {chunk.matched_keywords[:4]})...")
        episodes = extractor.extract_episodes(chunk, source_player=player, source_medium=medium)
        extracted_episodes.extend(episodes)

    return extracted_episodes


def main() -> None:
    parser = argparse.ArgumentParser(description="EmoPoker Automated Interview Extraction Pipeline")
    parser.add_argument("--input-file", type=str, help="Path to transcript file (.txt, .json, .vtt)")
    parser.add_argument("--youtube-url", type=str, help="YouTube video URL or Video ID")
    parser.add_argument("--player", type=str, default="", help="Player / Speaker name")
    parser.add_argument("--medium", type=str, default="", help="Interview / Podcast medium name")
    parser.add_argument("--min-relevance", type=float, default=0.25, help="Min affective relevance score")
    parser.add_argument("--sample", action="store_true", help="Run ingestion on all sample transcripts in data/raw_transcripts/")
    parser.add_argument("--dry-run", action="store_true", help="Do not persist new episodes to database")

    args = parser.parse_args()

    print("=" * 85)
    print("  EMO-POKER AUTOMATED TRANSCRIPT INGESTION PIPELINE (STAGE 1)")
    print("=" * 85)

    extractor = UnifiedAffectiveExtractor()
    print(f"• Active Extractor Engine: [{extractor.mode}]")

    chunker = TranscriptChunker(chunk_size_words=350, overlap_words=60)
    store = AffectiveEpisodeStore()
    initial_count = len(store.episodes)
    print(f"• Initial Master Store Episodes: {initial_count}")

    transcripts_to_process = []

    if args.sample:
        raw_dir = PROJECT_ROOT / "data" / "raw_transcripts"
        for f in raw_dir.glob("*.txt"):
            transcripts_to_process.append((f, "", ""))
    elif args.input_file:
        transcripts_to_process.append((Path(args.input_file), args.player, args.medium))
    elif args.youtube_url:
        print(f"\n[Scraping YouTube: {args.youtube_url}]")
        text = TranscriptScraper.fetch_from_youtube(args.youtube_url)
        transcripts_to_process.append((text, args.player or "YouTube Pro", args.medium or "YouTube Video"))
    else:
        print("Please specify --input-file, --youtube-url, or --sample. Use --help for usage.")
        return

    all_new_episodes: List[AffectiveEpisode] = []

    for item, player_arg, medium_arg in transcripts_to_process:
        if isinstance(item, Path):
            print(f"\n[Processing File: {item.name}]")
            raw = TranscriptScraper.load_from_file(item)
            detected_player, detected_medium, cleaned_text = parse_metadata_from_text(raw)
            speaker = player_arg or detected_player
            medium = medium_arg or detected_medium
            text = cleaned_text
        else:
            text = item
            speaker = player_arg
            medium = medium_arg

        episodes = process_transcript_text(
            raw_text=text,
            player=speaker,
            medium=medium,
            extractor=extractor,
            chunker=chunker,
            min_relevance=args.min_relevance,
        )
        all_new_episodes.extend(episodes)

    print(f"\n• Total Candidates Extracted: {len(all_new_episodes)}")

    if not args.dry_run:
        added = store.add_episodes(all_new_episodes, auto_save=True)
        print(f"• Added {added} unique new episodes to master store (Total now: {len(store.episodes)})")
    else:
        print("• Dry run enabled: master store not updated.")

    # Display Extracted Highlights
    print("\n" + "=" * 95)
    print(f"{'Speaker':<18} | {'Tilt Profile':<14} | {'Regulation Strategy':<22} | {'Regulation Dialogue'}")
    print("-" * 95)
    for ep in all_new_episodes:
        dialogue_snippet = (ep.regulation_dialogue[:45] + "...") if len(ep.regulation_dialogue) > 48 else ep.regulation_dialogue
        print(f"{ep.source_player:<18} | {ep.tilt_type.value:<14} | {ep.regulation_strategy.value:<22} | {dialogue_snippet}")
    print("=" * 95)

    # Demonstrate Retrieval Search
    print("\n[Semantic Retrieval Demonstration]")
    sample_queries = [
        (TiltType.INJUSTICE, "river bad beat two-outer tournament"),
        (TiltType.DESPERATION, "down 900k chasing losses deep stack"),
    ]
    for tilt_t, ctx in sample_queries:
        print(f"\nQuery: TiltType={tilt_t.value.upper()} | Context: '{ctx}'")
        best = store.get_best_dialogue_for_tilt(tilt_t, context=ctx)
        print(f"  ↳ Retrieved: {best}")

    print("\n✓ Pipeline execution complete.")


if __name__ == "__main__":
    main()
