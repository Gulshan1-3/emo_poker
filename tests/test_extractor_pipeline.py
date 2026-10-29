"""Unit tests for Stage 1 extraction pipeline components."""

import tempfile
import unittest
from pathlib import Path

from emo_poker.extractor.chunker import TextChunk, TranscriptChunker
from emo_poker.extractor.llm_extractor import HeuristicAffectiveExtractor, UnifiedAffectiveExtractor
from emo_poker.extractor.ontology import AffectiveEpisode, RegulationStrategy, TiltType
from emo_poker.extractor.transcript_scraper import TranscriptScraper
from emo_poker.extractor.vector_store import AffectiveEpisodeStore


class TestTranscriptScraper(unittest.TestCase):
    def test_youtube_video_id_parsing(self):
        url1 = "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
        self.assertEqual(TranscriptScraper.extract_youtube_video_id(url1), "dQw4w9WgXcQ")

        url2 = "https://youtu.be/dQw4w9WgXcQ?t=42"
        self.assertEqual(TranscriptScraper.extract_youtube_video_id(url2), "dQw4w9WgXcQ")

        raw_id = "dQw4w9WgXcQ"
        self.assertEqual(TranscriptScraper.extract_youtube_video_id(raw_id), "dQw4w9WgXcQ")

    def test_clean_transcript_text(self):
        raw = "Hello [Music] world (laughter)    multiple   spaces.\n\nNew line."
        cleaned = TranscriptScraper.clean_transcript_text(raw)
        self.assertEqual(cleaned, "Hello world multiple spaces.\n\nNew line.")

    def test_load_from_file(self):
        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
            f.write("Poker interview sample text [Music] with bad beats.")
            tmp_path = f.name
        try:
            text = TranscriptScraper.load_from_file(tmp_path)
            self.assertIn("bad beats", text)
            self.assertNotIn("[Music]", text)
        finally:
            Path(tmp_path).unlink(missing_ok=True)


class TestChunker(unittest.TestCase):
    def test_chunking_and_relevance(self):
        chunker = TranscriptChunker(chunk_size_words=20, overlap_words=5)
        text = (
            "I experienced a terrible bad beat on the river. I went on tilt and felt immense frustration, "
            "but then I remembered to breathe and focus on expected value and variance over the long run."
        )
        chunks = chunker.chunk_text(text)
        self.assertGreater(len(chunks), 0)
        self.assertGreater(chunks[0].relevance_score, 0.4)
        self.assertIn("bad beat", chunks[0].matched_keywords)
        self.assertIn("tilt", chunks[0].matched_keywords)


class TestExtractorsAndStore(unittest.TestCase):
    def test_heuristic_extractor(self):
        extractor = HeuristicAffectiveExtractor()
        chunk = TextChunk(
            chunk_index=0,
            text="After a huge bad beat on the river, injustice tilt took over. I took a deep breath to reset and slow down before touching my chips.",
            word_count=24,
            relevance_score=0.7,
            matched_keywords=["bad beat", "tilt", "breathe"],
        )
        episodes = extractor.extract_episodes(chunk, source_player="Phil", source_medium="Podcast")
        self.assertEqual(len(episodes), 1)
        self.assertEqual(episodes[0].tilt_type, TiltType.INJUSTICE)
        self.assertEqual(episodes[0].regulation_strategy, RegulationStrategy.RESPONSE_MODULATION)

    def test_vector_store_add_and_retrieve(self):
        with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False) as f:
            tmp_store_path = f.name
        try:
            store = AffectiveEpisodeStore(jsonl_path=tmp_store_path)
            self.assertEqual(len(store.episodes), 0)

            ep = AffectiveEpisode(
                episode_id="test_01",
                source_player="Galfond",
                source_medium="Podcast",
                context_game_type="Cash",
                trigger_summary="Down 900k",
                tilt_type=TiltType.DESPERATION,
                arousal_level=0.8,
                composure_level=0.3,
                instinctive_impulse="Chase",
                regulation_strategy=RegulationStrategy.COGNITIVE_REAPPRAISAL,
                regulation_dialogue="Focus on EV not chips.",
                executed_action="Pause",
                strategic_adjustment="Tighten",
            )
            added = store.add_episodes([ep])
            self.assertEqual(added, 1)

            # Deduplication check: adding identical dialogue shouldn't duplicate
            added_again = store.add_episodes([ep])
            self.assertEqual(added_again, 0)

            # Retrieval check
            retrieved = store.retrieve(tilt_type=TiltType.DESPERATION, query_context="chasing chips")
            self.assertEqual(len(retrieved), 1)
            self.assertEqual(retrieved[0][0].source_player, "Galfond")
        finally:
            Path(tmp_store_path).unlink(missing_ok=True)


if __name__ == "__main__":
    unittest.main()
