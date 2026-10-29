"""Transcript scraper and loader for YouTube interviews and local transcript files."""

import json
import re
from pathlib import Path
from typing import List, Optional, Union

try:
    from youtube_transcript_api import YouTubeTranscriptApi
    YOUTUBE_API_AVAILABLE = True
except ImportError:
    YOUTUBE_API_AVAILABLE = False


class TranscriptScraper:
    """Acquires, cleans, and standardizes transcripts from YouTube or local files."""

    @staticmethod
    def extract_youtube_video_id(url_or_id: str) -> str:
        """Extract YouTube video ID from various URL formats or raw ID."""
        url_or_id = url_or_id.strip()
        patterns = [
            r"(?:v=|\/)([0-9A-Za-z_-]{11}).*",
            r"^([0-9A-Za-z_-]{11})$",
        ]
        for pattern in patterns:
            match = re.search(pattern, url_or_id)
            if match:
                return match.group(1)
        return url_or_id

    @classmethod
    def fetch_from_youtube(
        cls, video_url_or_id: str, languages: Optional[List[str]] = None
    ) -> str:
        """Fetch transcript from YouTube using youtube-transcript-api."""
        if not YOUTUBE_API_AVAILABLE:
            raise ImportError(
                "youtube-transcript-api is not installed. Install it via: pip install youtube-transcript-api"
            )

        video_id = cls.extract_youtube_video_id(video_url_or_id)
        langs = languages or ["en", "en-US", "en-GB"]

        try:
            transcript_list = YouTubeTranscriptApi.get_transcript(video_id, languages=langs)
            full_text = " ".join(item["text"] for item in transcript_list)
            return cls.clean_transcript_text(full_text)
        except Exception as e:
            raise RuntimeError(f"Failed to fetch YouTube transcript for video {video_id}: {e}")

    @classmethod
    def load_from_file(cls, file_path: Union[str, Path]) -> str:
        """Load transcript text from a local file (.txt, .json, .vtt, .srt)."""
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"Transcript file not found: {path}")

        suffix = path.suffix.lower()
        if suffix == ".json":
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, list):
                # Check for array of snippet dicts
                if data and isinstance(data[0], dict) and "text" in data[0]:
                    text = " ".join(item["text"] for item in data)
                else:
                    text = " ".join(str(item) for item in data)
            elif isinstance(data, dict):
                text = data.get("transcript") or data.get("text") or str(data)
            else:
                text = str(data)
            return cls.clean_transcript_text(text)

        elif suffix in (".vtt", ".srt"):
            with open(path, "r", encoding="utf-8") as f:
                raw = f.read()
            # Strip timestamps and index lines
            cleaned = re.sub(r"\d{2}:\d{2}:\d{2}[\.,]\d{3}\s*-->\s*\d{2}:\d{2}:\d{2}[\.,]\d{3}", "", raw)
            cleaned = re.sub(r"^\d+\s*$", "", cleaned, flags=re.MULTILINE)
            cleaned = re.sub(r"WEBVTT", "", cleaned)
            return cls.clean_transcript_text(cleaned)

        else:
            with open(path, "r", encoding="utf-8") as f:
                text = f.read()
            return cls.clean_transcript_text(text)

    @staticmethod
    def clean_transcript_text(text: str) -> str:
        """Strip audio noise markers, bracketed sound tags, and excess horizontal whitespace."""
        # Remove tags like [Music], [Applause], [Laughter], (cheering), etc.
        text = re.sub(r"\[[\w\s]+\]", " ", text)
        text = re.sub(r"\([\w\s]+\)", " ", text)
        # Collapse multiple horizontal spaces/tabs
        text = re.sub(r"[ \t]+", " ", text)
        # Collapse excessive newlines
        text = re.sub(r"\n\s*\n+", "\n\n", text)
        return text.strip()
