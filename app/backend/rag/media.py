"""Source-link and thumbnail helpers (shared by legacy /search, hybrid search and /ask)."""

from __future__ import annotations

import re
from typing import Optional

from .text import format_timestamp

_YOUTUBE_ID_RE = re.compile(r"(?:youtube\.com/watch\?v=|youtu\.be/)([A-Za-z0-9_-]+)")


def pretty_time(seconds: float) -> str:
    """Legacy '1m 5s' format that existing clients and tests expect."""
    seconds = max(0, int(seconds))
    return f"{seconds // 60}m {seconds % 60}s"


def source_link(source: str, seconds: float) -> str:
    """Deep link into the source video at `seconds`."""
    seconds = max(0, int(seconds))
    if "twitch.tv" in source:
        return f"{source}?t={seconds}s"
    if "youtube.com" in source or "youtu.be" in source:
        separator = "&" if "?" in source else "?"
        return f"{source}{separator}t={seconds}s"
    return source


def thumbnail_url(source: str) -> Optional[str]:
    """Deterministic YouTube thumbnail; None for sources without a public thumbnail."""
    if "youtube.com" in source or "youtu.be" in source:
        match = _YOUTUBE_ID_RE.search(source)
        if match:
            return f"https://img.youtube.com/vi/{match.group(1)}/hqdefault.jpg"
    return None


__all__ = ["format_timestamp", "pretty_time", "source_link", "thumbnail_url"]
