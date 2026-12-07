"""ytqa: ask questions about a YouTube video and get answers with timestamped citations.

Runs fully locally by default: no API key is needed.
"""

from .pipeline import VideoQA

__all__ = ["VideoQA"]
__version__ = "2.0.0"
