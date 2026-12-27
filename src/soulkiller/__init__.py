"""Soulkiller: Personal verbal engram post-training for Qwen3 & Gemma 3."""

__version__ = "0.1.0"

from soulkiller.config import SoulkillerConfig
from soulkiller.ingest.parsers import RawMessage, discover_and_load_exports
from soulkiller.ingest.windowing import build_contextual_conversations
from soulkiller.fingerprint.stylometrics import extract_stylometric_fingerprint
from soulkiller.fingerprint.epistemic import EpistemicBoundaryIndex

__all__ = [
    "SoulkillerConfig",
    "RawMessage",
    "discover_and_load_exports",
    "build_contextual_conversations",
    "extract_stylometric_fingerprint",
    "EpistemicBoundaryIndex",
]
