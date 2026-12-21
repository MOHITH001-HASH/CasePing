"""Replaceable statute loader interface (supports BNS, IPC, synthetic, or UK/US laws)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

from src.models import LawSection


class StatuteLoader(ABC):
    """Abstract base class for statute loaders so the corpus can be swapped cleanly."""

    act: str

    @abstractmethod
    def load(self, source_path: Path) -> list[LawSection]:
        """Load and normalize statute sections from a file or directory."""
