"""Central configuration for CasePing."""

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env")

BNS_EFFECTIVE_DATE = date(2024, 7, 1)
SPECIFIC_RELIEF_AMENDMENT_DATE = date(2018, 10, 1)
CONSUMER_PROTECTION_EFFECTIVE_DATE = date(2020, 7, 20)

# Canonical Act identifiers and default law_type
STATUTE_REGISTRY: dict[str, dict[str, str]] = {
    "BNS": {"law_type": "criminal", "title": "Bharatiya Nyaya Sanhita, 2023"},
    "IPC": {"law_type": "criminal", "title": "Indian Penal Code, 1860"},
    "CONTRACT_1872": {"law_type": "civil", "title": "Indian Contract Act, 1872"},
    "SPECIFIC_RELIEF_1963": {"law_type": "civil", "title": "Specific Relief Act, 1963"},
    "CONSUMER_2019": {"law_type": "civil", "title": "Consumer Protection Act, 2019"},
    "TPA_1882": {"law_type": "civil", "title": "Transfer of Property Act, 1882"},
    "HMA_1955": {"law_type": "civil", "title": "Hindu Marriage Act, 1955"},
    "SMA_1954": {"law_type": "civil", "title": "Special Marriage Act, 1954"},
    "SYNTHETIC": {"law_type": "criminal", "title": "Synthetic Test Code"},
}


def _env_bool(name: str, default: bool) -> bool:
    val = os.getenv(name)
    if val is None or val == "":
        return default
    return val.strip().lower() in {"1", "true", "yes", "on"}


def _env_float(name: str, default: float | None) -> float | None:
    val = os.getenv(name)
    if val is None or val.strip() == "":
        return default
    return float(val)


@dataclass
class Settings:
    """Runtime settings with defaults matching the CasePing project plan."""

    project_root: Path = PROJECT_ROOT
    data_dir: Path = PROJECT_ROOT / "data"
    processed_dir: Path = PROJECT_ROOT / "data" / "processed"
    sqlite_path: Path = PROJECT_ROOT / "data" / "processed" / "caseping.db"
    chroma_dir: Path = PROJECT_ROOT / "data" / "processed" / "chroma"
    mapping_dir: Path = PROJECT_ROOT / "data" / "raw" / "mapping"

    # API keys & LLM providers
    gemini_api_key: str = os.getenv("GEMINI_API_KEY", "")
    groq_api_key: str = os.getenv("GROQ_API_KEY", "")
    llm_provider: str = os.getenv("LLM_PROVIDER", "gemini")
    gemini_model: str = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
    gemini_thinking_level: str = os.getenv("GEMINI_THINKING_LEVEL", "LOW")
    groq_model: str = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")

    # Embedding & reranker models
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "Qwen/Qwen3-Embedding-0.6B")
    reranker_model: str = os.getenv("RERANKER_MODEL", "BAAI/bge-reranker-v2-m3")
    use_reranker: bool = _env_bool("USE_RERANKER", True)

    # Retrieval & tuning knobs (tuned on Stage 4 sweep: k=30, cap=12, global=12 -> 1.000 recall)
    top_k_per_search: int = int(os.getenv("TOP_K_PER_SEARCH", "30"))
    bm25_weight: float = float(os.getenv("BM25_WEIGHT", "0.5"))
    embedding_weight: float = float(os.getenv("EMBEDDING_WEIGHT", "0.5"))
    candidates_per_fact_to_llm: int = int(os.getenv("CANDIDATES_PER_FACT_TO_LLM", "12"))
    reranker_cutoff: float | None = _env_float("RERANKER_CUTOFF", None)
    global_fallback_k: int = int(os.getenv("GLOBAL_FALLBACK_K", "12"))
    max_chunk_chars: int = int(os.getenv("MAX_CHUNK_CHARS", "1800"))

    # Ablation switches
    enable_category_routing: bool = _env_bool("ENABLE_CATEGORY_ROUTING", True)
    enable_ingredient_check: bool = _env_bool("ENABLE_INGREDIENT_CHECK", True)
