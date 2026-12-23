"""Tests for DSA optimizations (inverted BM25, JSON persistence, Aho-Corasick, store cache) and hardened Flask API."""

from __future__ import annotations

import json
import os
import re
import sys
import tempfile
import time
import unittest
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import Settings
from src.models import LawChunk, LawSection
from src.pipeline import _CUE_MATCHER
from src.storage.bm25_index import BM25Index
from src.storage.sqlite_store import SQLiteLawStore
from src.web.app import create_app


class _CountingMockLLM:
    def __init__(self) -> None:
        self.calls = 0

    def generate_json(self, system_prompt: str, user_prompt: str) -> dict[str, Any]:
        self.calls += 1
        if "legal intake assistant" in system_prompt:
            return {
                "summary": "Accused stole gold jewellery at night.",
                "people": ["Rohan"],
                "dates": ["2024-09-10"],
                "places": ["Delhi"],
                "relief_sought": ["FIR"],
                "law_domains": ["criminal"],
                "offence_date_start": "2024-09-10",
                "offence_date_end": None,
                "date_unclear": False,
                "facts": [
                    {
                        "fact_id": "F1",
                        "description": "Stole gold jewellery without consent",
                        "quote": "stole gold jewellery without consent",
                        "fact_domain": "criminal",
                        "predicted_categories": ["theft_extortion_robbery"],
                    }
                ],
            }
        return {
            "evaluations": [
                {
                    "section": "303",
                    "relevant_subsection": "303(1)",
                    "status": "applies",
                    "supporting_quote": "stole gold jewellery without consent",
                    "reason": "Theft ingredients met.",
                    "ingredients": [
                        {"ingredient": "dishonest taking", "status": "met", "evidence": "F1"}
                    ],
                }
            ]
        }


class TestDSAAndWebHardening(unittest.TestCase):
    def test_bm25_inverted_index_bitmask_and_json_roundtrip(self) -> None:
        chunks = [
            LawChunk(
                chunk_id="BNS_303_0",
                act="BNS",
                law_type="criminal",
                parent_section="303",
                subsection_label="full",
                title="Theft",
                text="Whoever intending to take dishonestly any movable property commits theft",
                categories=["theft_extortion_robbery"],
                related=["309"],
            ),
            LawChunk(
                chunk_id="BNS_115_0",
                act="BNS",
                law_type="criminal",
                parent_section="115",
                subsection_label="full",
                title="Hurt",
                text="Whoever causes bodily pain disease or infirmity causes hurt",
                categories=["hurt_assault"],
                related=[],
            ),
        ]
        idx = BM25Index(chunks)
        with tempfile.TemporaryDirectory() as tmp:
            json_path = Path(tmp) / "bm25_bns.json"
            idx.save(json_path)
            loaded = BM25Index.load(json_path)

        hits = loaded.search("movable property theft", top_k=2, categories={"theft_extortion_robbery"})
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0][0].parent_section, "303")
        empty = loaded.search("movable property theft", top_k=2, categories={"hurt_assault"})
        self.assertEqual(empty, [])

    def test_sqlite_store_cache_hits_and_invalidates_on_upsert(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = SQLiteLawStore(Path(tmp) / "cache.db", preload=True)
            sec1 = LawSection(
                act="BNS",
                law_type="criminal",
                section="303",
                title="Old Title",
                text="Old text",
            )
            store.upsert_sections([sec1])
            self.assertEqual(store.get_section("BNS", "303").title, "Old Title")

            sec2 = LawSection(
                act="BNS",
                law_type="criminal",
                section="303",
                title="New Title",
                text="New text",
            )
            store.upsert_sections([sec2])
            self.assertEqual(store.get_section("BNS", "303").title, "New Title")

    def test_aho_corasick_matches_overlapping_cues(self) -> None:
        text = "two men threatened the owner and beat him after stealing jewellery"
        cues = _CUE_MATCHER.find_all(text)
        self.assertIn("two men", cues)
        self.assertIn("threat", cues)
        self.assertIn("threaten", cues)
        self.assertIn("threatened", cues)
        self.assertIn("beat", cues)
        self.assertIn("jewellery", cues)

    def test_web_app_csrf_healthz_async_lru_cache_and_rate_limit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            proc = root / "data" / "processed"
            store = SQLiteLawStore(proc / "caseping.db")
            store.upsert_sections(
                [
                    LawSection(
                        act="BNS",
                        law_type="criminal",
                        section="303",
                        title="Theft",
                        text="Whoever commits theft moves movable property without consent.",
                        categories=["theft_extortion_robbery"],
                    )
                ]
            )
            BM25Index(
                [
                    LawChunk(
                        chunk_id="BNS_303_0",
                        act="BNS",
                        law_type="criminal",
                        parent_section="303",
                        subsection_label="full",
                        title="Theft",
                        text="Whoever commits theft moves movable property without consent.",
                        categories=["theft_extortion_robbery"],
                    )
                ]
            ).save(proc / "bm25_bns.json")

            mock_llm = _CountingMockLLM()
            settings = Settings(
                project_root=root,
                data_dir=root / "data",
                processed_dir=proc,
                sqlite_path=proc / "caseping.db",
                chroma_dir=proc / "chroma",
            )
            old_pm = os.environ.get("CASEPING_RATE_LIMIT_PER_MIN")
            os.environ["CASEPING_RATE_LIMIT_PER_MIN"] = "3"
            try:
                app = create_app(settings=settings, llm_clients={"gemini": mock_llm, "groq": mock_llm})
                client = app.test_client()

                # 1. Healthz works
                hz = client.get("/healthz")
                self.assertEqual(hz.status_code, 200)
                self.assertEqual(hz.get_json()["status"], "ok")

                # 2. Missing CSRF is rejected
                no_csrf = client.post("/api/analyze", data={"case_text": "test"})
                self.assertEqual(no_csrf.status_code, 403)

                # Extract CSRF token from GET /
                html = client.get("/").get_data(as_text=True)
                m = re.search(r'id="csrf_token"\s+value="([^"]+)"', html)
                self.assertIsNotNone(m)
                csrf = m.group(1)

                # 3. Async submit + poll
                sub1 = client.post(
                    "/api/analyze",
                    data={
                        "csrf_token": csrf,
                        "case_id": "test_01",
                        "provider": "gemini",
                        "case_text": "On 10 September 2024, Rohan stole gold jewellery without consent.",
                    },
                )
                self.assertEqual(sub1.status_code, 202)
                job_id = sub1.get_json()["job_id"]

                done_payload = None
                last_poll = None
                for _ in range(100):
                    poll = client.get(f"/api/jobs/{job_id}").get_json()
                    last_poll = poll
                    self.assertNotEqual(poll.get("status"), "error", f"Job errored: {poll}")
                    if poll.get("status") == "done":
                        done_payload = poll
                        break
                    time.sleep(0.05)
                self.assertIsNotNone(done_payload, f"Timed out polling: {last_poll}")
                self.assertFalse(done_payload["cached"])
                calls_after_first = mock_llm.calls
                self.assertGreater(calls_after_first, 0)

                # Verify isolated UUID PDF file exists inside outputs/web and downloads safely
                pdf_name = done_payload["pdf_filename"]
                self.assertTrue((root / "outputs" / "web" / pdf_name).is_file())
                with client.get(f"/download/{pdf_name}") as dl:
                    self.assertEqual(dl.status_code, 200)
                    _ = dl.data

                # 4. Identical submission hits LRU cache (0 additional LLM calls!)
                sub2 = client.post(
                    "/api/analyze",
                    data={
                        "csrf_token": csrf,
                        "case_id": "test_01",
                        "provider": "gemini",
                        "case_text": "On 10 September 2024, Rohan stole gold jewellery without consent.",
                    },
                )
                self.assertEqual(sub2.status_code, 200)
                self.assertTrue(sub2.get_json()["cached"])
                self.assertEqual(mock_llm.calls, calls_after_first)

                # 5. Rate limit triggers on 4th submission within a minute
                sub3 = client.post(
                    "/api/analyze",
                    data={"csrf_token": csrf, "case_text": "different case 1"},
                )
                fourth = client.post(
                    "/api/analyze",
                    data={"csrf_token": csrf, "case_text": "different case 2"},
                )
                self.assertEqual(fourth.status_code, 429)
                if sub3.status_code == 202:
                    app.extensions["caseping_executor"].shutdown(wait=True)
            finally:
                if old_pm is None:
                    os.environ.pop("CASEPING_RATE_LIMIT_PER_MIN", None)
                else:
                    os.environ["CASEPING_RATE_LIMIT_PER_MIN"] = old_pm


if __name__ == "__main__":
    unittest.main()
