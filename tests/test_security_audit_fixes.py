"""Regression tests for security audit fixes in BioEvidence-LLM-4bit-QLoRA."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from src.data.pmc_loader import PMCLoader
from src.evaluation.evaluator import compute_evidence_grounding_score
from src.preprocessing.leakage import split_records_by_pmid
from src.dataset.schema import BiomedicalRecord, Provenance, TaskTaxonomy


class TestBioEvidenceSecurityFixes(unittest.TestCase):
    def test_pmc_loader_rejects_path_traversal(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            loader = PMCLoader(raw_dir=Path(td) / "raw", interim_dir=Path(td) / "interim")
            for bad in ["PMC../../etc/passwd", "../1234", "PMCabc", "1234/../../x", ""]:
                with self.assertRaises(ValueError):
                    loader.fetch_bioc_json(bad)

    def test_grounding_score_empty_and_full_quote(self) -> None:
        self.assertEqual(compute_evidence_grounding_score([], "Some abstract text."), 0.0)
        ctx = "Patients receiving treatment showed statistically significant survival benefit (p=0.01)."
        self.assertEqual(
            compute_evidence_grounding_score(
                ["Patients receiving treatment showed statistically significant survival benefit (p=0.01)."],
                ctx,
            ),
            1.0,
        )
        # Altered trailing statistic after char 40 must NOT count as grounded
        self.assertEqual(
            compute_evidence_grounding_score(
                ["Patients receiving treatment showed statistically significant survival benefit (p=0.99)."],
                ctx,
            ),
            0.0,
        )

    def test_leakage_groups_by_doc_id_when_pmid_missing(self) -> None:
        recs = [
            BiomedicalRecord(
                id=f"mq_{i}",
                source="medquad",
                source_id=f"src_{i}",
                pmid=None,
                pmcid=None,
                task=TaskTaxonomy.EVIDENCE_QA,
                domain="clinical",
                context="context",
                question=f"q{i}",
                answer="a",
                provenance=Provenance(
                    retrieval_date="2026-10-01",
                    source_url="https://example.com",
                    license_type="CC0",
                    additional_metadata={"doc_id": "nih_doc_42"},
                ),
            )
            for i in range(6)
        ]
        train, eval_set, _stats = split_records_by_pmid(recs, train_ratio=0.5, random_seed=42)
        # All 6 records share doc_id=nih_doc_42, so they must stay together in one split
        self.assertTrue((len(train) == 6 and len(eval_set) == 0) or (len(train) == 0 and len(eval_set) == 6))

    def test_no_trust_remote_code_and_no_dom_token(self) -> None:
        root = Path(__file__).resolve().parent.parent
        self.assertIn("trust_remote_code: false", (root / "configs" / "model.yaml").read_text(encoding="utf-8"))
        gen_src = (root / "src" / "inference" / "generator.py").read_text(encoding="utf-8")
        self.assertNotIn("trust_remote_code=True", gen_src)
        train_src = (root / "src" / "training" / "train.py").read_text(encoding="utf-8")
        self.assertNotIn("trust_remote_code=True", train_src)
        app_src = (root / "app" / "app.py").read_text(encoding="utf-8")
        self.assertNotIn('"--token"', app_src)
        self.assertNotIn("value=default_token", app_src)


if __name__ == "__main__":
    unittest.main()
