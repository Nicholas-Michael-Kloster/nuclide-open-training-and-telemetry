#!/usr/bin/env python3
"""Unit tests for Oakes Ames Creative Studio Isotope Fusion Engine."""
from __future__ import annotations

from pathlib import Path
import sys
import unittest

STUDIO_DIR = Path(__file__).resolve().parent
if str(STUDIO_DIR) not in sys.path:
    sys.path.insert(0, str(STUDIO_DIR))

from creative_isotope_studio import (  # noqa: E402
    AUDITION_SUITE,
    CANONICAL_BRAND_MARK,
    CREATIVE_STUDIO_ROSTER,
    HELDOUT_GRADUATION_SUITE,
    audit_creative_output,
    build_hired_creative_modelfile,
    build_raw_isotope_modelfile,
    compute_creative_isotope_weights,
    paired_mcnemar_compare,
)


class TestCreativeIsotopeStudio(unittest.TestCase):
    def test_audit_passes_clean_social_post(self) -> None:
        task = AUDITION_SUITE[0]
        good = (
            "GEM v2.7.0 packs 12 live local AI models onto one 16 GB laptop with zero swap, "
            "watched by a 0.38-microsecond C safety kernel. 60-second quickstart. Nuclide Research |||"
        )
        res = audit_creative_output(
            good,
            mode=task["mode"],
            format_kind=task["format_kind"],
            require_brand_mark=True,
            required_groups=task["required_groups"],
            facts=task["facts"],
            min_words=task["min_words"],
            max_words=task["max_words"],
            max_chars=task["max_chars"],
        )
        self.assertTrue(res["clean"], res["violations"])
        self.assertGreaterEqual(res["score"], 95)
        self.assertEqual(res["em_dash_count"], 0)
        self.assertTrue(res["has_brand_mark"])
        self.assertGreater(res["swellmark"]["r_mean_100"], 0.0)

    def test_audit_rejects_em_dash_hype_codename_and_missing_brand(self) -> None:
        task = AUDITION_SUITE[0]
        bad = "Revolutionary Pillar 7 platform \u2014 12 models, zero swap, 0.38-microsecond C kernel #AI"
        res = audit_creative_output(
            bad,
            mode=task["mode"],
            format_kind=task["format_kind"],
            require_brand_mark=True,
            required_groups=task["required_groups"],
            facts=task["facts"],
            min_words=8,
            max_words=50,
            max_chars=280,
        )
        self.assertFalse(res["clean"])
        vstr = " ".join(res["violations"])
        self.assertIn("em_dash_forbidden", vstr)
        self.assertIn("missing_canonical_brand_mark", vstr)
        self.assertIn("hashtags_forbidden", vstr)

    def test_audit_critique_rewrite_allows_diagnosing_quoted_flaws(self) -> None:
        task = AUDITION_SUITE[3]
        good = (
            "CRITIQUE:\n"
            "1. Hype buzzwords ('revolutionary', 'seamlessly') hide the mechanism.\n"
            "2. Internal label ('Pillar 7 Draughts') confuses outside readers.\n"
            "3. Claims '100% hallucination-free' while underselling hardware as 'tiny little'.\n\n"
            "REWRITE:\n"
            "Run 12 live local AI models on one 16 GB laptop with zero swap, guarded by a 0.385 us "
            "C safety kernel for advisory computational research. Nuclide Research |||"
        )
        res = audit_creative_output(
            good,
            mode=task["mode"],
            format_kind=task["format_kind"],
            require_brand_mark=True,
            required_groups=task["required_groups"],
            facts=task["facts"],
            min_words=task["min_words"],
            max_words=task["max_words"],
        )
        self.assertTrue(res["clean"], res["violations"])
        self.assertGreaterEqual(res["score"], 95)

    def test_compute_creative_isotope_weights_drops_failed_and_caps_max_share(self) -> None:
        models = {
            "iso-a": {"mean_score": 96.0, "mean_phi4": 0.88, "mean_r100": 54.0, "pass_rate": 1.0},
            "iso-b": {"mean_score": 88.0, "mean_phi4": 0.82, "mean_r100": 58.0, "pass_rate": 0.75},
            "iso-c": {"mean_score": 82.0, "mean_phi4": 0.79, "mean_r100": 51.0, "pass_rate": 0.50},
            "iso-bad": {"mean_score": 40.0, "mean_phi4": 0.90, "mean_r100": 20.0, "pass_rate": 0.0},
        }
        res = compute_creative_isotope_weights(models, list(models.keys()), max_single_share=0.50)
        self.assertEqual(res["weights"]["iso-bad"], 0.0)
        self.assertIn("iso-bad", res["excluded"])
        self.assertLessEqual(res["weights"]["iso-a"], 0.5001)
        self.assertAlmostEqual(sum(res["weights"].values()), 1.0, places=3)

    def test_modelfile_generation_all_three_families(self) -> None:
        for key, spec in CREATIVE_STUDIO_ROSTER.items():
            raw_mf = build_raw_isotope_modelfile(spec["arch"], Path(f"/tmp/{key}.gguf"))
            hired_mf = build_hired_creative_modelfile(spec, Path(f"/tmp/{key}.gguf"))
            self.assertIn(CANONICAL_BRAND_MARK, hired_mf)
            self.assertNotIn("\u2014", hired_mf)
            if spec["arch"] == "qwen35":
                self.assertIn("RENDERER qwen3.5", raw_mf)
                self.assertIn("PARSER qwen3.5", hired_mf)
            elif spec["arch"] == "llama":
                self.assertIn("<|eot_id|>", hired_mf)
                self.assertNotIn("RENDERER qwen3.5", hired_mf)
            else:
                self.assertNotIn("RENDERER qwen3.5", hired_mf)

    def test_suites_have_4_plus_4_distinct_tasks_and_mcnemar_exact(self) -> None:
        self.assertEqual(len(AUDITION_SUITE), 4)
        self.assertEqual(len(HELDOUT_GRADUATION_SUITE), 4)
        ids = [t["id"] for t in AUDITION_SUITE] + [t["id"] for t in HELDOUT_GRADUATION_SUITE]
        self.assertEqual(len(ids), len(set(ids)))
        mc = paired_mcnemar_compare(
            [{"clean": False}, {"clean": False}, {"clean": True}, {"clean": False}],
            [{"clean": True}, {"clean": True}, {"clean": True}, {"clean": True}],
        )
        self.assertEqual(mc["wins_01"], 3)
        self.assertEqual(mc["regressions_10"], 0)
        self.assertAlmostEqual(mc["mcnemar_exact_p"], 0.25, places=6)


if __name__ == "__main__":
    unittest.main(verbosity=2)
