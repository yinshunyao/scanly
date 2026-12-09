#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""confidence_when：有过长报出时抬高残胶门限。"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

PREDICT_DIR = Path(__file__).resolve().parents[1] / "predict"
if str(PREDICT_DIR) not in sys.path:
    sys.path.insert(0, str(PREDICT_DIR))

from scheme import (  # noqa: E402
    effective_confidence,
    judge_box,
    reported_names_from_dets,
)


SCHEME = {
    "scheme_name": "test",
    "mm_per_px": 0.03,
    "channels": {"ng": False, "label": False, "discharge": False},
    "defects": [
        {"name": "Longer", "cn_name": "过长", "enable": True, "confidence": 0.39},
        {
            "name": "GlueResidue",
            "cn_name": "残胶",
            "enable": True,
            "confidence": 0.48,
            "confidence_when": [{"when_name": "Longer", "confidence": 0.75}],
        },
    ],
}


class ConfidenceWhenTest(unittest.TestCase):
    def test_reported_and_boost(self):
        dets = [
            {"name": "Longer", "score": 0.50},
            {"name": "GlueResidue", "score": 0.60},
        ]
        reported = reported_names_from_dets(dets, SCHEME)
        self.assertIn("Longer", reported)
        self.assertAlmostEqual(
            effective_confidence("GlueResidue", SCHEME, reported), 0.75
        )
        self.assertAlmostEqual(
            effective_confidence("GlueResidue", SCHEME, set()), 0.48
        )

    def test_judge_drops_mid_residue_when_longer_present(self):
        reported = {"Longer"}
        th = effective_confidence("GlueResidue", SCHEME, reported)
        kept = judge_box(
            name="GlueResidue",
            score=0.60,
            left=0,
            top=0,
            right=10,
            bottom=10,
            scheme=SCHEME,
            mm_per_px=0.03,
            laminating=False,
            confidence_override=th,
        )
        self.assertIsNone(kept)
        high = judge_box(
            name="GlueResidue",
            score=0.80,
            left=0,
            top=0,
            right=10,
            bottom=10,
            scheme=SCHEME,
            mm_per_px=0.03,
            laminating=False,
            confidence_override=th,
        )
        self.assertIsNotNone(high)

    def test_no_longer_keeps_base_thr(self):
        th = effective_confidence("GlueResidue", SCHEME, set())
        mid = judge_box(
            name="GlueResidue",
            score=0.60,
            left=0,
            top=0,
            right=10,
            bottom=10,
            scheme=SCHEME,
            mm_per_px=0.03,
            laminating=False,
            confidence_override=th,
        )
        self.assertIsNotNone(mid)


if __name__ == "__main__":
    unittest.main()
