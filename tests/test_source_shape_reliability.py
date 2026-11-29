"""CPU-only unit tests for the source-only shape reliability gate.

Run from repo root:
    python -m unittest discover -s tests -p 'test_source_shape_reliability.py' -v
"""
import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "model" / "Meta_Models"))

from source_shape_reliability import (
    SharedTrafficPatternValueBank,
    build_source_reliability_mass,
    extract_shape_query,
    normalized_source_error,
)


def make_histories():
    t = torch.linspace(-1, 1, 12)
    curves = torch.stack([
        t, -t, torch.sin(t * 5),
        torch.where(t < 0, torch.tensor(-1.), torch.tensor(1.)),
        t + .05 * torch.sin(t * 8),
        -t + .05 * torch.sin(t * 8),
    ])
    return curves.view(6, 1, 12, 1)


class ShapeReliabilityTests(unittest.TestCase):
    def test_query_is_scale_and_offset_invariant(self):
        x = make_histories()
        q = extract_shape_query(x)
        q2 = extract_shape_query(3 * x + 70)
        self.assertEqual(q.shape, (6, 12))
        self.assertTrue(torch.allclose(q, q2, atol=1e-4))
        self.assertTrue(torch.isfinite(q).all())

    def test_resampling_and_source_error(self):
        h = make_histories()[:, :, ::2, :]
        self.assertEqual(extract_shape_query(h).shape, (6, 12))
        p = torch.ones(2, 3, 6)
        y = torch.zeros_like(p)
        e = normalized_source_error(p, y, std=2.0)
        self.assertEqual(e.shape, (6, 3))
        self.assertTrue(torch.allclose(e, torch.full_like(e, .5)))

    def test_source_only_key_value_and_identity_mass(self):
        torch.manual_seed(1)
        bank = SharedTrafficPatternValueBank(patterns=4)
        queries = extract_shape_query(make_histories())
        bank.observe(queries, max_per_city=6)
        meta = bank.fit()
        self.assertTrue(meta["source_only"])
        self.assertEqual(bank.centers.shape, (4, 12))
        a = bank.attention(queries)
        self.assertEqual(a.shape, (6, 4))
        self.assertTrue(torch.allclose(a.sum(-1), torch.ones(6), atol=1e-6))
        self.assertTrue(torch.all((a > 0).sum(-1) <= 4))
        alpha = torch.tensor([.10, .15, .20, .20, .15, .20])
        errors = torch.stack([torch.linspace(.1, 2.0, 6)] * 3, -1)
        zero_alpha, zero_diag, feedback = build_source_reliability_mass(
            alpha, queries, errors, "sourceA", bank, mass_strength=0.0
        )
        self.assertTrue(torch.allclose(alpha, zero_alpha, atol=1e-7))
        self.assertTrue(zero_diag["source_only"])
        self.assertFalse(zero_diag["pair_cost_modified"])
        self.assertEqual(feedback["q_num"].shape, (3, 4))
        record = bank.update_values([feedback], momentum=0.08)
        self.assertIn("sourceA", record["value_cities"])
        updated, diag, _ = build_source_reliability_mass(
            alpha, queries, errors, "sourceA", bank, mass_strength=0.7
        )
        self.assertAlmostEqual(float(updated.sum()), 1.0, places=6)
        self.assertTrue((updated >= 0).all())
        self.assertGreaterEqual(diag["alpha_l1_shift"], 0.0)
        self.assertEqual(bank.state_dict()["centers"].shape, (4, 12))

    def test_pattern_risk_contrast_and_uniform_identity(self):
        # Existing source-only bank; no new training component.
        bank = SharedTrafficPatternValueBank(patterns=4, topk=1)
        queries = extract_shape_query(make_histories())
        bank.observe(queries)
        bank.fit()
        centers = bank.centers.clone()
        shape = (3, 4)
        bank.city_values["flat"] = {
            "mean": torch.full(shape, .20),
            "var": torch.zeros(shape),
            "support": torch.full(shape, 100.),
        }
        flat, _ = bank.reliability(centers, "flat")
        confidence = 100. / (100. + bank.confidence_count)
        old_score = bank.prior * (1. - confidence) + confidence * torch.exp(
            torch.tensor(-.20 / bank.risk_temperature)
        )
        self.assertTrue(torch.allclose(flat, torch.full_like(flat, old_score), atol=1e-6))

        pattern_errors = torch.tensor([.10, .15, .35, .45])
        bank.city_values["varied"] = {
            "mean": pattern_errors.repeat(3, 1),
            "var": torch.zeros(shape),
            "support": torch.full(shape, 100.),
        }
        reliability, _ = bank.reliability(centers, "varied")
        self.assertGreater(float(reliability[0]), float(reliability[3]))
        # Verify that the adjusted Value readout differentiates patterns
        # more sharply than the original fixed-temperature exp(-error).
        original = bank.prior * (1. - confidence) + confidence * torch.exp(-pattern_errors)
        self.assertGreater(
            float(reliability.max() - reliability.min()),
            float(original.max() - original.min()),
        )
        self.assertTrue(torch.isfinite(reliability).all())

    def test_city_values_remain_separate(self):
        bank = SharedTrafficPatternValueBank(patterns=4)
        queries = extract_shape_query(make_histories())
        bank.observe(queries)
        bank.fit()
        shape = (3, 4)
        bank.city_values["accurate"] = {
            "mean": torch.full(shape, 0.1),
            "var": torch.full(shape, .01),
            "support": torch.full(shape, 100.0),
        }
        bank.city_values["inaccurate"] = {
            "mean": torch.full(shape, 3.0),
            "var": torch.full(shape, .01),
            "support": torch.full(shape, 100.0),
        }
        good, _ = bank.reliability(queries, "accurate")
        bad, _ = bank.reliability(queries, "inaccurate")
        self.assertTrue(torch.all(good > bad))
        self.assertTrue(torch.all(good <= 1))
        self.assertTrue(torch.all(bad >= 0))


if __name__ == "__main__":
    unittest.main()
