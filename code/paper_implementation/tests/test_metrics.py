import unittest

from bcopd.metrics import exact_match_metrics, selective_evidence_lift


class MetricTests(unittest.TestCase):
    def test_exact_match_targets_are_distinct(self):
        metrics = exact_match_metrics(
            predictions=[["A", "B"], []],
            references=[["A", "C"], ["D"]],
            futures=[["B"], ["D"]],
            cutoff=8,
        )
        self.assertAlmostEqual(metrics["reference_recall"], 0.25)
        self.assertAlmostEqual(metrics["reference_precision"], 0.25)
        self.assertAlmostEqual(metrics["future_exact_hit"], 0.5)

    def test_selective_lift(self):
        metrics = selective_evidence_lift([1.0], [0.2], [0.9])
        self.assertAlmostEqual(metrics["target_response"], 0.8)
        self.assertAlmostEqual(metrics["control_response"], 0.1)
        self.assertAlmostEqual(metrics["evidence_lift"], 0.7)


if __name__ == "__main__":
    unittest.main()

