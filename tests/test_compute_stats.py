"""Test paired statistical summaries and incomplete-family behavior.

Synthetic run records exercise strict validation, exploratory partial output,
paired-inference edge cases, and available-test multiplicity correction without
rewriting the committed 24-cell analysis.
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
import compute_stats
from compute_stats import (
    benjamini_hochberg,
    collect_runs,
    paired_stats,
    validate_primary_matrix,
)
from noval_stats import (
    summarize as summarize_noval,
)


class PairedStatsTests(unittest.TestCase):
    """Verify paired inference, matrix validation, and exploratory outputs.

    Notes:
        Tests use small synthetic score vectors or temporary JSON trees; they
        never read saved research outputs.
    """

    def test_zero_variance_zero_difference(self) -> None:
        """Handle identical paired values using the zero-variance limit.

        Returns:
            ``None`` after checking mean, confidence interval, and both tests.

        Notes:
            Zero variance is expected to produce a paired null-effect p-value
            of one and an equivalence p-value of zero for this margin.
        """
        mean, ci, p, p_tost = paired_stats(np.zeros(4), 0.5)
        self.assertEqual(mean, 0.0)
        self.assertEqual(ci, (0.0, 0.0))
        self.assertEqual(p, 1.0)
        self.assertEqual(p_tost, 0.0)

    def test_zero_variance_nonzero_difference(self) -> None:
        """Recognize a constant nonzero effect inside the equivalence margin.

        Returns:
            ``None`` after checking the limiting t-test and TOST values.

        Notes:
            Every observation has the same paired difference, so no sample
            variance estimate is used in the limiting calculation.
        """
        mean, ci, p, p_tost = paired_stats(np.full(4, 0.25), 0.5)
        self.assertEqual(mean, 0.25)
        self.assertEqual(ci, (0.25, 0.25))
        self.assertEqual(p, 0.0)
        self.assertEqual(p_tost, 0.0)

    def test_zero_variance_outside_equivalence_margin(self) -> None:
        """Treat a boundary effect separately from an outside-margin effect.

        Returns:
            ``None`` after checking the TOST limit at and beyond the margin.

        Notes:
            The exact boundary has limiting probability 0.5 by the documented
            one-sided test convention.
        """
        self.assertEqual(paired_stats(np.full(4, 0.75), 0.5)[3], 1.0)
        self.assertEqual(paired_stats(np.full(4, 0.5), 0.5)[3], 0.5)

    def test_bh_preserves_order(self) -> None:
        """Return Benjamini-Hochberg estimates in their original input order.

        Returns:
            ``None`` after comparing the adjusted vector with known values.

        Notes:
            Input values are intentionally unsorted to cover rank restoration.
        """
        np.testing.assert_allclose(benjamini_hochberg([0.01, 0.04, 0.03]), [0.03, 0.04, 0.04])

    def test_bh_rejects_invalid_p_values(self) -> None:
        """Reject non-finite and out-of-range probabilities before adjustment.

        Returns:
            ``None`` after both invalid probability vectors raise ``ValueError``.

        Notes:
            The check prevents NaN from contaminating an entire adjusted family.
        """
        with self.assertRaises(ValueError):
            benjamini_hochberg([0.01, float("nan")])
        with self.assertRaises(ValueError):
            benjamini_hochberg([1.1])

    def test_stats_require_complete_prespecified_matrix(self) -> None:
        """Keep missing primary conditions fatal in the default analysis mode.

        Returns:
            ``None`` after an empty matrix raises a missing-cell error.

        Notes:
            Partial analysis requires an explicit CLI flag and remains exploratory.
        """
        with self.assertRaisesRegex(ValueError, "missing primary cells"):
            validate_primary_matrix({})

    def test_collection_rejects_duplicate_seed_records(self) -> None:
        """Reject two canonical result files for the same paired seed.

        Returns:
            ``None`` after collection detects duplicate records in a temp tree.

        Notes:
            Both files use the same embedded identity; the duplicate is caught
            before statistical aggregation.
        """
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cell = root / "cifar10" / "dinov2_vitb14" / "n4"
            cell.mkdir(parents=True)
            record = {
                "tag": "full",
                "dataset": "cifar10",
                "backbone": "dinov2_vitb14",
                "labels_per_class": 4,
                "seed": 42,
                "test_acc": 50.0,
            }
            (cell / "full_s42.json").write_text(json.dumps(record))
            # Resolve a second directory entry to the valid canonical record;
            # both paths then pass path/metadata validation before duplicate
            # seed detection, which is the behavior this test isolates.
            (cell / "alternate_s42.json").symlink_to(cell / "full_s42.json")

            with self.assertRaisesRegex(ValueError, "Duplicate primary run"):
                collect_runs(root)

    def test_no_validation_analysis_fails_on_incomplete_cells(self) -> None:
        """Reject an empty no-validation matrix against the registered cells.

        Returns:
            ``None`` after the expected condition-set validation error.

        Notes:
            The strict matrix applies to this focused replication analysis too.
        """
        with self.assertRaisesRegex(ValueError, "condition set differs"):
            summarize_noval({})

    def test_partial_primary_analysis_marks_unavailable_tests_and_family_sizes(
        self,
    ) -> None:
        """Report missing stage tests as null and adjust only available families.

        Returns:
            ``None`` after validating exploratory metadata, skipped cells, nulls,
            table markers, and observed versus expected family sizes.

        Notes:
            Synthetic cells cover a screening-only pair, a confirmatory-only
            pair, and a single-pair condition that cannot support inference.
        """
        screening_only: compute_stats.CellKey = ("cifar100", "dinov2_vitb14", 4)
        screening_and_confirmatory: compute_stats.CellKey = (
            "cifar100",
            "dino_vitb16",
            100,
        )
        one_in_each_stage: compute_stats.CellKey = ("cifar10", "clip_vitb16", 400)
        confirmatory_only: compute_stats.CellKey = ("cifar100", "clip_vitb16", 100)
        one_pair_only: compute_stats.CellKey = ("cifar100", "dinov2_vitb14", 25)
        no_pair_only: compute_stats.CellKey = ("cifar10", "dinov2_vitb14", 4)
        cells: compute_stats.RunCells = {
            screening_only: {
                "full": {42: 60.0, 123: 61.0},
                "supervised_only": {42: 59.0, 123: 60.0},
            },
            screening_and_confirmatory: {
                "full": {42: 70.0, 123: 70.5, 789: 71.0, 1011: 72.0},
                "supervised_only": {42: 69.0, 123: 69.0, 789: 70.0, 1011: 71.0},
            },
            one_in_each_stage: {
                "full": {42: 65.0, 789: 66.0},
                "supervised_only": {42: 64.0, 789: 65.0},
            },
            confirmatory_only: {
                "full": {789: 71.0, 1011: 72.0},
                "supervised_only": {789: 70.0, 1011: 71.0},
            },
            one_pair_only: {"full": {42: 50.0}, "supervised_only": {42: 49.0}},
            no_pair_only: {"full": {42: 50.0}, "supervised_only": {123: 49.0}},
        }
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "analysis"
            with (
                patch.object(compute_stats, "collect_runs", return_value=cells),
                patch.object(
                    sys,
                    "argv",
                    ["compute_stats.py", "--allow-incomplete", "--output-dir", str(output)],
                ),
            ):
                compute_stats.main()

            summary_text = (output / "stats_summary.json").read_text()
            self.assertNotIn("NaN", summary_text)
            self.assertNotIn("Infinity", summary_text)
            summary = json.loads(summary_text)
            self.assertEqual(summary["analysis_status"], "exploratory_incomplete")
            self.assertEqual(
                summary["family_sizes"],
                {
                    "screening_expected": 24,
                    "screening_observed": 2,
                    "confirmatory_expected": 5,
                    "confirmatory_observed": 2,
                },
            )
            rows = {
                (row["dataset"], row["backbone"], row["labels_per_class"]): row
                for row in summary["cells"]
            }
            self.assertNotIn(one_pair_only, rows)
            self.assertNotIn(no_pair_only, rows)
            self.assertEqual(rows[screening_only]["n_screening"], 2)
            self.assertEqual(rows[screening_only]["n_confirmatory"], 0)
            self.assertIsNotNone(rows[screening_only]["p_screening"])
            self.assertIsNone(rows[screening_only]["p_confirm"])
            self.assertIsNone(rows[screening_only]["q_confirm"])
            self.assertEqual(rows[screening_and_confirmatory]["n_screening"], 2)
            self.assertEqual(rows[screening_and_confirmatory]["n_confirmatory"], 2)
            self.assertEqual(rows[one_in_each_stage]["n_screening"], 1)
            self.assertEqual(rows[one_in_each_stage]["n_confirmatory"], 1)
            self.assertIsNone(rows[one_in_each_stage]["p_screening"])
            self.assertIsNone(rows[one_in_each_stage]["p_confirm"])
            self.assertEqual(rows[confirmatory_only]["n_screening"], 0)
            self.assertEqual(rows[confirmatory_only]["n_confirmatory"], 2)
            self.assertIsNone(rows[confirmatory_only]["p_screening"])
            self.assertIsNone(rows[confirmatory_only]["q_map"])
            expected_screen_q = benjamini_hochberg(
                [
                    float(rows[screening_only]["p_screening"]),
                    float(rows[screening_and_confirmatory]["p_screening"]),
                ]
            )
            expected_confirm_q = benjamini_hochberg(
                [
                    float(rows[screening_and_confirmatory]["p_confirm"]),
                    float(rows[confirmatory_only]["p_confirm"]),
                ]
            )
            np.testing.assert_allclose(
                [rows[screening_only]["q_map"], rows[screening_and_confirmatory]["q_map"]],
                expected_screen_q,
            )
            np.testing.assert_allclose(
                [
                    rows[screening_and_confirmatory]["q_confirm"],
                    rows[confirmatory_only]["q_confirm"],
                ],
                expected_confirm_q,
            )
            self.assertIn("N/A", (output / "stats_table.tex").read_text())

    def test_partial_primary_analysis_requires_opt_in(self) -> None:
        """Keep partial primary analysis rejected unless explicitly enabled.

        Returns:
            ``None`` after the default CLI path raises a missing-cell error.

        Notes:
            Mocked collection avoids reading or writing any saved result files.
        """
        results_root = Path(tempfile.gettempdir()) / "synthetic-results-root"
        with (
            patch.object(compute_stats, "collect_runs", return_value={}) as collect,
            patch.object(sys, "argv", ["compute_stats.py", "--results-root", str(results_root)]),
            self.assertRaisesRegex(ValueError, "missing primary cells"),
        ):
            compute_stats.main()
        collect.assert_called_once_with(results_root.resolve())


if __name__ == "__main__":
    unittest.main()
