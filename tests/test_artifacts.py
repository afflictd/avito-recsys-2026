"""Submission export must preserve exact keys and reject invalid saved scores."""

from pathlib import Path
import tempfile
import unittest

import polars as pl

from avito_recsys.artifacts import write_submission


class SubmissionArtifactTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.output = self.root / "nested" / "submission.parquet"
        # Deliberately reorder candidate keys: row-order joining would give wrong scores.
        self.template = pl.DataFrame({
            "feed_id": pl.Series([10, 10, 20], dtype=pl.Int32),
            "item_id": pl.Series([101, 102, 201], dtype=pl.Int32),
            "score": pl.Series([0.0, 0.0, 0.0], dtype=pl.Float32),
        })
        self.predictions = pl.DataFrame({
            "feed_id": [20, 10, 10],
            "item_id": [201, 102, 101],
            "score": [0.75, -0.5, 2.0],
        })

    def assert_rejected(self, predictions=None, template=None):
        with self.assertRaises((ValueError, pl.exceptions.PolarsError)):
            write_submission(
                self.predictions if predictions is None else predictions,
                self.template if template is None else template,
                self.output,
            )
        self.assertFalse(self.output.exists(), "Rejected submission must not be written")

    def test_aligns_by_template_keys_and_exports_required_dtypes(self):
        report = write_submission(self.predictions, self.template, self.output)
        saved = pl.read_parquet(self.output)
        self.assertEqual(saved.schema, {"feed_id": pl.Int32, "item_id": pl.Int32, "score": pl.Float32})
        self.assertEqual(saved.sort("feed_id", "item_id").to_dicts(), [
            {"feed_id": 10, "item_id": 101, "score": 2.0},
            {"feed_id": 10, "item_id": 102, "score": -0.5},
            {"feed_id": 20, "item_id": 201, "score": 0.75},
        ])
        self.assertEqual(report["rows"], 3)
        self.assertEqual(Path(report["path"]), self.output)

    def test_reads_template_from_parquet_path(self):
        path = self.root / "template.parquet"
        self.template.write_parquet(path)
        write_submission(self.predictions, str(path), self.output)
        self.assertEqual(pl.read_parquet(self.output).height, 3)

    def test_missing_key_rejected(self):
        self.assert_rejected(predictions=self.predictions.head(2))

    def test_extra_key_rejected(self):
        extra = pl.DataFrame({"feed_id": [30], "item_id": [301], "score": [1.0]})
        self.assert_rejected(predictions=pl.concat([self.predictions, extra]))

    def test_equal_count_wrong_key_rejected(self):
        wrong = self.predictions.with_columns(
            pl.when(pl.col("item_id") == 201).then(999).otherwise(pl.col("item_id")).alias("item_id")
        )
        self.assert_rejected(predictions=wrong)

    def test_duplicate_prediction_key_rejected(self):
        duplicate = pl.concat([self.predictions.head(2), self.predictions.head(1)])
        self.assert_rejected(predictions=duplicate)

    def test_duplicate_template_key_rejected(self):
        duplicate = pl.concat([self.template.head(2), self.template.head(1)])
        self.assert_rejected(template=duplicate)

    def test_null_template_key_rejected(self):
        template = self.template.with_columns(
            pl.when(pl.col("item_id") == 201).then(None).otherwise(pl.col("item_id")).alias("item_id")
        )
        self.assert_rejected(template=template)

    def test_float_template_key_rejected(self):
        self.assert_rejected(template=self.template.with_columns(pl.col("feed_id").cast(pl.Float64)))

    def test_scores_that_overflow_float32_rejected_after_conversion(self):
        # Every value is finite in Float64 but cannot be persisted as a finite Float32.
        for value in (1e100, -1e100):
            with self.subTest(value=value):
                self.assert_rejected(predictions=self.predictions.with_columns(pl.lit(value).alias("score")))

    def test_nonfinite_input_score_rejected(self):
        for value in (float("nan"), float("inf"), -float("inf")):
            with self.subTest(value=value):
                self.assert_rejected(predictions=self.predictions.with_columns(pl.lit(value).alias("score")))

    def test_integer_keys_outside_int32_rejected(self):
        huge = 2**40
        predictions = self.predictions.with_columns((pl.col("feed_id") + huge).alias("feed_id"))
        template = self.template.with_columns((pl.col("feed_id").cast(pl.Int64) + huge).alias("feed_id"))
        self.assert_rejected(predictions=predictions, template=template)

    def test_existing_file_is_never_overwritten(self):
        self.output.parent.mkdir(parents=True)
        original = b"existing artifact must remain byte-for-byte unchanged"
        self.output.write_bytes(original)
        with self.assertRaises(FileExistsError):
            write_submission(self.predictions, self.template, self.output)
        self.assertEqual(self.output.read_bytes(), original)


if __name__ == "__main__":
    unittest.main()
