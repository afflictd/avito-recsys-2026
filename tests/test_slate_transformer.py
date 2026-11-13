"""Model invariants on synthetic tensors; no real training is launched."""

import importlib.util
import unittest
from unittest.mock import patch

import numpy as np

from avito_recsys.models import slate_transformer as slate

HAS_TORCH = importlib.util.find_spec("torch") is not None


class OptionalDependencyTests(unittest.TestCase):
    def test_missing_torch_produces_actionable_error(self):
        with patch.object(slate, "torch", None):
            with self.assertRaisesRegex(ImportError, "optional torch"):
                slate._require_torch()

    def test_normalization_preserves_zero_vectors(self):
        actual = slate._normalize(np.array([[3, 4], [0, 0]], dtype=np.float32))
        np.testing.assert_allclose(actual, [[0.6, 0.8], [0, 0]], atol=1e-7)

    def test_data_parallel_uses_the_configured_primary(self):
        self.assertEqual(slate._parallel_device_ids(1, 2), [1, 0])
        self.assertEqual(slate._parallel_device_ids(2, 4), [2, 0, 1, 3])
        self.assertEqual(slate._parallel_device_ids(0, 2), [0, 1])
        with self.assertRaisesRegex(ValueError, "visible device range"):
            slate._parallel_device_ids(2, 2)
        with self.assertRaisesRegex(ValueError, "at least two"):
            slate._parallel_device_ids(0, 1)

    def test_signed_category_codes_are_known_except_zero(self):
        self.assertEqual(slate._category_mapping([-128, -1, 0, 127, -1]), {
            -128: 1, -1: 2, 127: 3,
        })


@unittest.skipUnless(HAS_TORCH, "Optional torch dependency is unavailable")
class SlateTransformerTests(unittest.TestCase):
    def setUp(self):
        import torch

        self.torch = torch
        torch.manual_seed(42)
        self.model = slate.SlateTransformer(3, width=16, layers=1, heads=4, dropout=0.0).eval()
        self.features = torch.randn(2, 5, 134)
        self.categories = torch.tensor([[1, 2, 3, 1, 2], [2, 1, 3, 0, 0]])
        self.users = torch.randn(2, 128)
        self.padding = torch.tensor([[False] * 5, [False, False, False, True, True]])

    def test_candidate_permutation_equivariance(self):
        torch = self.torch
        permutation = torch.tensor([2, 4, 0, 3, 1])
        with torch.inference_mode():
            before = self.model(self.features, self.categories, self.users, self.padding)
            after = self.model(
                self.features[:, permutation], self.categories[:, permutation],
                self.users, self.padding[:, permutation],
            )
        torch.testing.assert_close(after, before[:, permutation], atol=1e-5, rtol=1e-5)

    def test_padding_cannot_change_real_candidate_scores(self):
        torch = self.torch
        changed = self.features.clone()
        changed[self.padding] = torch.randn_like(changed[self.padding]) * 1000
        categories = self.categories.clone()
        categories[self.padding] = 3
        with torch.inference_mode():
            before = self.model(self.features, self.categories, self.users, self.padding)
            after = self.model(changed, categories, self.users, self.padding)
        torch.testing.assert_close(after[~self.padding], before[~self.padding], atol=1e-5, rtol=1e-5)

    def test_unknown_category_embedding_is_zero(self):
        torch = self.torch
        torch.testing.assert_close(self.model.category(torch.tensor([0])), torch.zeros(1, 8))

    def test_invalid_attention_width_rejected(self):
        with self.assertRaisesRegex(ValueError, "divisible"):
            slate.SlateTransformer(3, width=17, heads=4)

    def test_collation_keeps_keys_and_excludes_padding(self):
        torch = self.torch
        feeds = [
            {
                "features": self.features[0, :2], "categories": self.categories[0, :2],
                "user": self.users[0], "target": torch.tensor([1.0, 0.0]),
                "feed_id": 7, "item_id": np.array([70, 71]),
            },
            {
                "features": self.features[1, :3], "categories": self.categories[1, :3],
                "user": self.users[1], "target": torch.tensor([0.0, 1.0, 1.0]),
                "feed_id": 8, "item_id": np.array([80, 81, 82]),
            },
        ]
        result = slate.collate_feeds(feeds)
        self.assertEqual(result["features"].shape, (2, 3, 134))
        self.assertEqual(result["feed_ids"], [7, 8])
        torch.testing.assert_close(result["padding"], torch.tensor([[False, False, True], [False] * 3]))
        torch.testing.assert_close(result["targets"][~result["padding"]], torch.tensor([1., 0., 0., 1., 1.]))
        self.assertEqual(result["item_ids"][1].tolist(), [80, 81, 82])
        feeds[1]["target"] = None
        with self.assertRaisesRegex(ValueError, "mix labeled"):
            slate.collate_feeds(feeds)


@unittest.skipUnless(HAS_TORCH, "Optional torch dependency is unavailable")
class CategoryTransferTests(unittest.TestCase):
    def test_validation_never_relearns_category_vocabulary(self):
        try:
            import avito_recsys.data as data
        except ImportError:
            self.skipTest("Shared I/O is not yet available")

        class FakeEmbeddings:
            def __init__(self, data_root, split):
                self.split = split

            def lookup(self, indices):
                return np.zeros((len(indices), 128), dtype=np.float32)

        def fake_feed(category):
            return {
                "feed_id": 1, "item_id": [5, 6], "category_id": category,
                "item_id__embedding_idx": [0, -1], "user_embedding": [0] * 128,
                **{f"f{i}": [0.2, 0.3] for i in range(1, 6)},
                "target": [1, 0],
            }

        def fake_feeds(data_root, split, max_feeds=None):
            yield fake_feed([1, 0] if split == "train" else [1, 9])

        with patch.object(data, "EmbeddingStore", FakeEmbeddings), patch.object(data, "iter_feeds", fake_feeds):
            training = slate.SlateDataset("unused", "train")
            validation = slate.SlateDataset("unused", "val", training.category_mapping)
            self.assertEqual(training.category_mapping, {1: 1})
            self.assertEqual(validation[0]["categories"].tolist(), [1, 0])
            self.assertEqual(validation.embeddings.split, "val")
            self.assertEqual(validation[0]["features"][:, -1].tolist(), [0., 1.])


if __name__ == "__main__":
    unittest.main()
