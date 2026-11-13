"""Synthetic checks; no competition training or quality claims."""

import importlib.util
import unittest

import numpy as np

HAS_TORCH = importlib.util.find_spec("torch") is not None
if HAS_TORCH:
    import torch
    from avito_recsys.models.history_attention import (
        HistoryAttentionConfig, HistoryAttentionRanker, collate_history, tensorize_feed,
    )


class FakeEmbeddings:
    def lookup(self, indices):
        out = np.zeros((len(indices), 128), dtype=np.float32)
        for i, index in enumerate(indices):
            if index >= 0:
                out[i, int(index) % 128] = 1
        return out


def make_feed(history=True):
    feed = {"feed_id": 1, "item_id": [11, 12, 13], "category_id": [1, 2, 1],
            "item_id__embedding_idx": [0, 1, -1], "user_embedding": [1] + [0] * 127,
            "target": [1, 0, 0], "pos": [0, 1, 2],
            "history__item_id": [10, 11] if history else [],
            "history__category_id": [2, 1] if history else [],
            "history__event_type": [1, 2] if history else [],
            "history__event_source": [1, 1] if history else [],
            "history__item_id__embedding_idx": [1, -1] if history else []}
    for i in range(1, 6):
        feed[f"f{i}"] = [i / 10, i / 20, i / 30]
    return feed


@unittest.skipUnless(HAS_TORCH, "optional torch dependency is absent")
class HistoryAttentionTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.config = HistoryAttentionConfig(width=16, heads=2, dropout=0)
        self.model = HistoryAttentionRanker(self.config).eval()

    def batch(self, *feeds):
        return collate_history([tensorize_feed(f, FakeEmbeddings()) for f in feeds])

    def test_empty_history_is_finite_and_backward_works(self):
        batch = self.batch(make_feed(False), make_feed(True))
        logits = self.model(batch)
        self.assertTrue(torch.isfinite(logits).all())
        logits.sum().backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in self.model.parameters() if p.grad is not None))

    def test_candidates_permute_scores_without_position_leak(self):
        feed = make_feed()
        baseline = self.model(self.batch(feed)).detach()
        perm = [2, 0, 1]
        moved = dict(feed)
        for key in ["item_id", "category_id", "item_id__embedding_idx", "target", "pos", *[f"f{i}" for i in range(1, 6)]]:
            moved[key] = [feed[key][i] for i in perm]
        scores = self.model(self.batch(moved)).detach()
        torch.testing.assert_close(scores, baseline[:, perm], atol=1e-6, rtol=1e-5)

    def test_padding_history_does_not_change_other_feed(self):
        empty = make_feed(False)
        alone = self.model(self.batch(empty)).detach()
        mixed = self.model(self.batch(empty, make_feed(True))).detach()
        torch.testing.assert_close(alone[0], mixed[0], atol=1e-6, rtol=1e-5)

    def test_target_and_position_are_not_features(self):
        feed = make_feed()
        original = self.model(self.batch(feed)).detach()
        changed = {**feed, "target": [0, 1, 1], "pos": [200, 45, 299]}
        torch.testing.assert_close(original, self.model(self.batch(changed)).detach())

    def test_history_recency_order_is_encoded(self):
        feed = make_feed()
        original = self.model(self.batch(feed)).detach()
        changed = dict(feed)
        for key in [k for k in feed if k.startswith("history__")]:
            changed[key] = feed[key][::-1]
        self.assertGreater(float((original - self.model(self.batch(changed))).abs().max()), 1e-7)

    def test_misaligned_history_rejected(self):
        feed = make_feed()
        feed["history__event_type"] = [1]
        with self.assertRaises(ValueError):
            self.batch(feed)


if __name__ == "__main__":
    unittest.main()
