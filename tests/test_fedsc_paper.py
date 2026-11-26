"""Regression tests for the standalone FedSC paper formulation."""

import sys
from pathlib import Path
from types import SimpleNamespace
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'system'))
from flcore.heterogeneity.fedsc import build_prototypes, paper_losses


class FedSCPaperTests(unittest.TestCase):
    def test_relational_prototypes_average_angular_neighbors(self):
        vectors = torch.tensor([[1., 0.], [2., 0.], [0., 3.]])
        uploads = [
            SimpleNamespace(counts={0: 3}, prototypes={0: vector})
            for vector in vectors
        ]

        relations, _ = build_prototypes(uploads, num_classes=2, neighbors=1)

        torch.testing.assert_close(relations[0], torch.tensor([[1.5, 0.], [1.5, 0.], [.5, 1.5]]))

    def test_consistent_prototype_uses_weight_of_actual_contributor(self):
        first = SimpleNamespace(counts={0: 2}, prototypes={0: torch.tensor([2.])})
        second = SimpleNamespace(counts={1: 6}, prototypes={1: torch.tensor([3.])})

        relations, consistent = build_prototypes([first, second], num_classes=2)

        scores = torch.tensor([2 / 8 - .5, 6 / 8 - .5]).sigmoid()
        torch.testing.assert_close(relations[1], torch.tensor([[3.]]))
        torch.testing.assert_close(consistent[1], 3 * scores[1:2] / scores.sum())

    def test_losses_use_multiple_positives_and_per_prototype_distance(self):
        features = torch.tensor([[1., 0.], [0., 1.]], requires_grad=True)
        labels = torch.tensor([0, 1])
        relations = torch.tensor([[1., 0.], [0., 1.], [-1., 0.]])
        prototype_labels = torch.tensor([0, 0, 1])
        consistent = torch.tensor([[0., 1.], [1., 0.]])
        distances = torch.tensor([1., 2., 4.])

        cpdr, rpcl = paper_losses(features, labels, relations, prototype_labels, consistent, distances, .5)

        logits = torch.tensor([[2., 0., -.5], [0., 1., 0.]])
        positive_logits = torch.stack([logits[0, :2].logsumexp(dim=0), logits[1, 2]])
        torch.testing.assert_close(rpcl, (logits.logsumexp(dim=1) - positive_logits).mean())
        torch.testing.assert_close(cpdr, torch.tensor(2.))
        (cpdr + rpcl).backward()
        self.assertTrue(torch.isfinite(features.grad).all())


if __name__ == '__main__':
    unittest.main()
