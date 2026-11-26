"""Semantic collaboration from FedSC, Sections 3.3–4.2."""

import math

import torch
from torch.nn import functional as F


@torch.no_grad()
def build_prototypes(uploads, num_classes, neighbors=2):
    """Return relational and consistent prototypes for the participating clients."""
    sizes = [sum(upload.counts.values()) for upload in uploads]
    total = sum(sizes)
    discrepancies = [
        math.sqrt(0.5 * sum(
            (upload.counts.get(label, 0) / size - 1 / num_classes) ** 2
            for label in range(num_classes)
        ))
        for upload, size in zip(uploads, sizes)
    ]
    discrepancy_total = sum(discrepancies)
    scores = torch.tensor([
        size / total - (distance / discrepancy_total if discrepancy_total else 0)
        for size, distance in zip(sizes, discrepancies)
    ], dtype=torch.float64)
    weights = scores.sigmoid()
    weights /= weights.sum()

    relations, consistent = {}, {}
    for label in range(num_classes):
        members = [i for i, upload in enumerate(uploads) if label in upload.prototypes]
        if not members:
            continue
        local = torch.stack([uploads[i].prototypes[label] for i in members])
        center = F.normalize(local.mean(dim=0), dim=0)
        cosine = F.normalize(local, dim=1) @ center
        distance = (cosine[:, None] - cosine[None, :]).abs()
        distance.fill_diagonal_(float('inf'))
        count = min(neighbors, len(members) - 1)
        closest = distance.argsort(dim=1, stable=True)[:, :count]
        relational = (local + local[closest].sum(dim=1)) / (count + 1)

        relations[label] = relational
        client_weights = weights[members].to(relational)
        consistent[label] = (client_weights[:, None] * relational).sum(dim=0)
    return relations, consistent


def paper_losses(features, labels, relational, prototype_labels, consistent, distances, temperature):
    """Multi-positive RPCL and squared Euclidean CPDR, averaged per sample."""
    positives = labels[:, None] == prototype_labels[None, :]
    valid = positives.any(dim=1)
    if not valid.any():
        zero = features.sum() * 0
        return zero, zero

    features_valid = features[valid]
    cpdr = (features_valid - consistent[labels[valid]]).square().sum() / len(features)
    logits = F.normalize(features_valid, dim=1) @ F.normalize(relational, dim=1).T
    logits = logits / (temperature * distances.clamp_min(1e-8))
    positive_logits = logits.masked_fill(~positives[valid], -torch.inf)
    rpcl = (logits.logsumexp(dim=1) - positive_logits.logsumexp(dim=1)).sum() / len(features)
    return cpdr, rpcl
