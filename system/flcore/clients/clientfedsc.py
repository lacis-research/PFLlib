"""Local FedSC optimization and class prototype extraction."""

from dataclasses import dataclass
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import transforms

from flcore.clients.clientbase import Client
from flcore.heterogeneity.fedsc import paper_losses
from utils.data_utils import read_client_data


def cifar_augmentation(dataset):
    if dataset.lower().startswith('cifar'):
        return transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
        ])
    return None


@dataclass
class FedSCUpload:
    client_id: int
    counts: dict[int, int]
    prototypes: dict[int, torch.Tensor]


class clientFedSC(Client):
    def __init__(self, args, id, train_samples, test_samples, **kwargs):
        super().__init__(args, id, train_samples, test_samples, **kwargs)
        self.temperature = args.fedsc_temperature
        self.cpdr_weight = args.fedsc_cpdr_weight
        self.use_semantics = not args.fedsc_no_semantics
        self.optimizer = torch.optim.SGD(
            self.model.parameters(), lr=self.learning_rate, momentum=args.fedsc_momentum,
            weight_decay=args.fedsc_weight_decay,
        )
        self.augmentation = cifar_augmentation(self.dataset)

    def set_parameters(self, model):
        self.model.load_state_dict(model.state_dict())

    def load_train_data(self, batch_size=None):
        data = read_client_data(self.dataset, self.id, is_train=True, few_shot=self.few_shot)
        return DataLoader(data, batch_size or self.batch_size, shuffle=True)

    def _to_device(self, x):
        if isinstance(x, list):
            return [x[0].to(self.device), *x[1:]]
        return x.to(self.device)

    @torch.no_grad()
    def _mean_distances(self, loader, prototypes):
        # Estimate Eq. 13 on the full local partition at the start of each epoch.
        self.model.eval()
        sums = prototypes.new_zeros(len(prototypes))
        samples = 0
        for x, y in loader:
            _, features = self.model.forward_with_features(self._to_device(x))
            sums += torch.cdist(features, prototypes, compute_mode='donot_use_mm_for_euclid_dist').sum(dim=0)
            samples += len(y)
        return sums / samples

    @torch.no_grad()
    def _extract_prototypes(self, loader):
        self.model.eval()
        sums, counts = {}, {}
        for x, y in loader:
            _, features = self.model.forward_with_features(self._to_device(x))
            y = y.to(self.device)
            for label in y.unique().tolist():
                values = features[y == label]
                sums[label] = sums.get(label, 0) + values.sum(dim=0)
                counts[label] = counts.get(label, 0) + len(values)
        prototypes = {label: (value / counts[label]).cpu() for label, value in sums.items()}
        return FedSCUpload(self.id, counts, prototypes)

    def train(self, reference):
        start = time.perf_counter()
        loader = self.load_train_data()
        full_partition = DataLoader(
            loader.dataset, batch_size=self.batch_size, shuffle=False, generator=torch.Generator(),
        )
        self.optimizer.state.clear()
        relations, prototypes = reference
        if relations:
            relational = torch.cat(list(relations.values())).to(self.device)
            prototype_labels = torch.tensor(
                [label for label, vectors in relations.items() for _ in vectors], device=self.device,
            )
            consistent = relational.new_zeros(self.num_classes, relational.shape[1])
            for label, vector in prototypes.items():
                consistent[label] = vector.to(self.device)

        epochs = self.local_epochs
        if self.train_slow:
            epochs = np.random.randint(1, max(2, epochs // 2))

        batch_norms = [m for m in self.model.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
        for _ in range(epochs):
            if relations:
                distances = self._mean_distances(full_partition, relational)
            self.model.train()
            for x, y in loader:
                x = self._to_device(x)
                y = y.to(self.device)
                if self.augmentation is not None and x.shape[-2:] == (32, 32):
                    x = self.augmentation(x)

                # A singleton tail can reach a 1x1 feature map in some backbones.
                if len(y) == 1:
                    for layer in batch_norms:
                        layer.eval()
                logits, features = self.model.forward_with_features(x)
                if len(y) == 1:
                    for layer in batch_norms:
                        layer.train()

                loss = self.loss(logits, y)
                if relations:
                    cpdr, rpcl = paper_losses(
                        features, y, relational, prototype_labels, consistent, distances, self.temperature,
                    )
                    if self.cpdr_weight:
                        loss = loss + self.cpdr_weight * cpdr
                    loss = loss + rpcl

                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()

        upload = self._extract_prototypes(full_partition) if self.use_semantics else None
        self.train_time_cost['num_rounds'] += 1
        self.train_time_cost['total_cost'] += time.perf_counter() - start
        return upload
