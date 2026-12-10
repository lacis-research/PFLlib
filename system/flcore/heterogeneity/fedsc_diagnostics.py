"""Collect data for the FedSC paper plots without changing training RNG."""

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset


def sampled_batches(client, train, limit):
    source = client.load_train_data() if train else client.load_test_data()
    rng = torch.Generator().manual_seed(client.id)
    indices = torch.randperm(len(source.dataset), generator=rng)[:limit]
    return DataLoader(Subset(source.dataset, indices.tolist()), batch_size=client.batch_size,
                      generator=rng)


@torch.no_grad()
def save_embeddings(server, path, limit):
    model = server.global_model.eval()
    device = next(model.parameters()).device
    features, labels = [], []
    total = sum(client.test_samples for client in server.clients)
    for client in server.clients:
        count = round(limit * client.test_samples / max(total, 1))
        for x, y in sampled_batches(client, False, count):
            inputs = [x[0].to(device), *x[1:]] if isinstance(x, list) else x.to(device)
            _, embedding = model.forward_with_features(inputs)
            features.append(embedding.cpu().numpy())
            labels.append(y.numpy())
    if features:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, features=np.concatenate(features), labels=np.concatenate(labels))


@torch.no_grad()
def save_landscape(server, path, points, limit, before_round):
    """Evaluate a plane through the post-round global model and two local models."""
    if len(server.uploaded_models) < 2:
        return
    model = server.global_model.eval()
    origin = dict(model.named_parameters())
    local_models = server.uploaded_models[:2]
    directions = [
        {name: param.detach() - origin[name] for name, param in local.named_parameters()}
        for local in local_models
    ]
    flat = [torch.cat([tensor.flatten() for tensor in delta.values()]) for delta in directions]
    basis = torch.stack(flat, dim=1)
    markers = np.eye(2)
    if torch.linalg.matrix_rank(basis) < 2:
        # With exactly two uploads, the merged model lies on their connecting line.
        directions[1] = {name: before_round[name] - param for name, param in origin.items()}
        second = torch.cat([tensor.flatten() for tensor in directions[1].values()])
        basis = torch.stack([flat[0], second], dim=1)
        if torch.linalg.matrix_rank(basis) < 2:
            return
        markers = torch.linalg.lstsq(basis, torch.stack(flat, dim=1)).solution.T.cpu().numpy()
    clients = {client.id: client for client in server.selected_clients}
    local_ids = server.uploaded_ids[:2]
    local_batches = [
        [(clients[cid]._to_device(x), y.to(server.device))
         for x, y in sampled_batches(clients[cid], True, limit)]
        for cid in local_ids
    ]
    # Use a proportional sample from all training partitions for the global loss.
    total = sum(client.train_samples for client in server.clients)
    global_batches = [
        (client._to_device(x), y.to(server.device))
        for client in server.clients
        for x, y in sampled_batches(client, True, round(limit * client.train_samples / total))
    ]
    groups = [*local_batches, global_batches]
    if any(not batches for batches in groups):
        return
    extent = max(1., float(np.abs(markers).max()))
    grid = np.linspace(-1.25 * extent, 1.25 * extent, points)
    losses = np.empty((len(groups), points, points))
    for row, beta in enumerate(grid.tolist()):
        for col, alpha in enumerate(grid.tolist()):
            params = {
                name: value + alpha * directions[0][name] + beta * directions[1][name]
                for name, value in origin.items()
            }
            for index, batches in enumerate(groups):
                loss = sum(F.cross_entropy(torch.func.functional_call(model, params, (x,)),
                                           y, reduction='sum') for x, y in batches)
                losses[index, row, col] = loss.item() / sum(len(y) for _, y in batches)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, grid=grid, losses=losses, client_ids=local_ids, markers=markers)
