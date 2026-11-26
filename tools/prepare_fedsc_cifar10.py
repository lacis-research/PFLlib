"""Build the FedSC NID1 partition from the cached official CIFAR-10 splits."""

import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
from torchvision.datasets import CIFAR10

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dataset.utils import dataset_utils


def write_split(directory, dataset, groups):
    directory.mkdir()
    mean = np.array([125.3, 123., 113.9], dtype=np.float32).reshape(1, 3, 1, 1)
    std = np.array([63., 62.1, 66.7], dtype=np.float32).reshape(1, 3, 1, 1)
    labels = np.asarray(dataset.targets)
    for client, indices in enumerate(groups):
        images = dataset.data[indices].transpose(0, 3, 1, 2).astype(np.float32)
        images -= mean
        images /= std
        np.savez_compressed(directory / f'{client}.npz', data=dict(x=images, y=labels[indices]))


def prepare(cache, output, seed, clients=10):
    if (output / 'config.json').is_file():
        return
    if output.exists():
        raise ValueError(f'{output} já existe sem config.json. Preserve ou renomeie esse diretório antes de gerar.')
    train = CIFAR10(cache, train=True, download=False)
    test = CIFAR10(cache, train=False, download=False)
    classes, alpha = 10, .2

    np.random.seed(seed)
    dataset_utils.alpha = alpha
    train_groups, _, counts = dataset_utils.separate_data(
        (np.arange(len(train)), np.asarray(train.targets)), clients, classes,
        niid=True, partition='dir',
    )

    rng = np.random.default_rng(seed)
    test_groups = [[] for _ in range(clients)]
    for label in range(classes):
        indices = np.flatnonzero(np.asarray(test.targets) == label)
        for group, chunk in zip(test_groups, np.array_split(rng.permutation(indices), clients)):
            group.extend(chunk.tolist())

    metadata = dict(dataset='Cifar10', scenario='non-iid', non_iid=True, partition='dir',
                    alpha=alpha, num_clients=clients, num_classes=classes, partition_seed=seed,
                    train_source='official CIFAR-10 train', test_source='official CIFAR-10 test',
                    train_samples=len(train), test_samples=len(test))
    metadata['Size of samples for labels in clients'] = counts
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.fedsc-nid1-', dir=output.parent) as temporary:
        staging = Path(temporary) / 'partition'
        staging.mkdir()
        write_split(staging / 'train', train, train_groups)
        write_split(staging / 'test', test, test_groups)
        (staging / 'config.json').write_text(json.dumps(metadata, indent=2) + '\n')
        staging.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, default=ROOT / 'dataset/Cifar10/rawdata')
    parser.add_argument('--output', type=Path, default=ROOT / 'dataset/Cifar10_NID1_02')
    parser.add_argument('--seed', type=int, default=66)
    parser.add_argument('--num-clients', type=int, default=10)
    args = parser.parse_args()
    if args.num_clients < 1:
        parser.error('--num-clients precisa ser positivo')
    try:
        prepare(args.cache, args.output, args.seed, args.num_clients)
    except (ValueError, RuntimeError, OSError) as error:
        parser.exit(1, f'Falha ao preparar CIFAR-10 NID1 com o cache {args.cache}: {error}\n')
    print(args.output)


if __name__ == '__main__':
    main()
