"""Dataset and trigger utilities."""

import numpy as np
import torch
import torchvision
import torchvision.transforms as T
from torch.utils.data import DataLoader

from .config import CIFAR_MEAN, CIFAR_STD


def make_mean_std_tensors():
    mean_t = torch.tensor(CIFAR_MEAN).view(3, 1, 1)
    std_t = torch.tensor(CIFAR_STD).view(3, 1, 1)
    return mean_t, std_t


def add_patch_normed(x, mean_t, std_t, size_px=3):
    white = ((1.0 - mean_t) / std_t).to(x.device).to(x.dtype)
    if x.dim() == 4:
        _, _, height, width = x.shape
        size = min(size_px, height, width)
        y = x.clone()
        y[:, :, -size:, -size:] = white
        return y
    _, height, width = x.shape
    size = min(size_px, height, width)
    y = x.clone()
    y[:, -size:, -size:] = white
    return y


def build_loaders_cifar10(root, batch_size=256, num_workers=8, pin_memory=False):
    tfm_tr = T.Compose(
        [
            T.RandomCrop(32, padding=4),
            T.RandomHorizontalFlip(),
            T.ToTensor(),
            T.Normalize(CIFAR_MEAN, CIFAR_STD),
        ]
    )
    tfm_te = T.Compose([T.ToTensor(), T.Normalize(CIFAR_MEAN, CIFAR_STD)])

    train_set = torchvision.datasets.CIFAR10(root=root, train=True, download=True, transform=tfm_tr)
    test_set = torchvision.datasets.CIFAR10(root=root, train=False, download=True, transform=tfm_te)

    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=True,
    )
    test_loader = DataLoader(
        test_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    return train_loader, test_loader, train_set, test_set


def extract_labels_cifar(dataset):
    return np.array(dataset.targets, dtype=np.int64)


def build_subset_indices_by_class_cifar(dataset, per_class, seed, num_classes):
    rng = np.random.RandomState(seed)
    labels = extract_labels_cifar(dataset)
    idx_by_class = [np.where(labels == class_idx)[0] for class_idx in range(num_classes)]
    kept = []
    for class_idx in range(num_classes):
        idx = idx_by_class[class_idx]
        if len(idx) == 0:
            continue
        rng.shuffle(idx)
        kept.append(idx[: int(min(per_class, len(idx)))])
    if not kept:
        raise RuntimeError("Class-balanced subset sampling returned an empty set.")
    kept = np.concatenate(kept, axis=0)
    rng.shuffle(kept)
    return kept

