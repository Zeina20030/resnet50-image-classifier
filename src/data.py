"""Dataset loading: downloads Oxford-IIIT Pet and filters it down to the
12-class subset defined in config.py, with a stratified train/val split
carved out of the official "trainval" split and the official "test" split
used as the held-out test set.
"""

import random

from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from torchvision.datasets import OxfordIIITPet

from src.config import IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD, SEED, TARGET_CLASSES


def build_transforms(train: bool):
    if train:
        return transforms.Compose(
            [
                transforms.RandomResizedCrop(IMAGE_SIZE, scale=(0.75, 1.0)),
                transforms.RandomHorizontalFlip(),
                transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15),
                transforms.ToTensor(),
                transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ]
        )
    return transforms.Compose(
        [
            transforms.Resize(int(IMAGE_SIZE * 1.15)),
            transforms.CenterCrop(IMAGE_SIZE),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


def _build_remap(class_to_idx):
    """Map the dataset's original 0..36 label ids to our 0..11 subset ids,
    in the order TARGET_CLASSES is defined."""
    missing = [c for c in TARGET_CLASSES if c not in class_to_idx]
    if missing:
        raise ValueError(f"Classes not found in dataset: {missing}")
    return {class_to_idx[c]: i for i, c in enumerate(TARGET_CLASSES)}


def _filtered_indices(labels, remap):
    return [i for i, y in enumerate(labels) if y in remap]


def _stratified_split(indices, labels, val_fraction, seed):
    """Split indices into (train, val) keeping per-class proportions equal."""
    by_class = {}
    for i in indices:
        by_class.setdefault(labels[i], []).append(i)

    rng = random.Random(seed)
    train_idx, val_idx = [], []
    for cls_indices in by_class.values():
        cls_indices = cls_indices[:]
        rng.shuffle(cls_indices)
        n_val = max(1, round(len(cls_indices) * val_fraction))
        val_idx.extend(cls_indices[:n_val])
        train_idx.extend(cls_indices[n_val:])
    return train_idx, val_idx


def get_datasets(root="data", val_fraction=0.15, seed=SEED):
    """Returns (train_subset, val_subset, test_subset, class_names)."""

    # One throwaway instance to resolve the class->id mapping and compute splits.
    probe = OxfordIIITPet(root=root, split="trainval", download=True)
    remap = _build_remap(probe.class_to_idx)

    trainval_indices = _filtered_indices(probe._labels, remap)
    remapped_labels = {i: remap[probe._labels[i]] for i in trainval_indices}
    train_idx, val_idx = _stratified_split(trainval_indices, remapped_labels, val_fraction, seed)

    def target_transform(y):
        return remap[y]

    train_base = OxfordIIITPet(
        root=root, split="trainval", download=False,
        transform=build_transforms(train=True), target_transform=target_transform,
    )
    val_base = OxfordIIITPet(
        root=root, split="trainval", download=False,
        transform=build_transforms(train=False), target_transform=target_transform,
    )
    test_base = OxfordIIITPet(
        root=root, split="test", download=False,
        transform=build_transforms(train=False), target_transform=target_transform,
    )
    test_idx = _filtered_indices(test_base._labels, remap)

    train_subset = Subset(train_base, train_idx)
    val_subset = Subset(val_base, val_idx)
    test_subset = Subset(test_base, test_idx)

    return train_subset, val_subset, test_subset, TARGET_CLASSES


def get_dataloaders(root="data", batch_size=32, val_fraction=0.15, seed=SEED, num_workers=0):
    train_ds, val_ds, test_ds, class_names = get_datasets(root, val_fraction, seed)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    return train_loader, val_loader, test_loader, class_names
