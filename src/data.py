"""Dataset loading and preprocessing for the Makerere beans dataset."""
import random

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from config import CLASS_NAMES, HF_DATASET, IMAGENET_MEAN, IMAGENET_STD, SEED


def seed_everything(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(False)


def build_transforms(img_size: int, train: bool) -> transforms.Compose:
    if train:
        return transforms.Compose([
            transforms.RandomResizedCrop(img_size, scale=(0.65, 1.0), ratio=(0.8, 1.25)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(p=0.2),
            transforms.RandomRotation(20),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])
    return transforms.Compose([
        transforms.Resize(img_size + 32),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


class BeansDataset(Dataset):
    """Wraps one split of the Hugging Face beans dataset.

    Images are decoded once and downscaled close to the training resolution so
    each epoch does not pay the cost of resizing 500x500 photos repeatedly.
    """

    def __init__(self, split, transform, base_size: int | None = None):
        from datasets import load_dataset

        self.ds = load_dataset(HF_DATASET, split=split)
        self.transform = transform
        raw = [ex["image"].convert("RGB") for ex in self.ds]
        if base_size is not None:
            raw = [im.resize((base_size, base_size)) for im in raw]
        self.images = raw
        self.labels = [ex["labels"] for ex in self.ds]
        self.paths = [ex["image_file_path"] for ex in self.ds]

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        img = self.transform(self.images[idx])
        return img, self.labels[idx]

    def class_counts(self) -> dict:
        counts = {name: 0 for name in CLASS_NAMES}
        for y in self.labels:
            counts[CLASS_NAMES[y]] += 1
        return counts


def build_loader(split: str, img_size: int, batch_size: int, train: bool) -> DataLoader:
    base_size = min(500, int(img_size * 1.35))
    ds = BeansDataset(split, build_transforms(img_size, train), base_size=base_size)
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=train,
        num_workers=0,
        drop_last=False,
        generator=torch.Generator().manual_seed(SEED),
    )
