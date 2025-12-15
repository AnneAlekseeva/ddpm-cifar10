from typing import Tuple

import torch
from PIL import Image
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms


def _make_transforms(
    img_size: int, mini_mode: bool
) -> Tuple[transforms.Compose, transforms.Compose]:
    """
    train/val transforms. Если mini_mode=True -> уменьшаем до 16x16.
    Нормализация в [-1, 1].
    """
    size = 16 if mini_mode else img_size
    common = [
        transforms.Resize((size, size), interpolation=Image.BILINEAR),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),  # [-1, 1]
    ]
    train_tf = transforms.Compose(common)
    val_tf = transforms.Compose(common)
    return train_tf, val_tf


def load_datasets(
    batch_size: int = 64,
    num_workers: int = 0,
    val_split: float = 0.1,
    data_dir: str = "./data",
    img_size: int = 32,
    mini_mode: bool = False,
):
    """
    Загружает CIFAR-10, нормализует в [-1, 1], разбивает на train/val.
    mini_mode=True -> даунскейл до 16x16 (быстрые smoke-тесты и unit-тесты).
    """
    train_tf, val_tf = _make_transforms(img_size=img_size, mini_mode=mini_mode)

    full_train = datasets.CIFAR10(
        root=data_dir, train=True, download=True, transform=train_tf
    )

    val_size = int(len(full_train) * val_split)
    train_size = len(full_train) - val_size
    train_dataset, val_dataset = random_split(full_train, [train_size, val_size])

    # переназначим transform для валидационного сплита (без data augmentation)
    if hasattr(val_dataset, "dataset"):
        val_dataset.dataset.transform = val_tf

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    return train_loader, val_loader


def inverse_normalize(t: torch.Tensor) -> torch.Tensor:
    """
    Обратная нормализация из [-1,1] в [0,1] для визуализации.
    t: Tensor [B,3,H,W] или [3,H,W]
    """
    return (t * 0.5) + 0.5
