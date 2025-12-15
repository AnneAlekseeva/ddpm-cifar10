import torch

from data.cifar10 import load_datasets
from training.seed import set_seed


def main():
    print("Starting DDPM-CIFAR10 project setup...")

    # Фиксируем сиды
    set_seed(42)

    # Загружаем данные
    train_loader, val_loader = load_datasets(batch_size=64)
    print(
        f"Train samples: {len(train_loader.dataset)}, Val samples: {len(val_loader.dataset)}"
    )

    # Проверяем устройство
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    print("Environment is ready. You can start developing diffusion modules!")


if __name__ == "__main__":
    main()
