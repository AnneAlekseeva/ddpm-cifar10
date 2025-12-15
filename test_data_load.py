from src.data.cifar10 import load_datasets, inverse_normalize

def main():
    # На Windows для быстрого теста ставим num_workers=0
    train_loader, val_loader = load_datasets(
        batch_size=32, mini_mode=True, img_size=32, num_workers=0
    )
    x, y = next(iter(train_loader))
    print("Batch shape:", x.shape)
    print("Value range:", float(x.min()), "→", float(x.max()))
    x_vis = inverse_normalize(x[:4])
    print("After inverse normalize:", float(x_vis.min()), "→", float(x_vis.max()))

if __name__ == "__main__":
    main()
