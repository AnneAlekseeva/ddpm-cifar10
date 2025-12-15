import os

import torch


def save_checkpoint(model, optimizer, epoch, path="checkpoints/model.pth"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
        },
        path,
    )
    print(f"Checkpoint saved to {path}")


def load_checkpoint(model, optimizer=None, path="checkpoints/model.pth"):
    checkpoint = torch.load(path, map_location="cpu")
    model.load_state_dict(checkpoint["model_state"])
    if optimizer and "optimizer_state" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state"])
    print(f"Loaded checkpoint from {path}")
    return checkpoint.get("epoch", 0)
