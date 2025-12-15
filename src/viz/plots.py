import os

import matplotlib.pyplot as plt
import torch
from torchvision.utils import make_grid

from src.data.cifar10 import inverse_normalize


def plot_noising_grid(
    x0: torch.Tensor,
    alphas_cumprod: torch.Tensor,
    q_sample_fn,
    t_values: list,
    save_path: str = None,
    figsize=(10, 3),
):
    """
    Визуализирует процесс деградации изображения при росте шага t.

    Args:
        x0: исходное изображение (тензор [1, 3, H, W])
        alphas_cumprod: тензор накопленных альф (ᾱ_t)
        q_sample_fn: функция q_sample(x0, t, alphas_cumprod)
        t_values: список шагов времени [t1, t2, ...]
        save_path: куда сохранить (если None — просто покажет)
        figsize: размер фигуры
    """
    imgs = []
    for t in t_values:
        xt = q_sample_fn(x0, torch.tensor([t]), alphas_cumprod)
        imgs.append(inverse_normalize(xt.squeeze(0)))

    grid = make_grid(imgs, nrow=len(imgs), padding=2)
    plt.figure(figsize=figsize)
    plt.imshow(grid.permute(1, 2, 0).cpu())
    plt.axis("off")
    plt.title(f"Прогресс деградации по шагам t = {t_values}")

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, bbox_inches="tight", pad_inches=0.1)
        print(f"Изображение сохранено: {save_path}")
    else:
        plt.show()
