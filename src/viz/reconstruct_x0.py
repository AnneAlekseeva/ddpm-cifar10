import os
import torch
import matplotlib.pyplot as plt
from torchvision.utils import make_grid

from src.data.cifar10 import load_datasets
from src.models.unet import UNet
from src.diffusion.forward import q_sample, predict_x0_from_eps
from src.diffusion.schedules import make_beta_schedule, compute_alphas


@torch.no_grad()
def reconstruct_samples(model_path="experiments/checkpoints/best.pt",
                        device="cuda" if torch.cuda.is_available() else "cpu",
                        save_path="reports/figures/reconstructions"):

    # 1. Создаём папку для сохранения
    os.makedirs(save_path, exist_ok=True)

    # 2. Загружаем модель
    model = UNet(img_channels=3, base_channels=64).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    # 3. Готовим параметры диффузии
    betas = make_beta_schedule("cosine", 1000)
    alphas_cumprod = compute_alphas(betas)["alphas_cumprod"].to(device)

    # 4. Берём батч
    _, val_loader = load_datasets(batch_size=8, num_workers=0)
    x0, _ = next(iter(val_loader))
    x0 = x0.to(device)

    # 5. Уровни шума
    timesteps = [50, 200, 500]

    all_imgs = []

    for t_value in timesteps:
        t = torch.full((x0.size(0),), t_value, device=device, dtype=torch.long)

        # генерируем x_t
        noise = torch.randn_like(x0)
        x_t = q_sample(x0, t, alphas_cumprod, noise)

        # предсказываем шум
        eps_pred = model(x_t, t)

        # реконструируем x_0
        x0_hat = predict_x0_from_eps(x_t, t, eps_pred, alphas_cumprod)

        all_imgs.append(x0_hat.cpu())

    # 6. Готовим сетку изображений
    all_imgs = torch.cat([x0.cpu()] + all_imgs, dim=0)
    grid = make_grid(all_imgs, nrow=x0.size(0), normalize=True, value_range=(-1, 1))

    # 7. Сохраняем визуализацию
    out_file = os.path.join(save_path, "x0_reconstruction_grid.png")

    plt.figure(figsize=(12, 6))
    plt.imshow(grid.permute(1, 2, 0))
    plt.axis("off")
    plt.title("Top: Original x0\nNext rows: reconstructions at t=50, 200, 500")
    plt.savefig(out_file, bbox_inches="tight")
    plt.close()

    print(f"[OK] Визуализация сохранена в: {out_file}")


if __name__ == "__main__":
    reconstruct_samples()
