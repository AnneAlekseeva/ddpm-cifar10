import os
import time
import torch
from torchvision.utils import make_grid, save_image
from tqdm import tqdm

from src.models.unet import UNet
from src.models.ema import EMA
from src.diffusion.schedules import make_beta_schedule, compute_alphas
from src.diffusion.reverse import p_sample_loop
from src.training.seed import set_seed


@torch.no_grad()
def generate_samples(
    model_path="experiments/checkpoints/best.pt",
    save_path=None,
    device="cuda",
    n_samples=16,
    image_channels=3,
    img_size=32,
    T=1000,
):
    set_seed(42)

    # автогенерация имени файла
    if save_path is None:
        timestamp = time.strftime("%Y-%m-%d_%H-%M-%S")
        save_path = f"reports/figures/generated_samples_{timestamp}.png"

    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    print(f"[INFO] Model path: {model_path}")
    print(f"[INFO] Saving results to: {save_path}")
    print(f"[INFO] Device: {device}")

    # модель
    model = UNet(img_channels=image_channels, base_channels=64).to(device)

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Не найден файл модели: {model_path}")

    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    # EMA
    ema = EMA(model)
    ema.apply_shadow()

    # параметры DDPM
    betas = make_beta_schedule("cosine", T)
    alphas = compute_alphas(betas)
    alpha_t = alphas["alphas"]
    alpha_bar_t = alphas["alphas_cumprod"]

    # sampling
    print("[INFO] Starting DDPM sampling...")

    samples = p_sample_loop(
        model=model,
        shape=(n_samples, image_channels, img_size, img_size),
        betas=betas,
        alphas=alpha_t,
        alphas_cumprod=alpha_bar_t,
        device=device,
    )

    # перевод из [-1,1] → [0,1]
    samples = torch.clamp((samples + 1) / 2, 0, 1)

    # грид
    nrow = int(n_samples ** 0.5)
    grid = make_grid(samples, nrow=nrow)

    save_image(grid, save_path)
    print(f"[OK] Saved generated samples to:\n → {save_path}")

    return samples


if __name__ == "__main__":
    generate_samples(
        model_path="experiments/checkpoints/best.pt",
        device="cuda" if torch.cuda.is_available() else "cpu",
    )
