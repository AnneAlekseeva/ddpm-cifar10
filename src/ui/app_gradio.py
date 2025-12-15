import os
import sys
from typing import List, Dict, Tuple, Optional

import numpy as np
import torch
import gradio as gr
from PIL import Image

# PATH FIX (чтобы работало: python -m src.ui.app_gradio)
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

from src.training.seed import set_seed
from src.models.unet import UNet
from src.diffusion.schedules import make_beta_schedule, compute_alphas
from src.diffusion.forward import q_sample, predict_x0_from_eps
from src.diffusion.reverse import p_sample

# CONFIG
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_PATH = "experiments/checkpoints/best.pt"

IMG_SIZE = 32
T = 1000
STEP = 20
BATCH_GEN = 16  # 4x4 сетка

# HELPERS: tensor <-> image
def to_uint8_img(x: torch.Tensor) -> np.ndarray:
    """
    x: Tensor [C,H,W] or [1,C,H,W] in [-1,1]
    return: np.uint8 [H,W,C] in [0,255]
    """
    if x.dim() == 4:
        x = x[0]
    x = x.detach().cpu()
    x = (x + 1) / 2  # [-1,1] -> [0,1]
    x = x.clamp(0, 1)
    x = (x * 255).to(torch.uint8)
    x = x.permute(1, 2, 0).numpy()
    return x

def pil_to_model_tensor(img: Image.Image) -> torch.Tensor:
    """
    PIL -> Tensor [1,3,32,32] in [-1,1]
    """
    img = img.convert("RGB").resize((IMG_SIZE, IMG_SIZE))
    arr = np.asarray(img).astype(np.float32) / 255.0  # [0,1]
    arr = arr * 2.0 - 1.0                             # [-1,1]
    x = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)  # [1,3,32,32]
    return x.to(DEVICE)

from torchvision.utils import make_grid
def make_grid_uint8(x_batch, nrow=4, upscale=4):
    x = x_batch.detach().cpu()

    # [-1,1] -> [0,1]
    x = (x + 1) / 2
    x = x.clamp(0, 1)

    grid = make_grid(x, nrow=nrow)   # БЕЗ normalize=True
    grid = (grid * 255).to(torch.uint8)

    img = grid.permute(1, 2, 0).numpy()

    if upscale > 1:
        img = np.repeat(img, upscale, axis=0)
        img = np.repeat(img, upscale, axis=1)

    return img



# LOAD MODEL & COEFS ONCE
def load_all():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Не найден чекпоинт модели: {MODEL_PATH}\n"
            f"Проверь путь и что обучение действительно сохранило best.pt"
        )

    set_seed(42)

    model = UNet(img_channels=3, base_channels=64).to(DEVICE)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.eval()

    betas = make_beta_schedule("cosine", T).to(DEVICE)
    alpha_data = compute_alphas(betas)
    alphas = alpha_data["alphas"].to(DEVICE)
    alphas_cumprod = alpha_data["alphas_cumprod"].to(DEVICE)

    return model, betas, alphas, alphas_cumprod

MODEL, BETAS, ALPHAS, ALPHAS_CUMPROD = load_all()

# FUNCTIONAL 1: image -> noisy -> x0_hat (multi t)
# outputs:
#   original_resized (image)
#   noisy_gallery (list of (img, caption))
#   recon_gallery (list of (img, caption))
@torch.no_grad()
def fn_reconstruct(img: Image.Image, t_list: List[str]):
    if img is None:
        return None, [], []

    # t_list из CheckboxGroup приходит как список строк/чисел
    t_values = [int(t) for t in (t_list or [])]
    if len(t_values) == 0:
        return None, [], []

    x0 = pil_to_model_tensor(img)  # [1,3,32,32] [-1,1]
    orig_img = to_uint8_img(x0)

    noisy_items = []
    recon_items = []

    for t in t_values:
        t_tensor = torch.tensor([t], device=DEVICE, dtype=torch.long)
        noise = torch.randn_like(x0)
        x_t = q_sample(x0, t_tensor, ALPHAS_CUMPROD, noise)
        eps_pred = MODEL(x_t, t_tensor)
        x0_hat = predict_x0_from_eps(x_t, t_tensor, eps_pred, ALPHAS_CUMPROD).clamp(-1, 1)

        noisy_items.append((to_uint8_img(x_t), f"x_t (t={t})"))
        recon_items.append((to_uint8_img(x0_hat), f"x0_hat (t={t})"))

    return orig_img, noisy_items, recon_items

# UI
t_choices = [str(x) for x in [10, 20, 50, 80, 100, 150, 200, 300, 400, 500, 700, 900]]

with gr.Blocks(title="DDPM CIFAR-10 Demo") as demo:
    gr.Markdown("# DDPM CIFAR-10 — Демонстрация")

    with gr.Tab("Реконструкция из шума"):
        gr.Markdown(
            "Загрузи изображение → выбери несколько **t** → увидишь **зашумлённые x_t** и **восстановленные x0_hat**.\n\n"
            "Важно: изображение автоматически приводится к **32×32** и нормализуется в **[-1, 1]**."
        )

        with gr.Row():
            with gr.Column():
                img_in = gr.Image(type="pil", label="Загрузить изображение")
                t_multi = gr.CheckboxGroup(
                    choices=t_choices,
                    value=["50", "200", "500"],
                    label="Выберите t (можно несколько)"
                )
                btn = gr.Button("Показать x_t и x0_hat")

            with gr.Column():
                orig_out = gr.Image(label="Оригинал (32×32)")
                noisy_gallery = gr.Gallery(label="Зашумлённые x_t", columns=4, height=260)
                recon_gallery = gr.Gallery(label="Восстановленные x0_hat", columns=4, height=260)

        btn.click(
            fn_reconstruct,
            inputs=[img_in, t_multi],
            outputs=[orig_out, noisy_gallery, recon_gallery],
        )

if __name__ == "__main__":
    demo.launch()
