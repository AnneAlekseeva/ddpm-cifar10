import torch
from src.models.unet import UNet
from src.training.train import compute_loss
from src.diffusion.schedules import make_beta_schedule, compute_alphas

def test_compute_loss():
    model = UNet(img_channels=3, base_channels=32)
    betas = make_beta_schedule("cosine", 1000)
    alphas = compute_alphas(betas)["alphas_cumprod"]
    x0 = torch.randn(8, 3, 32, 32)
    loss = compute_loss(model, x0, alphas)
    assert loss.item() > 0, "Loss должен быть положительным"
    print("compute_loss работает, значение =", loss.item())
