import torch
from src.diffusion.schedules import linear_beta_schedule, cosine_beta_schedule, make_beta_schedule, compute_alphas


def test_linear_schedule_properties():
    betas = linear_beta_schedule(1000, 1e-4, 0.02)
    assert betas.shape[0] == 1000
    assert torch.all(betas > 0)
    assert betas[0] < betas[-1]


def test_cosine_schedule_properties():
    betas = cosine_beta_schedule(1000)
    assert betas.shape[0] == 1000
    assert torch.all(betas > 0)
    assert torch.all(betas < 1)
    # Проверим убывание \bar{α}
    from src.diffusion.schedules import compute_alphas
    out = compute_alphas(betas)
    alpha_bar = out["alphas_cumprod"]
    assert torch.all(alpha_bar[:-1] >= alpha_bar[1:])


def test_make_beta_schedule_factory():
    b1 = make_beta_schedule("linear", 100)
    b2 = make_beta_schedule("cosine", 100)
    assert b1.shape == b2.shape == (100,)


def test_compute_alphas_correctness():
    betas = torch.linspace(1e-4, 0.02, 5)
    out = compute_alphas(betas)
    assert "alphas" in out and "alphas_cumprod" in out
    assert out["alphas_cumprod"][0] < 1.0
    assert out["alphas"].shape == betas.shape