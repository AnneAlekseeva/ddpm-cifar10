import torch
from src.diffusion.forward import q_sample, get_index_from_list
from src.diffusion.schedules import make_beta_schedule, compute_alphas


def test_get_index_from_list_shape_and_values():
    vals = torch.linspace(0, 1, 10)
    t = torch.tensor([0, 3, 9])
    x_shape = torch.Size([3, 3, 32, 32])
    out = get_index_from_list(vals, t, x_shape)
    assert out.shape == (3, 1, 1, 1)
    assert torch.allclose(out[:, 0, 0, 0].cpu(), vals[t].cpu())


def test_q_sample_shapes_and_ranges():
    betas = make_beta_schedule("linear", 1000)
    coefs = compute_alphas(betas)
    alphas_cumprod = coefs["alphas_cumprod"]

    x0 = torch.randn(4, 3, 32, 32)
    t = torch.randint(0, 1000, (4,))

    xt = q_sample(x0, t, alphas_cumprod)
    assert xt.shape == x0.shape
    assert torch.isfinite(xt).all()
    assert xt.min() > -5 and xt.max() < 5  # разумные пределы
