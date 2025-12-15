import torch
from tqdm import tqdm


@torch.no_grad()
def p_sample(model, x_t, t, betas, alphas, alphas_cumprod, device):
    # t может быть либо int, либо тензор размером [B]
    if isinstance(t, int):
        t_tensor = torch.tensor([t], device=device).long()
    else:
        t_tensor = t.to(device)

    betas = betas.to(device)
    alphas = alphas.to(device)
    alphas_cumprod = alphas_cumprod.to(device)

    beta_t = betas[t_tensor][:, None, None, None]
    alpha_t = alphas[t_tensor][:, None, None, None]
    alpha_bar_t = alphas_cumprod[t_tensor][:, None, None, None]

    # предсказанный шум
    eps_pred = model(x_t, t_tensor)

    # формула DDPM
    mean = (1 / torch.sqrt(alpha_t)) * (
        x_t - (beta_t / torch.sqrt(1 - alpha_bar_t)) * eps_pred
    )

    # если t > 1  добавляем шум, иначе просто возвращаем mean
    noise = torch.randn_like(x_t) if (t if isinstance(t, int) else t_tensor[0]) > 1 else 0

    return mean + torch.sqrt(beta_t) * noise


@torch.no_grad()
def p_sample_loop(model, shape, betas, alphas, alphas_cumprod, device):
    """
    Полный цикл сэмплинга x_T → x_0
    """
    B, C, H, W = shape
    T = len(betas)

    betas = betas.to(device)
    alphas = alphas.to(device)
    alphas_cumprod = alphas_cumprod.to(device)

    x_t = torch.randn(shape, device=device)

    for t in tqdm(reversed(range(T)), total=T, desc="Sampling"):
        t_batch = torch.tensor([t] * B, device=device, dtype=torch.long)

        x_t = p_sample(
            model=model,
            x_t=x_t,
            t=t_batch,
            betas=betas,
            alphas=alphas,
            alphas_cumprod=alphas_cumprod,
            device=device
        )

    return x_t