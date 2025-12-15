import math
import torch


def linear_beta_schedule(
    timesteps: int, beta_start: float = 1e-4, beta_end: float = 2e-2
) -> torch.Tensor:
    """
    Линейное расписание β_t от beta_start до beta_end (равномерно по времени)
    """
    # torch.linspace создаёт вектор из 'timesteps' чисел равномерно
    # распределённых между beta_start и beta_end
    return torch.linspace(beta_start, beta_end, timesteps, dtype=torch.float32)


def cosine_beta_schedule(timesteps: int, s: float = 0.008) -> torch.Tensor:
    """
    Косинусное расписание β_t из статьи Nichol & Dhariwal (Improved DDPM).
    Позволяет начинать с меньшего шума и дольше сохранять информацию.
    """
    steps = timesteps + 1                                                                # Добавляем один шаг
    x = torch.linspace(0, timesteps, steps, dtype=torch.float32)                         # x - равномерная сетка от 0 до timesteps (включительно)

    # Вычисляем накопленные ᾱ_t по формуле из Improved DDPM
    # Косинус используется для плавного, менее агрессивного увеличения шума
    alphas_cumprod = torch.cos(((x / timesteps) + s) / (1 + s) * math.pi * 0.5) ** 2 

    # Нормируем значения так, чтобы ᾱ_0 = 1 (как требует теоретическая модель)    
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]

    # Вычисляем β_t из ᾱ_t:
    # β_t = 1 - ᾱ_t / ᾱ_{t-1}
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])

    # Ограничиваем β_t, чтобы избежать численных ошибок
    return torch.clip(betas, 0.0001, 0.9999)


def make_beta_schedule(
    schedule_name: str,
    timesteps: int,
    beta_start: float = 1e-4,
    beta_end: float = 2e-2,
) -> torch.Tensor:
    """
    Универсальная функция выбора расписания по имени.
    """
    if schedule_name.lower() == "linear":
        betas = linear_beta_schedule(timesteps, beta_start, beta_end)    # Линейное расписание
    elif schedule_name.lower() == "cosine":
        betas = cosine_beta_schedule(timesteps)                          # Косинусное расписание
    else:
        raise ValueError(f"Unknown beta schedule: {schedule_name}")
    return betas


def compute_alphas(betas: torch.Tensor):
    """
    Вычисляет α_t и ᾱ_t по β_t.
    Гарантирует, что все тензоры находятся на одном устройстве.
    """
    device = betas.device

    alphas = (1.0 - betas).to(device)

    # ᾱ_t = Π_{i=0}^t α_i - накопленное произведение α
    # Способ определить, насколько сильно размылось изображение к моменту t
    alphas_cumprod = torch.cumprod(alphas, dim=0).to(device)

    # ᾱ_{t-1} тоже нужно для формул восстановления
    # Добавляем спереди 1.0, потому что ᾱ_{-1} = 1 по определению
    alphas_cumprod_prev = torch.cat(
        [
            torch.ones(1, dtype=torch.float32, device=device), 
            alphas_cumprod[:-1],
        ],
        dim=0
    )

    # возвращаем всё сразу в виде словаря
    return {
        "betas": betas,                             # β_t
        "alphas": alphas,                           # α_t
        "alphas_cumprod": alphas_cumprod,           # ᾱ_t
        "alphas_cumprod_prev": alphas_cumprod_prev, # ᾱ_{t-1}
    }

