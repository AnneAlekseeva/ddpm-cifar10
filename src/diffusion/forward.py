import torch
from src.diffusion.schedules import make_beta_schedule, compute_alphas

# Утилита для удобного доступа к t-зависимым коэффициентам
def get_index_from_list(vals: torch.Tensor, t: torch.Tensor, x_shape: torch.Size):
    """
    ДАНО:
        vals - вектор длиной T, содержащий значения параметров по шагам t
        t - вектор индексов размера [B], где каждое значение — свой шаг диффузии
        x_shape - форма тензора, с которым мы работаем ([B,3,32,32])

    НАЗНАЧЕНИЕ:
        Для каждого объекта в батче достаём соответствующее vals[t]:
            vals[t[i]] → число
        и расширяем до формы: [B, 1, 1, 1],
        чтобы можно было умножать картинку x на коэффициент
        (broadcasting корректно работает только при одинаковом числе измерений)

    В DDPM мы часто хотим сделать:
        sqrt(ᾱ_t) * x₀  -> но x₀ имеет форму [B,3,32,32]
        а ᾱ_t — форму [B]
        Нужно расширить до [B,1,1,1]
    """
    batch_size = t.shape[0]

    # Переносим t на то же устройство, где лежат vals
    t = t.to(vals.device)

    # vals.gather выбирает элементы vals по индексам t
    # gather(dim=-1, index=t) возвращает вектор [B]
    out = vals.gather(-1, t)

    # Преобразуем форму к [B, 1, 1, 1] или [B, 1, ..., 1]
    # len(x_shape) - 1 определяет, сколько нужно размерностей
    return out.reshape(batch_size, *((1,) * (len(x_shape) - 1)))


# 1. ПРЯМОЙ ПРОЦЕСС: q(x_t | x_0)
def q_sample(
    x_start: torch.Tensor,
    t: torch.Tensor,
    alphas_cumprod: torch.Tensor,
    noise: torch.Tensor = None,
):
    """
    Реализует формулу прямого процесса q(x_t | x_0):

        x_t = sqrt(ᾱ_t) * x_0 + sqrt(1 - ᾱ_t) * ε

    ГДЕ:
        ᾱ_t - накопленное произведение α_i = ∏_{i=0}^t (1 - β_i)
        ε ~ N(0, I) - гауссовский шум

    СМЫСЛ:
        На шаге t мы берём оригинальное изображение x_0,
        немного «размываем» его коэффициентом sqrt(ᾱ_t),
        и добавляем шум с весом sqrt(1 - ᾱ_t).

        При t -> 0:
            ᾱ_0 = 1 -> x_t = x_0  (почти без шума)
        При t -> T:
            ᾱ_T -> 0 -> x_t ≈ ε (полностью шум)
    """
    # Если шум не передали - генерируем случайный N(0,1)
    if noise is None:
        noise = torch.randn_like(x_start)

    # sqrt(alpha_bar_t) -> [B,1,1,1]
    sqrt_alpha_bar_t = get_index_from_list(alphas_cumprod.sqrt(), t, x_start.shape)
    # sqrt(1 - alpha_bar_t) -> [B,1,1,1]
    sqrt_one_minus_alpha_bar_t = get_index_from_list(
        (1 - alphas_cumprod).sqrt(), t, x_start.shape
    )

    # Реализация формулы q(x_t | x_0)
    return sqrt_alpha_bar_t * x_start + sqrt_one_minus_alpha_bar_t * noise


# 2. ВОССТАНОВЛЕНИЕ x₀ ИЗ ШУМА
def predict_x0_from_eps(x_t, t, eps, alphas_cumprod):
    """
    Модель предсказывает шум ε_θ(x_t, t).
    Мы хотим восстановить оценку исходного x_0:

        x̂_0 = (x_t - sqrt(1 - ᾱ_t) * ε_pred) / sqrt(ᾱ_t)

    Эта формула - обратная q(x_t | x_0).
    Она используется:
    - для расчёта PSNR на валидации
    - внутри обратного процесса sampling
    - для диагностики обучения
    """
    # sqrt(alpha_bar_t)
    sqrt_alpha = get_index_from_list(alphas_cumprod.sqrt(), t, x_t.shape)
    # sqrt(1 - alpha_bar_t)
    sqrt_one_minus = get_index_from_list((1 - alphas_cumprod).sqrt(), t, x_t.shape)
    # Инвертируем прямую формулу
    return (x_t - sqrt_one_minus * eps) / sqrt_alpha