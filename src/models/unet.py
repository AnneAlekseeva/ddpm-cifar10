import math

import torch
import torch.nn as nn


# СИНУСОИДАЛЬНОЕ КОДИРОВАНИЕ ВРЕМЕНИ
class SinusoidalPositionEmbeddings(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim    # размерность эмбеддинга времени t

    def forward(self, time):
        """
        time: [B] - номера шагов диффузии (t)
        выход: [B, dim] - синусоидальный эмбеддинг
        Зачем нужен:
            Модель должна понимать, на каком шаге t она работает.
            Для этого t кодируется в вектор большой размерности.
        """
        device = time.device
        # половина синусов, половина косинусов
        half_dim = self.dim // 2
        # Частоты экспоненциально убывают
        # log(10000) / (half_dim - 1) - коэффициент масштабирования
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        # time[:, None] превращаем t в форму [B,1]
        # emb[None, :] - частоты [1, half_dim]
        # Результат: [B, half_dim] - умножение частот на t
        emb = time[:, None] * emb[None, :]
        # Собираем синусы и косинусы в один вектор
        emb = torch.cat((emb.sin(), emb.cos()), dim=-1)
        return emb


# РЕЗИДУАЛЬНЫЙ БЛОК
# Основной строительный блок U-Net
class ResidualBlock(nn.Module):
    """
    Блок делает:
        x -> Norm -> ReLU -> Conv -> (+ time embedding) -> Norm -> ReLU -> Conv -> Skip connection

    time embedding добавляется через полносвязный слой -? broadcast до [B,C,H,W]
    """
    def __init__(self, in_channels, out_channels, time_emb_dim, dropout=0.1):
        super().__init__()

        # Нормализация по группам, лучше работает для DDPM
        self.norm1 = nn.GroupNorm(8, in_channels)

        # Первый сверточный слой
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)

        # Нормализация + Dropout + вторая свертка
        self.norm2 = nn.GroupNorm(8, out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.dropout = nn.Dropout(dropout)

        # time embedding из размера time_emb_dim -> out_channels
        self.time_mlp = nn.Linear(time_emb_dim, out_channels)

        # Скип-проекция, если число каналов меняется
        self.shortcut = (
            nn.Conv2d(in_channels, out_channels, 1)
            if in_channels != out_channels
            else nn.Identity()
        )

    def forward(self, x, t_emb):
        # Нормализация + нелинейность
        h = self.norm1(x)
        h = torch.relu(h)
        h = self.conv1(h)

        # Добавляем time embedding к каждому каналу
        # t_emb: [B,out_channels] -> [B,out_channels,1,1] -> broadcast
        h += self.time_mlp(torch.relu(t_emb))[:, :, None, None]

        # Вторая часть Residual-сети
        h = self.norm2(h)
        h = torch.relu(h)
        h = self.dropout(h)
        h = self.conv2(h)

        # Skip connection
        return h + self.shortcut(x)


# SELF-ATTENTION
# Добавляет глобальный контекст
class SelfAttention(nn.Module):
    """
    U-Net обучается учитывать не только локальные пиксели (свертки),
    но и глобальные связи по изображению
    """
    def __init__(self, channels):
        super().__init__()
        # GroupNorm помогает стабилизировать обучение
        self.norm = nn.GroupNorm(8, channels)

        # Генерация Query, Key, Value на каждом пикселе
        self.q = nn.Conv2d(channels, channels, 1)
        self.k = nn.Conv2d(channels, channels, 1)
        self.v = nn.Conv2d(channels, channels, 1)

        # Финальная линейная проекция
        self.proj_out = nn.Conv2d(channels, channels, 1)

    def forward(self, x):
        B, C, H, W = x.shape

        # Normalize
        h = self.norm(x)

        # Получение Q, K, V
        q = self.q(h).reshape(B, C, H * W)  # [B,C,N]
        k = self.k(h).reshape(B, C, H * W)  # [B,C,N]
        v = self.v(h).reshape(B, C, H * W)  # [B,C,N]
        N = H * W

        # Скалярное произведение Q^T * K -> матрица внимания [B, N, N]
        attn = torch.bmm(q.permute(0, 2, 1), k) * (C**-0.5)
        attn = torch.softmax(attn, dim=-1)

        # Применяем attention к V
        out = torch.bmm(v, attn.permute(0, 2, 1))
        out = out.reshape(B, C, H, W)
        out = self.proj_out(out)

        # Проекция и skip connection
        return x + out


# Основная модель, предсказывает шум ε
class UNet(nn.Module):
    """
    Общая структура:
            x
            ↓
        [Encoder]
            ↓
        [Bottleneck + Attention]
            ↓
        [Decoder + Skip Connections]
            ↓
           ε_pred

    Вход:  x_t  - зашумлённое изображение
           t    - шаг диффузии

    Выход: ε_pred - предсказанный шум
    """
    def __init__(self, img_channels=3, base_channels=64, time_emb_dim=256):
        super().__init__()
        # 1. Time embedding MLP
        self.time_mlp = nn.Sequential(
            SinusoidalPositionEmbeddings(time_emb_dim),
            nn.Linear(time_emb_dim, time_emb_dim * 4),
            nn.ReLU(),
            nn.Linear(time_emb_dim * 4, time_emb_dim),
        )

        # 2. ENCODER
        self.conv_in = nn.Conv2d(img_channels, base_channels, 3, padding=1)
        # 32×32 -> 32×32
        self.down1 = ResidualBlock(base_channels, base_channels * 2, time_emb_dim)
        # 32×32 -> 32×32
        self.down2 = ResidualBlock(base_channels * 2, base_channels * 4, time_emb_dim)
        # 32×32 -> 16×16 (downsample)
        self.downsample = nn.Conv2d(base_channels * 4, base_channels * 4, 4, 2, 1)

        # 3. BOTTLENECK
        self.mid_block1 = ResidualBlock(
            base_channels * 4, base_channels * 4, time_emb_dim
        )
        self.mid_attn = SelfAttention(base_channels * 4)
        self.mid_block2 = ResidualBlock(
            base_channels * 4, base_channels * 4, time_emb_dim
        )

        # 4. DECODER
        self.upsample = nn.ConvTranspose2d(
            base_channels * 4, base_channels * 4, 4, 2, 1
        )  # # 16×16 -> 32×32
        # Skip со слиянием каналов: up -> concat -> residual
        self.up1 = ResidualBlock(base_channels * 8, base_channels * 2, time_emb_dim)
        self.up2 = ResidualBlock(base_channels * 4, base_channels, time_emb_dim)

        # Финальная свёртка -> 3 канала (RGB)
        self.conv_out = nn.Conv2d(base_channels, img_channels, 1)

    def forward(self, x, t):
        # time embedding для t
        t_emb = self.time_mlp(t)

        # Encoder
        x1 = self.conv_in(x)
        x2 = self.down1(x1, t_emb)
        x3 = self.down2(x2, t_emb)
        x4 = self.downsample(x3)

        # Bottleneck
        mid = self.mid_block1(x4, t_emb)
        mid = self.mid_attn(mid)
        mid = self.mid_block2(mid, t_emb)

        # Decoder
        up = self.upsample(mid)
        up = torch.cat((up, x3), dim=1)   # skip connection
        up = self.up1(up, t_emb)
        up = torch.cat((up, x2), dim=1)   # skip connection
        up = self.up2(up, t_emb)

        # Выход модели - предсказанный шум ε
        out = self.conv_out(up)
        return out
