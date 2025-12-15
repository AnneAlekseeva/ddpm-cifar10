import os
import csv
import time
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import pandas as pd
from tqdm import tqdm
from torch.utils.tensorboard import SummaryWriter
import yaml

from src.data.cifar10 import load_datasets
from src.models.unet import UNet
from src.models.ema import EMA
from src.diffusion.forward import q_sample, predict_x0_from_eps
from src.diffusion.schedules import make_beta_schedule, compute_alphas
from src.training.seed import set_seed
from src.training.evaluate import psnr


# 1. ФУНКЦИЯ ПОТЕРЬ
def compute_loss(model, x0, alphas_cumprod):
    """
    Вычисляет L_simple = E[||ε - ε_θ(x_t, t)||^2]
    """
    device = next(model.parameters()).device
    B = x0.shape[0]
    # выбираем случайный шаг t для каждого изображения
    t = torch.randint(0, len(alphas_cumprod), (B,), device=device).long()
    # создаём случайный шум ε
    noise = torch.randn_like(x0)
    # создаём зашумлённую картинку x_t по формуле диффузии
    x_t = q_sample(x0, t, alphas_cumprod, noise)
    # модель пытается предсказать этот шум
    eps_pred = model(x_t, t)
    # считаем MSE: насколько наш предсказанный шум отличается от настоящего
    loss = F.mse_loss(eps_pred, noise)
    return loss


# 2. ЭПОХА ОБУЧЕНИЯ / ВАЛИДАЦИИ
def train_epoch(model, dataloader, optimizer, ema, alphas_cumprod, device):
    model.train()
    '''
    Каждый шаг:
        берём батч картинок,
        считаем loss,
        делаем backward(),
        обновляем веса,
        обновляем EMA.
    '''
    total_loss = 0.0
    for x, _ in tqdm(dataloader, desc="Train", leave=False):
        x = x.to(device)
        loss = compute_loss(model, x, alphas_cumprod)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        ema.update()
        total_loss += loss.item()
        '''
        EMA обновляется после каждого шага оптимизатора
        возвращается средняя потеря за эпоху
        '''
    return total_loss / len(dataloader)


@torch.no_grad()
def validate_epoch(model, dataloader, alphas_cumprod, device):
    # работает также, только не обучаем, просто считаем loss
    model.eval()
    total_loss = 0.0
    for x, _ in tqdm(dataloader, desc="Val", leave=False):
        x = x.to(device)
        loss = compute_loss(model, x, alphas_cumprod)
        total_loss += loss.item()
    return total_loss / len(dataloader)


# 3. ГЛАВНЫЙ ЦИКЛ ОБУЧЕНИЯ
def train_ddpm(
    epochs=500,
    batch_size=64,
    lr=2e-4,
    beta_ema=0.9999,
    device="cuda" if torch.cuda.is_available() else "cpu",
):
    set_seed(42)
    print(f"Using device: {device}")

    # 1. ДАННЫЕ
    train_loader, val_loader = load_datasets(batch_size=batch_size, num_workers=0)

    # 2. МОДЕЛЬ, EMA, ОПТИМИЗАТОР
    model = UNet(img_channels=3, base_channels=64).to(device)
    ema = EMA(model, beta=beta_ema)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=epochs,  # по эпохам
        eta_min=1e-6   # минимальный lr
        )   


    # 3. КОЭФФИЦИЕНТЫ (Создаём β-расписание и считаем ᾱₜ)
    betas = make_beta_schedule("cosine", 1000)
    alphas_cumprod = compute_alphas(betas)["alphas_cumprod"].to(device)

    # 4. ЛОГИРОВАНИЕ (TensorBoard + CSV)
    run_id = time.strftime("%Y-%m-%d_%H-%M-%S")
    writer = SummaryWriter(log_dir=f"experiments/logs/{run_id}")
    os.makedirs("experiments/checkpoints", exist_ok=True)
    os.makedirs("experiments", exist_ok=True)

    csv_path = "experiments/runs.csv"

    # Создаём CSV, если его нет
    if not os.path.exists(csv_path) or os.stat(csv_path).st_size == 0:
        with open(csv_path, "w", newline="") as f:
            writer_csv = csv.writer(f)
            writer_csv.writerow(["epoch", "train_loss", "val_loss", "psnr_val"])

    # 5. ЦИКЛ ОБУЧЕНИЯ
    best_val_loss = float("inf")
    
    # Early Stopping
    early_stop_cfg = {
        "enabled": True,
        "min_epoch": 50,
        "patience": 20,
        "min_delta": 1e-4,
    }

    early_stop_counter = 0
    best_val_loss_es = float("inf")

    for epoch in range(1, epochs + 1):
        print(f"\nEpoch {epoch}/{epochs}")
        # ОБУЧЕНИЕ
        train_loss = train_epoch(model, train_loader, optimizer, ema, alphas_cumprod, device)

        # ВАЛИДАЦИЯ ЧЕРЕЗ EMA-веса
        ema.apply_shadow()
        val_loss = validate_epoch(model, val_loader, alphas_cumprod, device)

        # PSNR на валидации
        x_val, _ = next(iter(val_loader))
        x_val = x_val.to(device)
        B = x_val.shape[0]
        t = torch.randint(0, len(alphas_cumprod), (B,), device=device).long()
        noise = torch.randn_like(x_val)
        x_t = q_sample(x_val, t, alphas_cumprod, noise)
        eps_pred = model(x_t, t)
        x0_hat = predict_x0_from_eps(x_t, t, eps_pred, alphas_cumprod)
        psnr_val = psnr(x_val, x0_hat).item()
        ema.restore()

        print(f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | PSNR: {psnr_val:.2f} dB")

        # EARLY STOPPING LOGIC
        if early_stop_cfg["enabled"] and epoch >= early_stop_cfg["min_epoch"]:
            # проверяем, есть ли реальное улучшение
            if val_loss < best_val_loss_es - early_stop_cfg["min_delta"]:
                best_val_loss_es = val_loss
                early_stop_counter = 0
            else:
                early_stop_counter += 1
                print(
                    f"[EarlyStopping] No improvement for "
                    f"{early_stop_counter}/{early_stop_cfg['patience']} epochs"
                )

            # если превысили patience, то останавливаем обучение
            if early_stop_counter >= early_stop_cfg["patience"]:
                print(
                    f"\n[EarlyStopping] Training stopped at epoch {epoch}. "
                    f"Validation loss plateaued."
                )
                torch.save(
                    model.state_dict(),
                    "experiments/checkpoints/early_stop.pt"
                )               
                break

        # LOGGING
        writer.add_scalar("Loss/train", train_loss, epoch)
        writer.add_scalar("Loss/val", val_loss, epoch)
        writer.add_scalar("EarlyStopping/counter", early_stop_counter, epoch)
        writer.add_scalar("Metrics/PSNR_val", psnr_val, epoch)

        # CSV LOG
        with open(csv_path, "a", newline="") as f:
            writer_csv = csv.writer(f)
            writer_csv.writerow([epoch, train_loss, val_loss, psnr_val])

        scheduler.step()

        # CHECKPOINTS
        torch.save(model.state_dict(), "experiments/checkpoints/last.pt")
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), "experiments/checkpoints/best.pt")
            print("Saved new best model!")

    writer.close()

    # 6. ПОСТРОЕНИЕ ГРАФИКА
    try:
        df = pd.read_csv(csv_path)

        # Проверяем наличие колонок
        required_cols = {"epoch", "train_loss", "val_loss"}
        if required_cols.issubset(df.columns):
            plt.figure(figsize=(7, 5))
            plt.plot(df["epoch"], df["train_loss"], label="Train Loss", linewidth=2)
            plt.plot(df["epoch"], df["val_loss"], label="Val Loss", linewidth=2)
            plt.xlabel("Epoch")
            plt.ylabel("Loss")
            plt.title("Train vs Validation Loss")
            plt.legend()
            plt.grid(alpha=0.3)
            os.makedirs("reports/figures", exist_ok=True)
            plt.savefig("reports/figures/loss_curve.png", bbox_inches="tight")
            print("Saved loss curve to reports/figures/loss_curve.png")
        else:
            print("CSV найден, но не содержит нужные колонки, пропускаем построение графика.")
    except Exception as e:
        print(f"Не удалось построить график: {e}")

    # 7. СОХРАНЯЕМ КОНФИГ ОБУЧЕНИЯ
    config = {
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "beta_ema": beta_ema,
        "device": device,
        "scheduler": "cosine",
        "T": len(alphas_cumprod),
        "optimizer": "AdamW",
        "loss": "MSE (noise prediction)",
    }

    with open("experiments/best_config.yaml", "w") as f:
        yaml.dump(config, f, sort_keys=False)

    print("\nTraining complete! Logs and metrics saved.")


# 4. ТОЧКА ВХОДА
if __name__ == "__main__":
    train_ddpm(epochs=500, batch_size=64, device="cuda")
