import torch
import matplotlib.pyplot as plt
from torchvision.utils import make_grid
from torchvision import transforms

from src.data.cifar10 import load_datasets, inverse_normalize
from src.diffusion.schedules import make_beta_schedule, compute_alphas
from src.diffusion.forward import q_sample

def main():
    train_loader, _ = load_datasets(batch_size=1, mini_mode=False, img_size=32, num_workers=0)
    x0, _ = next(iter(train_loader))
    x0 = x0.to(torch.float32)

    betas = make_beta_schedule("cosine", 1000)
    coefs = compute_alphas(betas)
    alphas_cumprod = coefs["alphas_cumprod"]

    t_values = torch.tensor([0, 50, 200, 500, 999])
    imgs = []

    for t in t_values:
        xt = q_sample(x0, torch.tensor([t]), alphas_cumprod)
        imgs.append(inverse_normalize(xt.squeeze(0)))

    grid = make_grid(imgs, nrow=len(imgs))
    plt.figure(figsize=(10, 3))
    plt.imshow(grid.permute(1, 2, 0).cpu())
    plt.axis("off")
    plt.title("Прогресс деградации по шагам t = [0, 50, 200, 500, 999]")
    plt.show()

if __name__ == "__main__":
    main()
