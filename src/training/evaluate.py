import torch
import torch.nn.functional as F

def psnr(img1, img2, eps=1e-8):
    """Peak Signal-to-Noise Ratio (в dB)."""
    mse = F.mse_loss(img1, img2)
    if mse == 0:
        return torch.tensor(100.0)
    return 20 * torch.log10(1.0 / torch.sqrt(mse + eps))