import torch
from src.models.unet import UNet


def test_unet_output_shape():
    model = UNet(img_channels=3, base_channels=32)
    x = torch.randn(4, 3, 32, 32)
    t = torch.randint(0, 1000, (4,))
    with torch.no_grad():
        out = model(x, t)
    assert out.shape == x.shape, f"Expected {x.shape}, got {out.shape}"
    assert torch.isfinite(out).all()
