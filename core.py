from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from PIL import Image

SIZE = 128
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def load(path):
    img = Image.open(path).convert("RGB").resize((SIZE, SIZE))
    return torch.from_numpy(np.array(img, dtype=np.float32) / 255).permute(2, 0, 1)


class AutoEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        ch = [3, 32, 64, 128, 64]
        enc, dec = [], []
        for a, b in zip(ch[:-1], ch[1:]):
            enc += [nn.Conv2d(a, b, 4, 2, 1), nn.ReLU()]
        for a, b in zip(ch[::-1][:-1], ch[::-1][1:]):
            dec += [nn.ConvTranspose2d(a, b, 4, 2, 1), nn.ReLU()]
        dec[-1] = nn.Sigmoid()
        self.net = nn.Sequential(*enc, *dec)

    def forward(self, x):
        return self.net(x)


def score(error_map):
    """Image score: mean of the worst 1% of pixels, so small defects still count."""
    flat = error_map.flatten()
    return flat.topk(max(1, flat.numel() // 100)).values.mean().item()


@torch.no_grad()
def inspect(model, x):
    recon = model(x[None].to(DEVICE))[0].cpu()
    err = ((x - recon) ** 2).mean(0, keepdim=True)
    err = F.avg_pool2d(err[None], 7, 1, 3, count_include_pad=False)[0, 0]
    return recon, err, score(err)
