"""B yönteminin tahmin tarafı. Mimari ve yama düzeni UNet_Starter.ipynb ile aynıdır."""

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

PATCH = 256
BATCH = 8
FOREGROUND = 0.5
WEIGHTS = Path("best_model.pth")


def block(inputs: int, outputs: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, 3, padding=1, bias=False), nn.BatchNorm2d(outputs), nn.ReLU(),
        nn.Conv2d(outputs, outputs, 3, padding=1, bias=False), nn.BatchNorm2d(outputs), nn.ReLU())


class UNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.ModuleList([block(a, b) for a, b in [(1, 16), (16, 32), (32, 64), (64, 128)]])
        self.pool = nn.MaxPool2d(2)
        self.bridge = block(128, 256)
        sizes = [128, 64, 32, 16]
        self.up = nn.ModuleList([nn.ConvTranspose2d(2 * b, b, 2, 2) for b in sizes])
        self.decoder = nn.ModuleList([block(2 * b, b) for b in sizes])
        self.out = nn.Conv2d(16, 1, 1)

    def forward(self, x):
        skips = []
        for encoder in self.encoder:
            x = encoder(x)
            skips.append(x)
            x = self.pool(x)
        x = self.bridge(x)
        for up, decoder, skip in zip(self.up, self.decoder, reversed(skips)):
            x = decoder(torch.cat([up(x), skip], 1))
        return self.out(x)


class Segmenter:
    """Seçilen ağırlıklarla tam karenin ikili maskesini üretir."""

    def __init__(self, limits: tuple[float, float], device: str | None = None, weights: Path = WEIGHTS):
        self.low, self.high = limits
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model = UNet()
        self.model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        self.model.to(self.device, memory_format=torch.channels_last).eval()

    @torch.inference_mode()
    def __call__(self, image: np.ndarray) -> np.ndarray:
        height, width = image.shape
        padded = np.pad(image, ((0, -height % PATCH), (0, -width % PATCH)), mode="edge")
        rows, cols = padded.shape[0] // PATCH, padded.shape[1] // PATCH
        unit = ((torch.from_numpy(padded).float() - self.low) / (self.high - self.low)).clamp(0, 1)
        patches = unit.reshape(rows, PATCH, cols, PATCH).transpose(1, 2).reshape(-1, 1, PATCH, PATCH)
        parts = []
        for start in range(0, len(patches), BATCH):
            batch = patches[start:start + BATCH].to(self.device, memory_format=torch.channels_last)
            parts.append((self.model(batch).sigmoid() >= FOREGROUND).cpu())
        mask = torch.cat(parts).reshape(rows, cols, PATCH, PATCH).transpose(1, 2).reshape(padded.shape)
        return mask.numpy()[:height, :width]


def training_config(seed: int) -> dict:
    """Eğitim defterinin nihai çalışmada yazdığı ayarlar."""
    return json.loads(Path("final", str(seed), "config.json").read_text(encoding="utf-8"))
