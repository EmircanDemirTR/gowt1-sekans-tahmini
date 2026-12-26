"""Doğrulama karelerinden gizli sıralı görsel tahmin sayfasını hazırlar ve tahminleri kaydeder."""

import random
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from dataset import SEED, SEQUENCES, build_split, frame_keys, read_raw, read_table, write_table

FRAMES_PER_SEQUENCE = 5
OUTPUTS = Path("outputs")
GUESSES = Path("visual_guess.csv")
DISPLAY_RANGE = (0, 100)


def choose_frames() -> tuple[list[tuple[str, int]], list[tuple[str, int]]]:
    """Geliştirmeden birer etiketli örnek, doğrulamadan karışık sıralı on kare seçer."""
    split = build_split() if not Path("split.csv").exists() else read_table("split.csv")
    rng = random.Random(SEED)
    pick = lambda group, sequence, n: rng.sample(
        [key for key in frame_keys(split, group) if key[0] == sequence], n)
    examples = [pick("train", s, 1)[0] for s in SEQUENCES]
    hidden = [key for s in SEQUENCES for key in pick("val", s, FRAMES_PER_SEQUENCE)]
    rng.shuffle(hidden)
    return examples, hidden


def draw_sheet() -> None:
    OUTPUTS.mkdir(exist_ok=True)
    examples, hidden = choose_frames()
    figure, axes = plt.subplots(3, 5, figsize=(15, 9.6), layout="constrained")
    for ax in axes.flat:
        ax.axis("off")
    low, high = DISPLAY_RANGE
    for ax, key in zip(axes[0], examples):
        ax.imshow(read_raw(*key), cmap="gray", vmin=low, vmax=high)
        ax.set_title(f"Örnek: Sekans {key[0]}", fontweight="bold")
    for number, (ax, key) in enumerate(zip(axes[1:].flat, hidden), 1):
        ax.imshow(read_raw(*key), cmap="gray", vmin=low, vmax=high)
        ax.set_title(f"Kare {number}")
    figure.suptitle(f"Tüm karelerde gösterim aralığı {low}–{high}")
    figure.savefig(OUTPUTS / "gorsel_tahmin_sayfasi.png", dpi=110)


def record(guesses: list[str]) -> None:
    """On tahmini (01 veya 02) kare sırasıyla kaydeder. Var olan kaydın üzerine yazmaz."""
    _, hidden = choose_frames()
    if len(guesses) != len(hidden) or not set(guesses) <= set(SEQUENCES):
        raise SystemExit("Kare sırasıyla on tahmin gerekli: 01 veya 02.")
    if GUESSES.exists():
        raise SystemExit(f"{GUESSES} zaten var, tahminler değiştirilmedi.")
    write_table(pd.DataFrame([
        {"order": n, "sequence": s, "frame": f, "guess": guess, "correct": int(guess == s)}
        for n, ((s, f), guess) in enumerate(zip(hidden, guesses), 1)
    ]), GUESSES)


if __name__ == "__main__":
    record(sys.argv[1:]) if len(sys.argv) > 1 else draw_sheet()
