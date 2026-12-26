"""Grafiklerde ortak renkler, sayı biçimi ve kayıt."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter

FIGURES = Path("figures")   # Yalnız sayısal grafikler. GitHub'a gider.
OUTPUTS = Path("outputs")   # Veri seti görüntüsü içeren şekiller. Yalnız özel teslimde.
SEQUENCE_COLORS = {"01": "#257de0", "02": "#f47230"}
METHOD_COLORS = {"A": "#00907a", "B": "#6a4ce2"}
METHOD_NAMES = {"A": "A · klasik", "B": "B · U-Net"}
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"

FEATURE_NAMES = {
    "mean": "Ortalama", "median": "Medyan", "std": "Standart sapma", "min": "Minimum", "max": "Maksimum",
    "skewness": "Çarpıklık", "kurtosis": "Basıklık", "entropy": "Entropi",
    "area": "Alan", "perimeter": "Çevre", "circularity": "Dairesellik", "eccentricity": "Dış merkezlik",
    "solidity": "Doluluk", "major_axis": "Büyük eksen", "minor_axis": "Küçük eksen", "axis_ratio": "Eksen oranı",
    "contrast": "Kontrast", "dissimilarity": "Farklılık", "homogeneity": "Homojenlik", "energy": "Enerji",
    "asm": "ASM", "correlation": "Korelasyon", "joint_entropy": "Ortak entropi",
    "max_probability": "En yüksek olasılık",
}
STAT_NAMES = {"mean": "ort.", "std": "ss", "median": "medyan"}


def turkish_name(feature: str) -> str:
    if feature in FEATURE_NAMES:
        return FEATURE_NAMES[feature]
    base, stat = feature.rsplit("_", 1)
    return f"{FEATURE_NAMES[base]} ({STAT_NAMES[stat]})"


def number(value: float, digits: int = 2) -> str:
    """Ondalık virgüllü gösterim. Tanımsız değer NA yazılır."""
    if value is None or not np.isfinite(value):
        return "NA"
    return f"{value:.{digits}f}".replace(".", ",").replace("-", "−")


def comma_axis(axis, digits: int) -> None:
    axis.set_major_formatter(FuncFormatter(lambda v, _: number(v, digits)))


def use_style() -> None:
    plt.rcParams.update({
        "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "text.color": INK, "axes.labelcolor": INK,
        "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": "#b5b5b5", "axes.spines.top": False,
        "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.axisbelow": True, "legend.frameon": False, "figure.constrained_layout.use": True,
        "savefig.dpi": 200, "lines.linewidth": 1.8,
    })


def save(figure, name: str, contains_images: bool = False) -> None:
    folder = OUTPUTS if contains_images else FIGURES
    folder.mkdir(exist_ok=True)
    figure.savefig(folder / name)
