"""Çekirdek başına 24 öznitelik ve D15 için çekirdek içi normalize doku.

Bütün ölçüler yalnız nesne maskesinin içindeki piksellerden hesaplanır.
"""

import warnings
from dataclasses import dataclass

import cv2
import numpy as np
import pandas as pd
from scipy import stats
from skimage.measure import regionprops

from objects import border_ids

INTENSITY = ("mean", "median", "std", "min", "max", "skewness", "kurtosis", "entropy")
SHAPE = ("area", "perimeter", "circularity", "eccentricity", "solidity", "major_axis", "minor_axis", "axis_ratio")
TEXTURE = ("contrast", "dissimilarity", "homogeneity", "energy", "asm", "correlation", "joint_entropy",
           "max_probability")
NORM_TEXTURE = tuple(f"norm_{name}" for name in TEXTURE)
FEATURES = INTENSITY + SHAPE + TEXTURE
HISTOGRAM_BINS = 256
# 0°, 45°, 90° ve 135° için (satır, sütun) adımları. d uzaklığında çapraz komşu (d, d) kayıktır.
DIRECTIONS = ((0, 1), (-1, 1), (-1, 0), (-1, -1))


@dataclass(frozen=True)
class TextureConfig:
    levels: int = 32
    distance: int = 1


MAIN_TEXTURE = TextureConfig()


def quantize(unit: np.ndarray, levels: int) -> np.ndarray:
    """[0, 1] aralığındaki değerleri q = min(L − 1, ⌊L·x⌋) ile gri düzeye çevirir."""
    return np.minimum(levels - 1, np.floor(levels * unit)).astype(np.int64)


def to_unit(image: np.ndarray, limits: tuple[float, float]) -> np.ndarray:
    low, high = limits
    return np.clip((image.astype(float) - low) / (high - low), 0, 1)


def entropy(probabilities: np.ndarray) -> float:
    p = probabilities[probabilities > 0]
    return float(-(p * np.log2(p)).sum() + 0.0)


def intensity_features(values: np.ndarray, limits: tuple[float, float]) -> dict:
    values = values.astype(float)
    bins = quantize(to_unit(values, limits), HISTOGRAM_BINS)
    constant = values.min() == values.max()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        skewness = np.nan if constant else stats.skew(values, bias=False)
        kurtosis = np.nan if constant else stats.kurtosis(values, fisher=True, bias=False)
    return {"mean": values.mean(), "median": np.median(values), "std": values.std(ddof=0),
            "min": values.min(), "max": values.max(), "skewness": skewness, "kurtosis": kurtosis,
            "entropy": entropy(np.bincount(bins) / len(bins))}


def shape_features(region) -> dict:
    area, perimeter = float(region.area), float(region.perimeter)
    major, minor = float(region.axis_major_length), float(region.axis_minor_length)
    return {"area": area, "perimeter": perimeter,
            "circularity": 4 * np.pi * area / perimeter ** 2 if perimeter else np.nan,
            "eccentricity": float(region.eccentricity), "solidity": float(region.solidity),
            "major_axis": major, "minor_axis": minor, "axis_ratio": major / minor if minor else np.nan}


def glcm(levels_image: np.ndarray, labels: np.ndarray, config: TextureConfig) -> np.ndarray:
    """(nesne, yön, L, L) biçiminde simetrik ve normalize GLCM. Çiftin iki ucu da aynı nesnededir.

    Geçerli çifti olmayan yönün matrisi sıfır kalır.
    """
    count, size = int(labels.max()), config.levels
    height, width = labels.shape
    matrices = np.zeros((count, len(DIRECTIONS), size, size))
    for k, (row_step, col_step) in enumerate(DIRECTIONS):
        dr, dc = row_step * config.distance, col_step * config.distance
        first = np.s_[max(0, -dr):height - max(0, dr), max(0, -dc):width - max(0, dc)]
        second = np.s_[max(0, dr):height - max(0, -dr), max(0, dc):width - max(0, -dc)]
        inside = (labels[first] > 0) & (labels[first] == labels[second])
        index = ((labels[first][inside].astype(np.int64) - 1) * size + levels_image[first][inside]) * size
        pairs = np.bincount(index + levels_image[second][inside], minlength=count * size * size)
        matrices[:, k] = pairs.reshape(count, size, size)
    matrices += matrices.swapaxes(-1, -2)
    totals = matrices.sum(axis=(-1, -2), keepdims=True)
    return np.divide(matrices, totals, out=matrices, where=totals > 0)


def texture_features(levels_image: np.ndarray, labels: np.ndarray, config: TextureConfig) -> pd.DataFrame:
    """Sekiz doku ölçüsünü her yönde hesaplar ve geçerli yönlerin ortalamasını alır."""
    p = glcm(levels_image, labels, config)
    i, j = np.indices((config.levels, config.levels))
    axes = (-1, -2)
    valid = p.sum(axis=axes) > 0
    asm = (p ** 2).sum(axis=axes)
    mean = (p * i).sum(axis=axes)  # Matris simetrik olduğu için iki kenar dağılımı aynıdır.
    variance = (p * i ** 2).sum(axis=axes) - mean ** 2
    covariance = (p * i * j).sum(axis=axes) - mean ** 2
    single_level = np.count_nonzero(p.sum(axis=-1), axis=-1) <= 1
    logs = np.log2(p, out=np.zeros_like(p), where=p > 0)
    measures = {
        "contrast": (p * (i - j) ** 2).sum(axis=axes),
        "dissimilarity": (p * np.abs(i - j)).sum(axis=axes),
        "homogeneity": (p / (1 + (i - j) ** 2)).sum(axis=axes),
        "energy": np.sqrt(asm), "asm": asm,
        "correlation": np.divide(covariance, variance, out=np.full_like(mean, np.nan), where=~single_level),
        "joint_entropy": -(p * logs).sum(axis=axes) + 0.0,
        "max_probability": p.max(axis=axes),
    }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # Hiç geçerli yönü olmayan nesne NA kalır.
        return pd.DataFrame({name: np.nanmean(np.where(valid, values, np.nan), axis=1)
                             for name, values in measures.items()}, columns=TEXTURE)


def object_unit(image: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """D15: her nesnenin piksellerini kendi en küçük ve en büyük değeriyle [0, 1] aralığına taşır."""
    ids = np.arange(1, int(labels.max()) + 1)
    values = image.astype(float)
    low, high = np.full(len(ids) + 1, np.inf), np.full(len(ids) + 1, -np.inf)
    np.minimum.at(low, labels.ravel(), values.ravel())
    np.maximum.at(high, labels.ravel(), values.ravel())
    span = high - low
    inside = labels > 0
    unit = np.zeros_like(values)
    owner = labels[inside]
    unit[inside] = np.divide(values[inside] - low[owner], span[owner],
                             out=np.zeros(len(owner)), where=span[owner] > 0)
    return unit, low[1:], high[1:]


def extract_features(image: np.ndarray, labels: np.ndarray, limits: tuple[float, float],
                     texture: TextureConfig = MAIN_TEXTURE) -> pd.DataFrame:
    """Nesne başına bir satır: kimlik, kutu, 24 öznitelik ve D15 dokusu.

    Kenara değen nesnelerin alanı ve şekli kesiktir. `valid` = 0 olur ve sınıflandırmaya girmezler.
    """
    if not labels.any():
        return pd.DataFrame()
    touching = set(border_ids(labels).tolist())
    rows = []
    for region in regionprops(labels):
        top, left, bottom, right = region.bbox
        rows.append({"object_id": region.label, "bbox_top": top, "bbox_left": left, "bbox_bottom": bottom,
                     "bbox_right": right, "valid": int(region.label not in touching),
                     **intensity_features(image[region.slice][region.image], limits), **shape_features(region)})
    common = texture_features(quantize(to_unit(image, limits), texture.levels), labels, texture)
    unit, low, high = object_unit(image, labels)
    own = texture_features(quantize(unit, MAIN_TEXTURE.levels), labels, MAIN_TEXTURE)
    own[high == low] = np.nan
    own.columns = NORM_TEXTURE
    table = pd.DataFrame(rows)
    # Doku satırları 1..en büyük kimlik sırasındadır. Kimliklerde boşluk varsa yalnız var olanlar alınır.
    present = table["object_id"] - 1
    return pd.concat([table, *(t.iloc[present].reset_index(drop=True) for t in (common, own))], axis=1)


def frame_minmax(image: np.ndarray) -> tuple[np.ndarray, bool]:
    """Kareyi kendi sınırlarıyla [0, 1] aralığına taşır. Sabit kare sıfırlanır ve işaretlenir."""
    low, high = float(image.min()), float(image.max())
    if low == high:
        return np.zeros(image.shape), True
    return (image.astype(float) - low) / (high - low), False


def frame_clahe(image: np.ndarray) -> np.ndarray:
    """Min–maks sürümünü uint8'e yuvarlayıp CLAHE (2,0; 8×8) uygular ve [0, 1] aralığına döndürür."""
    scaled = np.rint(frame_minmax(image)[0] * 255).astype(np.uint8)
    return cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(scaled) / 255.0
