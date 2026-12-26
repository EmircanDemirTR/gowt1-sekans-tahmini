"""İkili maskeden tek tek çekirdeklere: temizleme, ayırma ve sınır kuralı. A ve B aynı kodu kullanır."""

from dataclasses import dataclass

import cv2
import numpy as np
from scipy import ndimage as ndi
from skimage.morphology import local_maxima, reconstruction
from skimage.segmentation import watershed

EIGHT_NEIGHBOURS = np.ones((3, 3), dtype=int)


@dataclass(frozen=True)
class PostProcess:
    """Sıra: delik doldurma, closing, delik doldurma, opening, alan filtresi, watershed, alan filtresi."""
    fill_holes: bool = False
    closing_size: int = 0
    opening_size: int = 0
    min_area: int = 50
    watershed_depth: float = 0.0  # 0 ise watershed yok. Tepelerin en az bu kadar piksel ayrışması gerekir.


def label(mask: np.ndarray) -> np.ndarray:
    return cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)[1]


def fill_holes(mask: np.ndarray) -> np.ndarray:
    """Kenara 4 komşulukla ulaşamayan arka plan bölgelerini doldurur."""
    outside = np.pad(mask.astype(np.uint8), 1)
    cv2.floodFill(outside, None, (0, 0), 2)
    return outside[1:-1, 1:-1] != 2


def drop_small(labels: np.ndarray, min_area: int) -> np.ndarray:
    keep = np.bincount(labels.ravel()) >= min_area
    keep[0] = False
    new_ids = np.cumsum(keep)
    new_ids[~keep] = 0
    return new_ids[labels]


def _morph(mask: np.ndarray, operation: int, size: int) -> np.ndarray:
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    return cv2.morphologyEx(mask.astype(np.uint8), operation, kernel) > 0


def split_touching(labels: np.ndarray, depth: float) -> np.ndarray:
    """Uzaklık haritasında aralarındaki boyun, tepelerden en az `depth` piksel sığ olan parçaları ayırır."""
    result = np.zeros_like(labels)
    count = 0
    for number, box in enumerate(ndi.find_objects(labels), 1):
        # Bir piksellik pay, kutu kenarındaki uzaklıkların da arka plana ölçülmesini sağlar.
        mask = np.pad(labels[box] == number, 1)
        distance = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        # `depth` pikselden küçük dalgalanmalar yeniden kurulumla düzleşir. Her düzlük tek işaretçidir.
        plateau = reconstruction(np.maximum(distance - depth, 0), distance)
        markers, parts = ndi.label(local_maxima(plateau) & mask, structure=EIGHT_NEIGHBOURS)
        if parts > 1:
            pieces = watershed(-distance, markers, mask=mask, connectivity=2)[1:-1, 1:-1]
        else:
            pieces, parts = mask[1:-1, 1:-1].astype(labels.dtype), 1
        inside = pieces > 0
        result[box][inside] = pieces[inside] + count
        count += parts
    return result

def clean_mask(mask: np.ndarray, config: PostProcess) -> np.ndarray:
    """Alan filtresinden önceki morfolojik adımlar."""
    if config.fill_holes:
        mask = fill_holes(mask)
    if config.closing_size:
        mask = _morph(mask, cv2.MORPH_CLOSE, config.closing_size)
        if config.fill_holes:
            mask = fill_holes(mask)
    if config.opening_size:
        mask = _morph(mask, cv2.MORPH_OPEN, config.opening_size)
    return mask


def label_objects(cleaned: np.ndarray, config: PostProcess) -> np.ndarray:
    """Temizlenmiş maskeyi alan sınırı ve gerekirse watershed ile 1..n numaralı nesnelere ayırır."""
    labels = drop_small(label(cleaned), config.min_area)
    if config.watershed_depth and labels.any():
        labels = drop_small(split_touching(labels, config.watershed_depth), config.min_area)
    return labels


def extract_objects(mask: np.ndarray, config: PostProcess) -> np.ndarray:
    """İkili maskeyi kare içinde 1..n numaralı nesne etiketlerine çevirir."""
    return label_objects(clean_mask(mask, config), config)


def border_ids(labels: np.ndarray) -> np.ndarray:
    """Görüntü kenarına değen nesnelerin kimlikleri."""
    edges = np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]])
    return np.unique(edges[edges > 0])
