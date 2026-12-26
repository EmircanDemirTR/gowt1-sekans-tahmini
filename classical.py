"""A yöntemi: vizede doğrulama karelerinde seçilen E67 işlem hattının ikili maskesi."""

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class ClassicalConfig:
    """Varsayılanlar vizedeki final_pipeline.json ile aynı (kilit commit'i 2b75459)."""
    clahe_clip: float = 2.0
    clahe_grid: tuple[int, int] = (8, 8)
    gaussian_size: int = 5
    adaptive_block: int = 151
    adaptive_c: int = -8
    closing_size: int = 5
    closing_iterations: int = 1


def classical_mask(image: np.ndarray, config: ClassicalConfig = ClassicalConfig()) -> np.ndarray:
    """CLAHE, Gaussian, adaptif Gaussian eşik ve closing sonrasındaki ön plan (bool)."""
    enhanced = cv2.createCLAHE(config.clahe_clip, config.clahe_grid).apply(image)
    smooth = cv2.GaussianBlur(enhanced, (config.gaussian_size,) * 2, sigmaX=0)
    binary = cv2.adaptiveThreshold(smooth, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY,
                                   config.adaptive_block, config.adaptive_c)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (config.closing_size,) * 2)
    return cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=config.closing_iterations) > 0
