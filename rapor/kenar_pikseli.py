"""Bölüm 4.4'teki kenar ölçümü: çekirdeğin en küçük değerli piksellerinin ne kadarı maske kenarında?

Geliştirmeden sekans başına dokuz kare (043, 049, ..., 091) ve son işlemden geçmiş nesneler kullanılır.
"""

import sys
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage as ndi

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dataset import read_table

EDGE = 3  # piksel
cells = read_table(ROOT / "cells.csv")
for method in ("A", "B"):
    objects, minimum_share, area_share = np.load(ROOT / "outputs" / f"objects_{method}.npz"), [], []
    for sequence in ("01", "02"):
        for frame in range(43, 92, 6):
            labels = objects[f"labels_{sequence}_{frame:03d}"].astype(int)
            raw = cv2.imread(str(ROOT / "Fluo-N2DH-GOWT1" / sequence / f"t{frame:03d}.tif"), cv2.IMREAD_UNCHANGED)
            rows = cells[(cells["method"] == method) & (cells["sequence"] == sequence) & (cells["frame"] == frame)]
            boxes = ndi.find_objects(labels)
            for identity in rows[rows["valid"] == 1]["object_id"].astype(int):
                mask = np.pad(labels[boxes[identity - 1]] == identity, 1)
                values = np.pad(raw[boxes[identity - 1]], 1)
                edge = mask & (ndi.distance_transform_edt(mask) <= EDGE)
                lowest = mask & (values == values[mask].min())
                minimum_share.append((lowest & edge).sum() / lowest.sum())
                area_share.append(edge.sum() / mask.sum())
    print(f"{method}: {len(area_share)} çekirdek, en küçük değerli piksellerin kenardaki payı {np.mean(minimum_share):.2f}, "
          f"kenar şeridinin alandaki payı {np.mean(area_share):.2f}")
