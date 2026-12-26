"""Son işlem ayarlarını iki yöntem için aynı ızgarada ve aynı doğrulama karelerinde karşılaştırır."""

from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from functools import partial
from itertools import product
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from classical import ClassicalConfig, classical_mask
from dataset import positive_ids, read, read_label, read_raw
from objects import PostProcess, clean_mask, label_objects
from seg_metrics import marker_errors, pixel_metrics, ratio

WORKERS = 4
MIDTERM_POST = PostProcess()  # Vizedeki E67: yalnız 50 piksel² alan sınırı.
GRID = [MIDTERM_POST] + [
    PostProcess(True, closing, opening, area, depth)
    for closing, opening, area, depth in product((0, 9, 15), (0, 5), (50, 300), (0.0, 1.5, 3.0))
]
ADAPTIVE_C = (-8, -5)  # A yönteminde vize değeri ve soluk çekirdekler için daha düşük bir fark.


def marker_counts(tra: np.ndarray, labels: np.ndarray) -> dict:
    return {"markers": len(positive_ids(tra)), "objects": int(labels.max()),
            **{name: len(ids) for name, ids in marker_errors(tra, labels).items()}}

def _score_frame(key: tuple[str, int], mask_dir: Path | None) -> list[dict]:
    cv2.setNumThreads(1)
    tra, st = read_label(*key, "TRA"), read_label(*key, "ST") > 0
    if mask_dir is None:
        image = read_raw(*key)
        masks = {c: classical_mask(image, ClassicalConfig(adaptive_c=c)) for c in ADAPTIVE_C}
    else:
        masks = {None: read(mask_dir / key[0] / f"t{key[1]:03d}.png") > 0}
    rows = []
    cleaned = {}  # Yalnız alan veya watershed ayarı değişen satırlar aynı morfoloji çıktısını paylaşır.
    for (c, mask), (index, config) in product(masks.items(), enumerate(GRID)):
        steps = (c, config.fill_holes, config.closing_size, config.opening_size)
        if steps not in cleaned:
            cleaned[steps] = clean_mask(mask, config)
        labels = label_objects(cleaned[steps], config)
        rows.append({"adaptive_c": c, "config": index, "sequence": key[0], "frame": key[1],
                     "st_dice": pixel_metrics(labels > 0, st)["dice"], **marker_counts(tra, labels)})
    return rows


def search(keys: list[tuple[str, int]], mask_dir: Path | None = None) -> pd.DataFrame:
    """İşaret F1 = 2 × temiz / (işaret + nesne). Kaçan ve bölünen işaretler birbirini götürmez.

    Her ayarın F1, ST Dice ve sayım özetini F1'e göre sıralı döndürür.
    """
    with ProcessPoolExecutor(WORKERS) as pool:
        parts = list(pool.map(partial(_score_frame, mask_dir=mask_dir), keys))
    frames = pd.DataFrame([row for part in parts for row in part])
    error = frames["objects"] - frames["markers"]
    frames = frames.assign(abs_error=error.abs(), bias=error)
    rows = []
    for (c, index), group in frames.groupby(["adaptive_c", "config"], dropna=False):
        total = group[["markers", "objects", "clean", "missed", "split_markers", "merged", "spurious"]].sum()
        by_sequence = group.groupby("sequence")[["markers", "objects", "clean"]].sum()
        f1 = {f"f1_{s}": ratio(2 * r["clean"], r["markers"] + r["objects"]) for s, r in by_sequence.iterrows()}
        rows.append({"adaptive_c": c, **asdict(GRID[index]), "midterm": GRID[index] == MIDTERM_POST and c != ADAPTIVE_C[1],
                     "marker_f1": ratio(2 * total["clean"], total["markers"] + total["objects"]), **f1,
                     "st_dice": group["st_dice"].mean(), "mae": group["abs_error"].mean(),
                     "bias": group["bias"].mean(), **total.astype(int)})
    return pd.DataFrame(rows).sort_values(["marker_f1", "st_dice"], ascending=False, ignore_index=True)
