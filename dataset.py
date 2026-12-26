"""Kare envanteri, ortak zaman blokları, iz kesişimi ve GT kapsamı."""

from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage as ndi

DATA_DIR = Path("Fluo-N2DH-GOWT1")
SEED = 9006 + 2026
SEQUENCES = ("01", "02")
FRAME_COUNT = 92
SPLITS = ("train", "val", "test")
GT_MARGIN = 20  # Yerel GT bölgesinin işaretli çekirdek çevresindeki payı (piksel).

# Vizede selected_frames.csv ile sabitlenen kareler (sekans, vize grubu).
MIDTERM_FRAMES = {
    ("01", "geliştirme"): (1, 3, 42, 45, 46, 47, 64, 66, 72, 89),
    ("01", "doğrulama"): (9, 10, 30, 57, 81),
    ("02", "test"): (0, 1, 2, 3, 4, 12, 13, 14, 15, 16, 87, 88, 89, 90, 91),
}


def split_of(frame: int) -> str:
    if frame <= 16:
        return "test"
    if 22 <= frame <= 37:
        return "val"
    if frame >= 43:
        return "train"
    return "buffer"


def raw_path(sequence: str, frame: int) -> Path:
    return DATA_DIR / sequence / f"t{frame:03d}.tif"


def label_path(sequence: str, frame: int, kind: str) -> Path:
    folder, name = {"GT": ("GT/SEG", "man_seg"), "ST": ("ST/SEG", "man_seg"),
                    "TRA": ("GT/TRA", "man_track")}[kind]
    return DATA_DIR / f"{sequence}_{folder}" / f"{name}{frame:03d}.tif"


def read(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.array(image)


def read_raw(sequence: str, frame: int) -> np.ndarray:
    return read(raw_path(sequence, frame))


def read_label(sequence: str, frame: int, kind: str) -> np.ndarray | None:
    path = label_path(sequence, frame, kind)
    return read(path) if path.exists() else None


def positive_ids(labels: np.ndarray) -> np.ndarray:
    return np.unique(labels[labels > 0])


def without_gt(labels: np.ndarray, gt: np.ndarray) -> np.ndarray:
    """GT/SEG nesnesiyle hiç örtüşmeyen TRA veya ST kimlikleri."""
    return np.setdiff1d(positive_ids(labels), np.unique(labels[(labels > 0) & (gt > 0)]))


def fully_annotated(gt: np.ndarray, tra: np.ndarray, st: np.ndarray) -> bool:
    """TRA ve ST'de görülen her nesnenin ayrı bir GT karşılığı varsa kare tam işaretlidir."""
    for labels in (tra, st):
        if not gt.any() or len(without_gt(labels, gt)):
            return False
        partners = [np.bincount(gt[(labels == i) & (gt > 0)]).argmax() for i in positive_ids(labels)]
        if len(set(partners)) < len(partners):
            return False
    return True


def _inventory_row(key: tuple[str, int]) -> dict:
    sequence, frame = key
    image, tra, gt, st = (read_raw(*key), *(read_label(*key, kind) for kind in ("TRA", "GT", "ST")))
    if tra is None or st is None or not image.shape == tra.shape == st.shape:
        raise ValueError(f"{sequence}/t{frame:03d}: ST veya TRA eksik ya da boyutu farklı.")
    return {
        "sequence": sequence, "frame": frame, "label": SEQUENCES.index(sequence),
        "split": split_of(frame), "height": image.shape[0], "width": image.shape[1],
        "dtype": str(image.dtype), "min": int(image.min()), "max": int(image.max()),
        "gt_seg": int(gt is not None), "st_seg": 1, "tra": 1,
        "tra_count": len(positive_ids(tra)), "st_count": len(positive_ids(st)),
        "gt_count": 0 if gt is None else len(positive_ids(gt)),
        "gt_coverage": "yok" if gt is None else "tam" if fully_annotated(gt, tra, st) else "kısmi",
        "midterm": next((name for (seq, name), used in MIDTERM_FRAMES.items()
                         if seq == sequence and frame in used), ""),
    }


def build_split() -> pd.DataFrame:
    for sequence in SEQUENCES:
        found = sorted(int(p.stem[1:]) for p in (DATA_DIR / sequence).glob("t[0-9][0-9][0-9].tif"))
        if found != list(range(FRAME_COUNT)):
            raise ValueError(f"Sekans {sequence} için 000–091 kareleri bekleniyordu, {len(found)} kare var.")
    keys = [(s, i) for s in SEQUENCES for i in range(FRAME_COUNT)]
    with ThreadPoolExecutor() as pool:
        return pd.DataFrame(pool.map(_inventory_row, keys))


def read_table(path: str | Path) -> pd.DataFrame:
    """Sekans kodundaki baştaki sıfırı koruyarak CSV okur."""
    return pd.read_csv(path, dtype={"sequence": str}, keep_default_na=True)


def write_table(table: pd.DataFrame, path: str | Path) -> None:
    table.to_csv(path, index=False, encoding="utf-8", lineterminator="\n", float_format="%.10g", na_rep="NA")


def frame_keys(split: pd.DataFrame, *groups: str) -> list[tuple[str, int]]:
    rows = split[split["split"].isin(groups)]
    return list(zip(rows["sequence"], rows["frame"].astype(int)))


def track_ids(split: pd.DataFrame, sequence: str, group: str) -> set[int]:
    frames = split[(split["sequence"] == sequence) & (split["split"] == group)]["frame"]
    return {int(i) for frame in frames for i in positive_ids(read_label(sequence, frame, "TRA"))}


def track_overlap(split: pd.DataFrame) -> pd.DataFrame:
    """Blok çiftlerinin paylaştığı TRA kimliklerini sekans içinde sayar."""
    rows = []
    for sequence in SEQUENCES:
        ids = {group: track_ids(split, sequence, group) for group in SPLITS}
        for first, second in combinations(SPLITS, 2):
            shared = ids[first] & ids[second]
            rows.append({"sequence": sequence, "first": first, "second": second,
                         "first_tracks": len(ids[first]), "second_tracks": len(ids[second]),
                         "shared_tracks": len(shared)})
    return pd.DataFrame(rows)


def gt_region(gt: np.ndarray, tra: np.ndarray, st: np.ndarray) -> np.ndarray:
    """GT kapsamı doğrulanan pikseller.

    Kare tam işaretliyse tümü kullanılır. Değilse bölge, işaretli çekirdeklerin GT_MARGIN piksel
    çevresidir ve GT'si olmayan bir nesneye daha yakın pikseller çıkarılır.
    """
    annotated = gt > 0
    if not annotated.any() or fully_annotated(gt, tra, st):
        return np.full(gt.shape, annotated.any())
    other = (np.isin(tra, without_gt(tra, gt)) | np.isin(st, without_gt(st, gt))) & ~annotated
    to_annotated = ndi.distance_transform_edt(~annotated)
    return (to_annotated <= GT_MARGIN) & (to_annotated < ndi.distance_transform_edt(~other))
