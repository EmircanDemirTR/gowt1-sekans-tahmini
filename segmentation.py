"""A ve B maskelerini üretir, kare bazlı segmentasyon ve sayım kayıtlarını hesaplar."""

from collections.abc import Callable
from time import perf_counter

import numpy as np
import pandas as pd

from dataset import gt_region, positive_ids, read_label, read_raw
from objects import PostProcess, extract_objects, label
from seg_metrics import NA, count_summary, marker_errors, pixel_metrics

Key = tuple[str, int]
PIXEL_METRICS = ("dice", "iou", "precision", "recall")
MARKER_ERRORS = ("missed", "split_markers", "merged", "spurious")
WARMUP_RUNS = 3


def segment_frames(segmenter: Callable[[np.ndarray], np.ndarray], post: PostProcess,
                   keys: list[Key]) -> tuple[dict[Key, np.ndarray], dict[Key, np.ndarray], dict[Key, float]]:
    """Ham maskeler, nesne etiketleri ve kare başına ms. Süre diskten okumayı içermez."""
    masks, objects, times = {}, {}, {}
    first = read_raw(*keys[0])
    for _ in range(WARMUP_RUNS):
        extract_objects(segmenter(first), post)
    for key in keys:
        image = read_raw(*key)
        start = perf_counter()
        mask = segmenter(image)
        labels = extract_objects(mask, post)
        times[key] = (perf_counter() - start) * 1000
        masks[key], objects[key] = mask, labels.astype(np.int32)
    return masks, objects, times


def predicted_rows(method: str, split: str, masks: dict, objects: dict, times: dict,
                   keys: list[Key]) -> pd.DataFrame:
    """Referans okumadan yazılabilen kayıtlar: sayım ve süre. `stage`, son işlemden önce veya sonra."""
    rows = []
    for key in keys:
        base = {"method": method, "sequence": key[0], "frame": key[1], "split": split}
        rows.append(base | {"stage": "önce", "predicted_count": int(label(masks[key]).max()), "ms": NA})
        rows.append(base | {"stage": "sonra", "predicted_count": int(objects[key].max()), "ms": times[key]})
    return pd.DataFrame(rows)


def reference_rows(records: pd.DataFrame, masks: dict, objects: dict) -> pd.DataFrame:
    """Aynı kayıtlara ST, yerel GT ve TRA ölçütlerini ekler."""
    rows = []
    for key, group in records.groupby(["sequence", "frame"], sort=False):
        st, gt, tra = (read_label(*key, kind) for kind in ("ST", "GT", "TRA"))
        region = None if gt is None else gt_region(gt, tra, st)
        for index, record in group.iterrows():
            labels = objects[key] if record["stage"] == "sonra" else label(masks[key])
            st_scores = pixel_metrics(labels > 0, st > 0)
            gt_scores = ({name: NA for name in PIXEL_METRICS} if gt is None
                         else pixel_metrics(labels > 0, gt > 0, region))
            reference = len(positive_ids(tra))
            errors = marker_errors(tra, labels)
            rows.append({"index": index, "reference_count": reference,
                         "count_error": record["predicted_count"] - reference,
                         **{f"st_{name}": value for name, value in st_scores.items()},
                         "gt_objects": 0 if gt is None else len(positive_ids(gt)),
                         "gt_region_fraction": NA if region is None else region.mean(),
                         **{f"gt_{name}": value for name, value in gt_scores.items()},
                         **{name: len(errors[name]) for name in MARKER_ERRORS}})
    return records.join(pd.DataFrame(rows).set_index("index"))


def summarize(records: pd.DataFrame) -> pd.DataFrame:
    """Kare ölçütlerinin yöntem, grup ve sekans özeti. GT ve sayım kendi kare sayısını taşır."""
    rows = []
    together = records.assign(sequence="toplam")
    for (split, stage, method, sequence), group in pd.concat([records, together]).groupby(
            ["split", "stage", "method", "sequence"], sort=False):
        rows.append({"split": split, "stage": stage, "method": method, "sequence": sequence, "n_frames": len(group),
                     **{f"st_{name}": group[f"st_{name}"].mean() for name in PIXEL_METRICS},
                     "n_gt_frames": int(group["gt_dice"].notna().sum()), "gt_objects": int(group["gt_objects"].sum()),
                     **{f"gt_{name}": group[f"gt_{name}"].mean() for name in PIXEL_METRICS},
                     **count_summary(group["count_error"]),
                     **{name: int(group[name].sum()) for name in MARKER_ERRORS}, "ms": group["ms"].mean()})
    return pd.DataFrame(rows)
