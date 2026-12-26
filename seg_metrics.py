"""Piksel, sayım ve nesne eşleştirme ölçütleri."""

import numpy as np

from dataset import positive_ids

NA = float("nan")


def ratio(numerator: float, denominator: float) -> float:
    """Paydası sıfır olan oran tanımsızdır ve CSV'ye boş (NA) yazılır."""
    return numerator / denominator if denominator else NA


def pixel_metrics(predicted: np.ndarray, reference: np.ndarray, region: np.ndarray | None = None) -> dict:
    predicted, reference = predicted > 0, reference > 0
    if region is not None:
        predicted, reference = predicted[region], reference[region]
    tp = int(np.count_nonzero(predicted & reference))
    fp = int(np.count_nonzero(predicted)) - tp
    fn = int(np.count_nonzero(reference)) - tp
    return {"dice": ratio(2 * tp, 2 * tp + fp + fn), "iou": ratio(tp, tp + fp + fn),
            "precision": ratio(tp, tp + fp), "recall": ratio(tp, tp + fn)}


def count_summary(errors: np.ndarray) -> dict:
    errors = np.asarray(errors, dtype=float)
    return {"mae": np.abs(errors).mean(), "rmse": np.sqrt((errors ** 2).mean()),
            "bias": errors.mean(), "exact": (errors == 0).mean()}


def overlap_table(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """Satırları birinci, sütunları ikinci etiketlerin kimliği olan ortak piksel sayıları."""
    rows, cols = int(first.max()) + 1, int(second.max()) + 1
    flat = first.astype(np.int64).ravel() * cols + second.astype(np.int64).ravel()
    return np.bincount(flat, minlength=rows * cols).reshape(rows, cols)


def marker_errors(tra: np.ndarray, labels: np.ndarray) -> dict:
    """TRA işaretleriyle nesne hataları. En az bir ortak piksel örtüşme sayılır.

    `clean`, tek nesneyle örtüşen ve o nesneyi başka işaretle paylaşmayan işaretlerdir.
    """
    ids = positive_ids(tra)
    marked = tra > 0
    objects = int(labels.max())
    table = np.zeros((len(ids), objects + 1), dtype=bool)
    table[np.searchsorted(ids, tra[marked]), labels[marked]] = True
    table = table[:, 1:]
    per_marker, per_object = table.sum(axis=1), table.sum(axis=0)
    shares_object = (table & (per_object > 1)).any(axis=1)
    return {"missed": ids[per_marker == 0], "split_markers": ids[per_marker > 1],
            "merged": np.flatnonzero(per_object > 1) + 1, "spurious": np.flatnonzero(per_object == 0) + 1,
            "clean": ids[(per_marker == 1) & ~shares_object]}

def greedy_pairs(scores: np.ndarray, minimum: float) -> list[tuple[int, int, float]]:
    """En yüksek skordan başlayarak bire bir eşler. Eşit skorda küçük kimlikler önce gelir."""
    rows, cols = np.nonzero(scores >= minimum)
    order = np.lexsort((cols, rows, -scores[rows, cols]))
    used_rows, used_cols, pairs = set(), set(), []
    for k in order:
        r, c = int(rows[k]), int(cols[k])
        if r not in used_rows and c not in used_cols:
            used_rows.add(r)
            used_cols.add(c)
            pairs.append((r, c, float(scores[r, c])))
    return pairs


def match_by_iou(reference: np.ndarray, labels: np.ndarray, minimum: float = 0.5) -> list[tuple[int, int, float]]:
    """(referans kimliği, nesne kimliği, IoU) üçlüleri."""
    table = overlap_table(reference, labels).astype(float)
    union = table.sum(axis=1, keepdims=True) + table.sum(axis=0, keepdims=True) - table
    iou = np.divide(table, union, out=np.zeros_like(table), where=union > 0)
    iou[0], iou[:, 0] = 0, 0
    return greedy_pairs(iou, minimum)


def match_markers(tra: np.ndarray, labels: np.ndarray) -> list[tuple[int, int, float]]:
    """TRA işaretini yalnız en çok örtüştüğü nesneye bağlar. Aynı nesneyi isteyenlerden örtüşmesi büyük olan alır."""
    table = overlap_table(tra, labels).astype(float)
    table[0], table[:, 0] = 0, 0
    table[table < table.max(axis=1, keepdims=True)] = 0
    return greedy_pairs(table, 1)
