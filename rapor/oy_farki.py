"""Bölüm 4.4: Sekans 02 test karelerinde A-D16 ile B-D16 oyları neden ayrışıyor?

Her TRA işareti, iki yöntemde en çok örtüştüğü nesneyle eşlenir. İşaretin D15 kararı 01, 02, kaçan veya kenar olur.
"""

import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dataset import positive_ids, read_table

import cv2

predictions = read_table(ROOT / "predictions.csv")
test = predictions[(predictions["split"] == "test") & (predictions["sequence"] == "02")]
cells, frames = (test[test["experiment"] == name] for name in ("D15", "D16"))
votes = {(r.method, r.frame, int(r.object_id)): f"0{int(r.predicted) + 1}" for r in cells.itertuples()}
labels = {m: np.load(ROOT / "outputs" / f"objects_{m}.npz") for m in ("A", "B")}


def state(method, frame, marker):
    """İşaretin altındaki nesnenin D15 kararı."""
    inside = labels[method][f"labels_02_{frame:03d}"][marker]
    inside = inside[inside > 0]
    return votes.get((method, frame, int(np.bincount(inside).argmax())), "kenar") if inside.size else "kaçan"


total, outcome = Counter(), Counter()
for frame in sorted(cells["frame"].unique()):
    tra = cv2.imread(str(ROOT / "Fluo-N2DH-GOWT1" / "02_GT" / "TRA" / f"man_track{frame:03d}.tif"), cv2.IMREAD_UNCHANGED)
    pairs = Counter((state("A", frame, tra == i), state("B", frame, tra == i)) for i in positive_ids(tra))
    total += pairs
    a, b = (frames[(frames["method"] == m) & (frames["frame"] == frame)].iloc[0] for m in ("A", "B"))
    missed = sum(n for (first, _), n in pairs.items() if first == "kaçan")
    print(f"t{frame:03d}  A {a.n0:.0f}-{a.n1:.0f}  B {b.n0:.0f}-{b.n1:.0f}  A'da kaçan {missed}  A 01, B 02: {pairs['01', '02']}")
    if a.predicted == 0:
        margin = a.n1 + missed - a.n0
        outcome["02'ye döner" if margin > 0 else "eşit" if margin == 0 else "01 kalır"] += 1
print("İşaret kararları (A, B):", dict(total))
print("Kaçan işaretlerin hepsi 02 oyu verseydi A'nın yanlış kareleri:", dict(outcome))
