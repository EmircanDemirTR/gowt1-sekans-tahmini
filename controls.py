"""Üç kontrol incelemesinden ikisi (ön işleme, sınır hatası) ve isteğe bağlı B1–B4 deneyleri.

Görsel tahmin denemesi visual_guess.py içindedir. Nesne etiketleri burada yeniden üretilmez.
"""

import cv2
import numpy as np
import pandas as pd

from classify import FRAME_KEY, NO_DECISION, CentroidModel, classification_metrics
from dataset import gt_region, positive_ids, read_label, read_raw, track_ids
from features import (FEATURES, INTENSITY, extract_features, frame_clahe, frame_minmax, intensity_features)
from seg_metrics import NA, match_by_iou, match_markers, ratio
from selection import finite

Key = tuple[str, int]
Objects = dict[str, dict[Key, np.ndarray]]  # yöntem -> kare -> nesne etiketleri
UNIT_LIMITS = (0.0, 1.0)
BOUNDARY_FEATURES = ("area", "perimeter", "circularity", "mean", "contrast", "entropy", "joint_entropy")
BACKGROUND_RADIUS = 3
MIN_CLASS_CELLS = 2  # B1: geliştirmede sınıf merkezi için gereken en az çekirdek.
KEY = ["method", *FRAME_KEY, "object_id"]


def frame_table(keys: list[Key], split: pd.DataFrame) -> pd.DataFrame:
    return split.set_index(FRAME_KEY).loc[keys, ["split", "label"]].reset_index()


def object_table(objects: dict[Key, np.ndarray], split: pd.DataFrame, limits: tuple[float, float],
                 version: str = "ham") -> pd.DataFrame:
    """Etiketlerden öznitelik tablosu. `version` D07 ön işleme sürümüdür: ham, min–maks veya CLAHE."""
    info = split.set_index(FRAME_KEY)[["split", "label"]]
    parts = []
    for key, labels in objects.items():
        image = read_raw(*key)
        if version == "min–maks":
            image = frame_minmax(image)[0]
        elif version == "CLAHE":
            image = frame_clahe(image)
        table = extract_features(image, labels, limits if version == "ham" else UNIT_LIMITS)
        group, target = info.loc[key]
        parts.append(table.assign(sequence=key[0], frame=key[1], split=group, label=target))
    table = pd.concat(parts, ignore_index=True)
    return table[[*FRAME_KEY, "split", "label", *[c for c in table if c not in (*FRAME_KEY, "split", "label")]]]


def d07(cells: pd.DataFrame) -> tuple[CentroidModel, pd.DataFrame]:
    valid = cells[cells["valid"] == 1]
    train = valid[valid["split"] == "train"]
    return CentroidModel.fit(train[list(FEATURES)], train["label"]), valid


def two_class_scores(target: pd.Series, predicted: pd.Series) -> dict:
    """Sınıflardan biri kalmamışsa iki sınıfı karşılaştıran ölçütler tanımsızdır."""
    scores = classification_metrics(target, predicted)
    chosen = {k: scores[k] for k in ("n0", "n1", "accuracy", "balanced_accuracy", "f1")}
    if not (chosen["n0"] and chosen["n1"]):
        chosen |= {"balanced_accuracy": NA, "f1": NA}
    return chosen


def preprocessing_control(cells: pd.DataFrame, objects: Objects, split: pd.DataFrame,
                          raw_metrics: pd.DataFrame, splits: tuple[str, ...]) -> pd.DataFrame:
    """D07'yi sabit maskelerle min–maks ve CLAHE sürümlerinde yineler. Ham satır kayıtlı sonuçtan gelir."""
    rows = [{"method": r["method"], "version": "ham", "split": r["split"],
             **{k: r[k] for k in ("n0", "n1", "accuracy", "balanced_accuracy", "f1")}}
            for _, r in raw_metrics[raw_metrics["experiment"] == "D07"].iterrows() if r["split"] in splits]
    for method, frames in objects.items():
        ids = cells[(cells["method"] == method)].set_index([*FRAME_KEY, "object_id"]).index
        for version in ("min–maks", "CLAHE"):
            table = object_table(frames, split, UNIT_LIMITS, version)
            if not table.set_index([*FRAME_KEY, "object_id"]).index.sort_values().equals(ids.sort_values()):
                raise ValueError(f"{method}, {version}: nesneler kayıtlı çekirdeklerle aynı değil.")
            model, valid = d07(table)
            for name in splits:
                group = valid[valid["split"] == name]
                scores = classification_metrics(group["label"], model.predict(group)["predicted"])
                rows.append({"method": method, "version": version, "split": name,
                             **{k: scores[k] for k in ("n0", "n1", "accuracy", "balanced_accuracy", "f1")}})
    return pd.DataFrame(rows).sort_values(["split", "method"], kind="stable", ignore_index=True)


def gt_matches(objects: Objects, keys: list[Key]) -> pd.DataFrame:
    """GT çekirdeği başına A ve B'de eşleşen nesne (IoU ≥ 0,50, en yüksek IoU'dan başlayarak bire bir)."""
    rows = []
    for key in keys:
        gt = read_label(*key, "GT")
        matched = {m: {g: (o, iou) for g, o, iou in match_by_iou(gt, frames[key])} for m, frames in objects.items()}
        for gt_id in positive_ids(gt):
            row = {"sequence": key[0], "frame": key[1], "gt_id": int(gt_id)}
            for method in objects:
                row[f"{method}_id"], row[f"{method}_iou"] = matched[method].get(int(gt_id), (pd.NA, NA))
            rows.append(row)
    return pd.DataFrame(rows).astype({f"{m}_id": "Int64" for m in objects})


def boundary_control(matches: pd.DataFrame, cells: pd.DataFrame, gt_cells: pd.DataFrame) -> pd.DataFrame:
    """İki yöntemin de eşleştiği GT çekirdeklerinde ölçülerin GT'ye göre mutlak farkı.

    GT'de, A'da veya B'de kenara değen çekirdekler şekilleri kesik olduğu için çıkarılır.
    """
    both = matches.dropna(subset=["A_id", "B_id"])
    lookup = {m: t[t["valid"] == 1].set_index([*FRAME_KEY, "object_id"]) for m, t in cells.groupby("method")}
    lookup["GT"] = gt_cells[gt_cells["valid"] == 1].set_index([*FRAME_KEY, "object_id"])
    rows = []
    for _, pair in both.iterrows():
        where = {name: (pair["sequence"], pair["frame"], pair[column])
                 for name, column in (("GT", "gt_id"), ("A", "A_id"), ("B", "B_id"))}
        if not all(where[name] in lookup[name].index for name in where):
            continue
        values = {name: lookup[name].loc[where[name]] for name in where}
        for feature in BOUNDARY_FEATURES:
            reference = values["GT"][feature]
            rows.append({**{c: pair[c] for c in (*FRAME_KEY, "gt_id", "A_iou", "B_iou")},
                         "split": values["GT"]["split"], "feature": feature, "gt_value": reference,
                         "A_abs_diff": abs(values["A"][feature] - reference),
                         "B_abs_diff": abs(values["B"][feature] - reference)})
    return pd.DataFrame(rows)


def relabel_gt(keys: list[Key]) -> tuple[dict[Key, np.ndarray], dict[tuple[str, int, int], int]]:
    """GT etiketlerini 1..n sırasına getirir ve yeni kimlikten GT kimliğine eşleme döndürür."""
    objects, names = {}, {}
    for key in keys:
        gt = read_label(*key, "GT")
        ids = positive_ids(gt)
        objects[key] = np.where(gt > 0, np.searchsorted(ids, gt) + 1, 0).astype(np.int32)
        names.update({(*key, n): int(i) for n, i in enumerate(ids, 1)})
    return objects, names


def reference_mask_experiment(cells: pd.DataFrame, objects: Objects, gt_cells: pd.DataFrame,
                              keys: list[Key]) -> pd.DataFrame:
    """B1: D07'yi aynı açıklamalı karelerde A, B ve GT maskeleriyle kurar ve testte karşılaştırır.

    A ve B'den yalnız bütün pikselleri doğrulanmış GT bölgesinde olan nesneler alınır. Üç maskeden
    birinde geçerli çekirdeği kalmayan kare hepsinden çıkarılır.
    """
    inside = set()
    for key in keys:
        region = gt_region(*(read_label(*key, kind) for kind in ("GT", "TRA", "ST")))
        for method, frames in objects.items():
            labels = frames[key]
            outside = np.bincount(labels[~region], minlength=labels.max() + 1)
            inside |= {(method, *key, int(i)) for i in positive_ids(labels) if outside[i] == 0}
    chosen = cells[[tuple(row) in inside for row in cells[KEY].itertuples(index=False, name=None)]]
    sources = {**{m: chosen[chosen["method"] == m] for m in objects}, "GT": gt_cells}
    tables = {m: t[t["valid"] == 1].set_index(FRAME_KEY) for m, t in sources.items()}
    common = set.intersection(set(keys), *(set(t.index) for t in tables.values()))
    rows = []
    for method, table in tables.items():
        table = table[table.index.isin(common)].reset_index()
        train, test = (table[table["split"] == name] for name in ("train", "test"))
        row = {"mask": method}
        for name, group in (("train", train), ("test", test)):
            for c in (0, 1):
                part = group[group["label"] == c]
                row |= {f"{name}_frames_{c}": len(part[FRAME_KEY].drop_duplicates()), f"{name}_cells_{c}": len(part)}
        enough = min(row["train_cells_0"], row["train_cells_1"]) >= MIN_CLASS_CELLS
        scores = {"balanced_accuracy": NA, "f1": NA, "accuracy": NA}
        if enough and len(test):
            scores = two_class_scores(test["label"], d07(table)[0].predict(test)["predicted"])
        rows.append(row | {k: scores[k] for k in ("balanced_accuracy", "f1", "accuracy")})
    return pd.DataFrame(rows)


def common_cell_experiment(matches: pd.DataFrame, predictions: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """B2: kayıtlı D07 test tahminlerini iki yöntemin de bulduğu GT çekirdekleriyle süzer."""
    d07_test = predictions[(predictions["experiment"] == "D07") & (predictions["split"] == "test")]
    common = matches.dropna(subset=["A_id", "B_id"])
    joined = common
    for method in ("A", "B"):
        part = d07_test[d07_test["method"] == method][[*FRAME_KEY, "object_id", "label", "predicted"]]
        part = part.rename(columns={"object_id": f"{method}_id", "predicted": f"{method}_predicted"})
        joined = joined.merge(part if method == "A" else part.drop(columns="label"), on=[*FRAME_KEY, f"{method}_id"])
    rows = []
    for method in ("A", "B"):
        everything = d07_test[d07_test["method"] == method]
        for scope, target, predicted in (
                ("tüm nesneler", everything["label"], everything["predicted"]),
                ("ortak GT çekirdekleri", joined["label"], joined[f"{method}_predicted"])):
            rows.append({"method": method, "scope": scope, **two_class_scores(target, predicted)})
    a, b = (joined[f"{m}_predicted"] == joined["label"] for m in ("A", "B"))
    agreement = pd.DataFrame([{"group": name, "both_correct": int((a & b)[mask].sum()),
                               "only_A": int((a & ~b)[mask].sum()), "only_B": int((~a & b)[mask].sum()),
                               "both_wrong": int((~a & ~b)[mask].sum())}
                              for name, mask in (("01", joined["label"] == 0), ("02", joined["label"] == 1),
                                                 ("toplam", joined["label"] >= 0))])
    return pd.DataFrame(rows), agreement


def background_experiment(cells: pd.DataFrame, objects: Objects, split: pd.DataFrame, limits: tuple[float, float],
                          metrics: pd.DataFrame, splits: tuple[str, ...]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """B3: tüm kare ortalaması, arka planın sekiz yoğunluk ölçüsü ve çekirdek ortalamalarının ortalaması."""
    size = 2 * BACKGROUND_RADIUS + 1
    y, x = np.indices((size, size)) - BACKGROUND_RADIUS
    disk = (x ** 2 + y ** 2 <= BACKGROUND_RADIUS ** 2).astype(np.uint8)
    keys = list(objects["A"])
    table = frame_table(keys, split)
    rows = []
    for key in keys:
        image = read_raw(*key)
        nuclei = ((objects["A"][key] > 0) | (objects["B"][key] > 0)).astype(np.uint8)
        background = cv2.dilate(nuclei, disk) == 0
        rows.append({"full_mean": image.mean(),
                     **{f"background_{k}": v for k, v in intensity_features(image[background], limits).items()}})
    table = pd.concat([table, pd.DataFrame(rows)], axis=1)
    valid = cells[cells["valid"] == 1]
    for method in ("A", "B"):
        means = valid[valid["method"] == method].groupby(FRAME_KEY)["mean"].mean().rename(f"nuclei_mean_{method}")
        table = table.join(means, on=FRAME_KEY)
    inputs = {"tüm kare ortalaması": ["full_mean"],
              "arka plan, 8 ölçü": [f"background_{name}" for name in INTENSITY],
              "çekirdek ortalaması, A": ["nuclei_mean_A"], "çekirdek ortalaması, B": ["nuclei_mean_B"]}
    results = []
    for name, columns in inputs.items():
        usable = table[finite(table[columns]).notna().any(axis=1)]
        train = usable[usable["split"] == "train"]
        model = CentroidModel.fit(train[columns], train["label"])
        for group_name in splits:
            group = table[table["split"] == group_name]
            decided = group.index.isin(usable.index)
            predicted = np.full(len(group), NO_DECISION)
            predicted[decided] = model.predict(group[decided])["predicted"]
            scores = classification_metrics(group["label"], predicted)
            results.append({"split": group_name, "input": name, "dimension": len(columns),
                            **{k: scores[k] for k in ("n0", "n1", "balanced_accuracy", "f1")}})
    d13 = metrics[(metrics["experiment"] == "D13") & metrics["split"].isin(splits)]
    results += [{"split": r["split"], "input": f"D13, {r['method']}", "dimension": r["dimension"],
                 **{k: r[k] for k in ("n0", "n1", "balanced_accuracy", "f1")}} for _, r in d13.iterrows()]
    return pd.DataFrame(results).sort_values("split", kind="stable", ignore_index=True), table


def track_experiment(objects: Objects, predictions: pd.DataFrame, split: pd.DataFrame,
                     keys: list[Key]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """B4: sabit D07 test tahminleri, geliştirmede de görülen TRA izleri çıkarılmadan ve çıkarılınca."""
    seen = {s: track_ids(split, s, "train") for s in ("01", "02")}
    test_tracks = {s: track_ids(split, s, "test") for s in seen}
    tracks = pd.DataFrame([{"sequence": s, "test_tracks": len(test_tracks[s]),
                            "seen_in_train": len(test_tracks[s] & seen[s]),
                            "share": ratio(len(test_tracks[s] & seen[s]), len(test_tracks[s]))} for s in seen])
    d07_test = predictions[(predictions["experiment"] == "D07") & (predictions["split"] == "test")]
    rows = []
    for method, frames in objects.items():
        links, markers = [], 0
        for key in keys:
            tra = read_label(*key, "TRA")
            markers += len(positive_ids(tra))
            links += [{"sequence": key[0], "frame": key[1], "object_id": o, "track": t}
                      for t, o, _ in match_markers(tra, frames[key])]
        links = pd.DataFrame(links, columns=[*FRAME_KEY, "object_id", "track"])
        matched = d07_test[d07_test["method"] == method].merge(links, on=[*FRAME_KEY, "object_id"])
        shared = np.array([t in seen[s] for s, t in zip(matched["sequence"], matched["track"])], dtype=bool)
        for scope, group in (("eşleşen tüm nesneler", matched), ("ortak izler çıkarıldı", matched[~shared])):
            rows.append({"method": method, "scope": scope, "markers": markers, "unmatched_markers": markers - len(links),
                         "border_excluded": len(links) - len(matched),
                         **two_class_scores(group["label"], group["predicted"])})
    return pd.DataFrame(rows), tracks
