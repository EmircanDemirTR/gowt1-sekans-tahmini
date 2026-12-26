"""En yakın merkez kuralı, kare oylaması, D01–D16 döngüsü ve sınıflandırma ölçütleri."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from features import FEATURES, INTENSITY, NORM_TEXTURE, SHAPE, TEXTURE
from seg_metrics import NA, ratio
from selection import finite, rank_features, top, unusable_columns

FRAME_KEY = ["sequence", "frame"]
NO_DECISION = -1
TIE_TOLERANCE = 1e-12  # Kayan nokta yuvarlaması kadar fark eşitlik sayılır.
STATISTICS = {"mean": lambda v: v.mean(), "std": lambda v: v.std(ddof=0), "median": lambda v: v.median()}
FRAME_FEATURES = tuple(f"{name}_{stat}" for name in FEATURES for stat in STATISTICS)
GROUPS = {"D01": INTENSITY, "D02": SHAPE, "D03": TEXTURE, "D04": INTENSITY + SHAPE, "D05": INTENSITY + TEXTURE,
          "D06": SHAPE + TEXTURE, "D07": FEATURES, "D15": SHAPE + NORM_TEXTURE}
SELECTED = {"D08": 10, "D09": 5, "D10": 3, "D11": 1}
CELL_EXPERIMENTS = tuple(f"D{n:02d}" for n in range(1, 12)) + ("D15",)
FRAME_EXPERIMENTS = ("D12", "D13", "D14", "D16")


@dataclass(frozen=True)
class CentroidModel:
    """Doldurma, ölçek ve merkezler yalnız geliştirme satırlarından gelir."""
    columns: list[str]
    dropped: dict[str, str]
    median: np.ndarray
    mean: np.ndarray
    std: np.ndarray
    centers: np.ndarray

    @classmethod
    def fit(cls, train: pd.DataFrame, target: np.ndarray) -> "CentroidModel":
        train, target = finite(train), np.asarray(target)
        dropped = unusable_columns(train)
        train = train.drop(columns=list(dropped))
        median = train.median()
        filled = train.fillna(median)
        mean, std = filled.mean(), filled.std(ddof=0)
        z = ((filled - mean) / std).to_numpy()
        centers = np.stack([z[target == c].mean(axis=0) for c in (0, 1)])
        return cls(list(train.columns), dropped, median.to_numpy(), mean.to_numpy(), std.to_numpy(), centers)

    def standardize(self, table: pd.DataFrame) -> np.ndarray:
        values = finite(table[self.columns]).to_numpy()
        return (np.where(np.isnan(values), self.median, values) - self.mean) / self.std

    def predict(self, table: pd.DataFrame) -> pd.DataFrame:
        """d0, d1 ve sınıf. Eşit uzaklıkta sınıf 0 seçilir."""
        z = self.standardize(table)
        d0, d1 = (np.linalg.norm(z - center, axis=1) for center in self.centers)
        return pd.DataFrame({"d0": d0, "d1": d1, "predicted": (d0 - d1 > TIE_TOLERANCE).astype(int)}, index=table.index)


@dataclass(frozen=True)
class ThresholdModel:
    """D11: eşik iki geliştirme ortalamasının ortasında. Eşikteki değer sınıf 0 olur."""
    feature: str
    median: float
    centers: tuple[float, float]

    @property
    def threshold(self) -> float:
        return sum(self.centers) / 2

    @classmethod
    def fit(cls, train: pd.DataFrame, target: np.ndarray) -> "ThresholdModel":
        name = train.columns[0]
        values = finite(train)[name]
        median = float(values.median())
        filled, target = values.fillna(median).to_numpy(), np.asarray(target)
        return cls(name, median, tuple(float(filled[target == c].mean()) for c in (0, 1)))

    def predict(self, table: pd.DataFrame) -> pd.DataFrame:
        values = finite(table[[self.feature]])[self.feature].fillna(self.median).to_numpy()
        one_is_high = self.centers[1] > self.centers[0]
        predicted = values > self.threshold if one_is_high else values < self.threshold
        return pd.DataFrame({"d0": np.abs(values - self.centers[0]), "d1": np.abs(values - self.centers[1]),
                             "predicted": predicted.astype(int)}, index=table.index)


def vote(cells: pd.DataFrame, frames: pd.DataFrame) -> pd.DataFrame:
    """Çekirdek tahminlerini kare kararına çevirir. `frames`, split.csv'den gelen tam kare listesidir."""
    groups = dict(list(cells.groupby(FRAME_KEY)))
    rows = []
    for sequence, frame in frames[FRAME_KEY].itertuples(index=False):
        group = groups.get((sequence, frame))
        if group is None:
            rows.append({"n0": 0, "n1": 0, "mean_d0": NA, "mean_d1": NA, "predicted": NO_DECISION,
                         "reason": "karar yok"})
            continue
        n1 = int(group["predicted"].sum())
        n0 = len(group) - n1
        mean_d0, mean_d1 = group["d0"].mean(), group["d1"].mean()
        if n0 != n1:
            predicted, reason = int(n1 > n0), "çoğunluk"
        elif abs(mean_d0 - mean_d1) > TIE_TOLERANCE:
            predicted, reason = int(mean_d1 < mean_d0), "eşit oy, küçük ortalama uzaklık"
        else:
            predicted, reason = 0, "ikinci eşitlik, sınıf 0"
        rows.append({"n0": n0, "n1": n1, "mean_d0": mean_d0, "mean_d1": mean_d1, "predicted": predicted,
                     "reason": reason})
    return pd.concat([frames.reset_index(drop=True), pd.DataFrame(rows)], axis=1)


def summarize_frames(cells: pd.DataFrame, frames: pd.DataFrame) -> pd.DataFrame:
    """Geçerli çekirdeklerden 24 × 3 = 72 kare özniteliği. Çekirdeksiz kare NA satırıyla korunur."""
    cells = cells[FRAME_KEY].join(finite(cells[list(FEATURES)]))
    groups = dict(list(cells.groupby(FRAME_KEY)))
    rows = []
    for key in frames[FRAME_KEY].itertuples(index=False, name=None):
        group = groups.get(key)
        row = {"n_cells": 0 if group is None else len(group)}
        for name in FEATURES:
            values = pd.Series(dtype=float) if group is None else group[name].dropna()
            for stat, function in STATISTICS.items():
                row[f"{name}_{stat}"] = function(values) if len(values) else NA
        rows.append(row)
    return pd.concat([frames.reset_index(drop=True), pd.DataFrame(rows)], axis=1)


def classification_metrics(target: np.ndarray, predicted: np.ndarray) -> dict:
    """Sınıf 1 pozitiftir. Kararsız kareler doğrulukta hata, kendi sınıfının duyarlılığında kaçırılmış sayılır."""
    target, predicted = np.asarray(target), np.asarray(predicted)
    count = lambda t, p: int(np.count_nonzero((target == t) & (predicted == p)))
    tn, fp, none_0 = count(0, 0), count(0, 1), count(0, NO_DECISION)
    fn, tp, none_1 = count(1, 0), count(1, 1), count(1, NO_DECISION)
    n0, n1 = tn + fp + none_0, fn + tp + none_1
    recall_0, recall_1 = ratio(tn, n0), ratio(tp, n1)
    precision = ratio(tp, tp + fp)
    return {"n0": n0, "n1": n1, "accuracy": ratio(tn + tp, n0 + n1),
            "balanced_accuracy": (recall_0 + recall_1) / 2, "precision": precision, "recall": recall_1,
            "f1": ratio(2 * tp, 2 * tp + fp + fn + none_1), "coverage": ratio(n0 + n1 - none_0 - none_1, n0 + n1),
            "true0_pred0": tn, "true0_pred1": fp, "true0_none": none_0,
            "true1_pred0": fn, "true1_pred1": tp, "true1_none": none_1}


@dataclass
class MethodRun:
    """Bir yöntemin geliştirmede kurulan 16 deneyi."""
    cell_selection: pd.DataFrame
    frame_selection: pd.DataFrame
    models: dict
    columns: dict[str, list[str]]
    d12_source: str
    d12_validation: dict[str, float]


def fit_method(cells: pd.DataFrame, frames: pd.DataFrame) -> MethodRun:
    """Bütün modelleri geliştirmede kurar, D12'nin kaynağını doğrulamada seçer."""
    valid = cells[cells["valid"] == 1].reset_index(drop=True)
    train = valid[valid["split"] == "train"]
    target = train["label"].to_numpy()
    ranking = rank_features(train[list(FEATURES)], target)
    columns = {name: list(group) for name, group in GROUPS.items()}
    columns |= {name: top(ranking, size) for name, size in SELECTED.items()}
    models = {name: (ThresholdModel if name == "D11" else CentroidModel).fit(train[columns[name]], target)
              for name in CELL_EXPERIMENTS}

    summary = summarize_frames(valid, frames)
    frame_train = summary[(summary["split"] == "train") & (summary["n_cells"] > 0)]
    frame_ranking = rank_features(frame_train[list(FRAME_FEATURES)], frame_train["label"].to_numpy())
    columns |= {"D13": list(FRAME_FEATURES), "D14": top(frame_ranking, 10)}
    for name in ("D13", "D14"):
        models[name] = CentroidModel.fit(frame_train[columns[name]], frame_train["label"].to_numpy())

    val_frames, val_cells = frames[frames["split"] == "val"], valid[valid["split"] == "val"]
    scores = {}
    for name in ("D08", "D09", "D10"):
        voted = vote(val_cells[FRAME_KEY].join(models[name].predict(val_cells)), val_frames)
        scores[name] = classification_metrics(voted["label"], voted["predicted"])["balanced_accuracy"]
    # Eşitlikte daha az özellikli deney seçilir. D10 üç, D08 on özellik kullanır.
    source = max(scores, key=lambda name: (scores[name], -SELECTED[name]))
    return MethodRun(ranking, frame_ranking, models, columns, source, scores)


def predict_method(run: MethodRun, cells: pd.DataFrame, frames: pd.DataFrame, split: str) -> pd.DataFrame:
    """Bir veri grubunda 16 deneyin tahmin kayıtları."""
    group = cells[(cells["valid"] == 1) & (cells["split"] == split)].reset_index(drop=True)
    frame_list = frames[frames["split"] == split][FRAME_KEY + ["split", "label"]]
    parts, votes = [], {"D12": run.d12_source, "D16": "D15"}
    by_experiment = {}
    for name in CELL_EXPERIMENTS:
        result = run.models[name].predict(group)
        by_experiment[name] = group[FRAME_KEY].join(result)
        parts.append(group[FRAME_KEY + ["split", "label", "object_id"]].join(result)
                     .assign(experiment=name, unit="çekirdek"))
    for name, source in votes.items():
        parts.append(vote(by_experiment[source], frame_list).assign(experiment=name, unit="kare", source=source))
    summary = summarize_frames(group, frame_list)
    decided = summary["n_cells"] > 0
    for name in ("D13", "D14"):
        result = summary[FRAME_KEY + ["split", "label"]].assign(experiment=name, unit="kare", d0=NA, d1=NA,
                                                                predicted=NO_DECISION, reason="karar yok")
        made = run.models[name].predict(summary[decided])
        result.loc[decided, ["d0", "d1"]] = made[["d0", "d1"]]
        result.loc[decided, "predicted"] = made["predicted"]
        result.loc[decided, "reason"] = "yakın merkez"
        parts.append(result)
    order = ["experiment", "unit", "split", *FRAME_KEY, "object_id", "label", "predicted", "d0", "d1", "n0", "n1",
             "mean_d0", "mean_d1", "reason", "source"]
    table = pd.concat(parts, ignore_index=True)[order]
    return table.assign(object_id=table["object_id"].astype("Int64"), n0=table["n0"].astype("Int64"),
                        n1=table["n1"].astype("Int64")).sort_values("experiment", kind="stable", ignore_index=True)


def metrics_table(predictions: pd.DataFrame, sizes: dict[tuple[str, str], int]) -> pd.DataFrame:
    rows = []
    for (split, method, experiment), group in predictions.groupby(["split", "method", "experiment"]):
        rows.append({"split": split, "method": method, "experiment": experiment, "unit": group["unit"].iloc[0],
                     "dimension": sizes[method, experiment],
                     **classification_metrics(group["label"], group["predicted"])})
    return pd.DataFrame(rows)
