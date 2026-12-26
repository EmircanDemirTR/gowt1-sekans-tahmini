"""Eksik değer tamamlama, Fisher ve Cohen d sıralaması, korelasyona göre seçim."""

import numpy as np
import pandas as pd

FISHER_EPSILON = 1e-12
CORRELATION_LIMIT = 0.90
SIZES = (10, 5, 3, 1)


def finite(table: pd.DataFrame) -> pd.DataFrame:
    """Sonsuz değerleri eksik olarak işaretler."""
    return table.astype(float).replace([np.inf, -np.inf], np.nan)


def unusable_columns(train: pd.DataFrame) -> dict[str, str]:
    """Geliştirmede tamamen eksik veya sabit sütunlar."""
    reasons = {}
    for name in train.columns:
        values = train[name].dropna()
        if values.empty:
            reasons[name] = "tamamen eksik"
        elif values.nunique() == 1:
            reasons[name] = "sabit"
    return reasons


def separation(values: np.ndarray, target: np.ndarray) -> dict:
    zero, one = values[target == 0], values[target == 1]
    m0, m1, s0, s1 = zero.mean(), one.mean(), zero.std(ddof=1), one.std(ddof=1)
    n0, n1 = len(zero), len(one)
    pooled = np.sqrt(((n0 - 1) * s0 ** 2 + (n1 - 1) * s1 ** 2) / (n0 + n1 - 2))
    return {"fisher": (m1 - m0) ** 2 / (s1 ** 2 + s0 ** 2 + FISHER_EPSILON),
            "cohen_d": (m1 - m0) / pooled if pooled else np.nan}


def class_summary(values: pd.Series, target: np.ndarray) -> dict:
    """Doldurulmamış geçerli gözlemlerin sınıf özetleri."""
    groups = [(c, values[target == c].dropna()) for c in (0, 1)]
    return {f"{name}_{c}": value for c, v in groups
            for name, value in (("n_valid", len(v)), ("mean", v.mean()), ("std", v.std(ddof=1)), ("median", v.median()))}


def rank_features(train: pd.DataFrame, target: np.ndarray) -> pd.DataFrame:
    """Geliştirme satırlarından seçim tablosu üretir.

    `order`, ertelenen sütunların sona atıldığı seçim sırasıdır. İlk k özellik bu sıradan alınır.
    """
    train, target = finite(train), np.asarray(target)
    unusable = unusable_columns(train)
    filled = train.fillna(train.median())
    rows = []
    for name in train.columns:
        row = {"feature": name, "status": unusable.get(name, ""), **class_summary(train[name], target)}
        scores = {"fisher": np.nan, "cohen_d": np.nan}
        rows.append(row | (scores if name in unusable else separation(filled[name].to_numpy(), target)))
    table = pd.DataFrame(rows).sort_values("fisher", ascending=False, kind="stable", na_position="last",
                                           ignore_index=True)
    usable = [name for name in table["feature"] if name not in unusable]
    correlation = filled[usable].corr(method="spearman").abs()
    kept, deferred = [], {}
    for name in usable:
        partner = next((other for other in kept if correlation.loc[name, other] >= CORRELATION_LIMIT), None)
        if partner is None:
            kept.append(name)
        else:
            deferred[name] = partner
    order = {name: n for n, name in enumerate(kept + list(deferred), 1)}
    table["fisher_rank"] = [usable.index(n) + 1 if n in usable else np.nan for n in table["feature"]]
    table["order"] = table["feature"].map(order)
    table["deferred_by"] = [deferred.get(name, "") for name in table["feature"]]
    for size in SIZES:
        table[f"top_{size}"] = (table["order"] <= size).astype(int)
    # Ertelenen bir sütun ancak yeterli bağımsız özellik kalmadığında ilk 10'a döner.
    table["readded"] = ((table["top_10"] == 1) & (table["deferred_by"] != "")).astype(int)
    return table


def top(table: pd.DataFrame, size: int) -> list[str]:
    return table[table["order"] <= size].sort_values("order")["feature"].tolist()
