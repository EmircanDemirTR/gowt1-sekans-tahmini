import unittest

import numpy as np
import pandas as pd

from classify import (NO_DECISION, CentroidModel, ThresholdModel, classification_metrics, fit_method, metrics_table,
                      predict_method, summarize_frames, vote)
from features import FEATURES, NORM_TEXTURE
from selection import rank_features, top


def votes(n0, n1, d0, d1):
    return pd.DataFrame({"sequence": "01", "frame": 0, "predicted": [0] * n0 + [1] * n1, "d0": d0, "d1": d1})


class VoteTests(unittest.TestCase):
    frames = pd.DataFrame({"sequence": ["01"], "frame": [0], "label": [0]})

    def test_examples_from_assignment(self):
        for n0, n1, d0, d1, expected in ((8, 5, 1.0, 1.0, 0), (4, 4, 3.10, 2.70, 1), (3, 3, 2.50, 2.50, 0)):
            self.assertEqual(vote(votes(n0, n1, d0, d1), self.frames)["predicted"].item(), expected)

    def test_tie_uses_mean_of_all_cells(self):
        cells = pd.DataFrame({"sequence": "01", "frame": 0, "predicted": [0, 1], "d0": [1.0, 5.0], "d1": [2.0, 3.0]})
        for table in (cells, cells.iloc[::-1]):
            self.assertEqual(vote(table, self.frames)["predicted"].item(), 1)

    def test_empty_frame_is_no_decision(self):
        result = vote(votes(2, 0, 1.0, 2.0).assign(frame=5), self.frames)
        self.assertEqual(result["predicted"].item(), NO_DECISION)
        self.assertEqual((result["n0"].item(), result["n1"].item()), (0, 0))


class MetricTests(unittest.TestCase):
    def test_no_decision_counts_as_error_and_missed(self):
        m = classification_metrics([0, 0, 1, 1], [0, NO_DECISION, 1, NO_DECISION])
        self.assertEqual((m["accuracy"], m["balanced_accuracy"], m["coverage"], m["recall"]), (.5, .5, .5, .5))
        self.assertEqual((m["true0_none"], m["true1_none"]), (1, 1))
        self.assertAlmostEqual(m["f1"], 2 / 3)

    def test_undefined_precision_is_missing(self):
        self.assertTrue(np.isnan(classification_metrics([0, 1], [0, 0])["precision"]))


class ModelTests(unittest.TestCase):
    def test_scaling_uses_training_rows_only(self):
        train = pd.DataFrame({"a": [0.0, 2.0, 10.0, 12.0], "b": [1.0, np.nan, 3.0, np.inf], "c": 7.0})
        model = CentroidModel.fit(train, [0, 0, 1, 1])
        self.assertEqual(model.dropped, {"c": "sabit"})
        self.assertEqual(model.median.tolist(), [6.0, 2.0])
        result = model.predict(pd.DataFrame({"a": [1.0, 6.0], "b": [np.nan, 2.0], "c": [0.0, 0.0]}))
        self.assertEqual(result["predicted"].iloc[0], 0)

    def test_equal_distance_is_class_zero(self):
        train = pd.DataFrame({"a": [0.0, 2.0, 10.0, 12.0]})
        self.assertEqual(CentroidModel.fit(train, [0, 0, 1, 1]).predict(pd.DataFrame({"a": [6.0]}))["predicted"].item(), 0)
        # 2,25 iki ortalamanın tam ortası. Yuvarlama son basamakta fark üretiyor.
        model = CentroidModel.fit(pd.DataFrame({"a": [0.0, 1.0, 3.0, 5.0]}), [0, 0, 1, 1])
        self.assertEqual(model.predict(pd.DataFrame({"a": [2.25, 2.2501]}))["predicted"].tolist(), [0, 1])

    def test_threshold_direction(self):
        train = pd.DataFrame({"a": [10.0, 12.0, 0.0, 2.0]})
        model = ThresholdModel.fit(train, [0, 0, 1, 1])
        self.assertEqual(model.threshold, 6)
        self.assertEqual(model.predict(pd.DataFrame({"a": [5.0, 6.0, 9.0]}))["predicted"].tolist(), [1, 0, 0])


class SelectionTests(unittest.TestCase):
    def test_correlated_column_is_deferred_and_marked_when_readded(self):
        rng = np.random.default_rng(0)
        target = np.repeat([0, 1], 50)
        a = target * 3 + rng.normal(size=100)
        data = pd.DataFrame({"copy": a * 2 + 1e-3 * rng.normal(size=100), "a": a, "noise": rng.normal(size=100)})
        table = rank_features(data, target).set_index("feature")
        first, second = table["order"].idxmin(), table["order"].idxmax()
        self.assertEqual({first, second}, {"a", "copy"})
        self.assertEqual(table.loc[second, "deferred_by"], first)
        self.assertEqual(table.loc[second, "readded"], 1)
        self.assertEqual(top(table.reset_index(), 2), [first, "noise"])

    def test_fisher_and_cohen(self):
        row = rank_features(pd.DataFrame({"x": [1.0, 3.0, 5.0, 9.0]}), [0, 0, 1, 1]).iloc[0]
        self.assertAlmostEqual(row["fisher"], 25 / 10)
        self.assertAlmostEqual(row["cohen_d"], 5 / np.sqrt(5))


class PipelineTests(unittest.TestCase):
    """İki sekans, üç grup ve birer boş kareyle bütün deney döngüsü."""

    def setUp(self):
        rng = np.random.default_rng(5)
        self.frames = pd.DataFrame([{"sequence": s, "frame": f, "split": g, "label": int(s == "02")}
                                    for s in ("01", "02") for g, start in (("train", 43), ("val", 22), ("test", 0))
                                    for f in range(start, start + 6)])
        rows = [{**frame, "object_id": i, "valid": 1, **{n: rng.normal(2.0 * frame["label"]) for n in FEATURES + NORM_TEXTURE}}
                for frame in self.frames.to_dict("records") if frame["frame"] not in (5, 27) for i in range(1, 6)]
        self.cells = pd.DataFrame(rows)

    def learned(self, cells):
        run = fit_method(cells, self.frames)
        return run, (run.cell_selection.to_csv(), run.frame_selection.to_csv(),
                     {name: str(model) for name, model in run.models.items()})

    def test_test_values_never_reach_fitting(self):
        run, before = self.learned(self.cells)
        changed = self.cells.copy()
        changed.loc[changed["split"] == "test", list(FEATURES + NORM_TEXTURE)] = 1e6
        other, after = self.learned(changed)
        self.assertEqual((before, run.d12_validation, run.d12_source), (after, other.d12_validation, other.d12_source))
        changed.loc[changed["split"] == "val", list(FEATURES + NORM_TEXTURE)] = -1e6
        self.assertEqual(before, self.learned(changed)[1])  # Doğrulama yalnız D12 puanını etkileyebilir.

    def test_records_cover_every_experiment_and_frame(self):
        run, _ = self.learned(self.cells)
        repeated_index = self.cells.set_index(self.cells["object_id"] * 0)
        for cells in (self.cells, repeated_index):
            table = predict_method(run, cells, self.frames, "test")
            sizes = table.groupby("experiment").size()
            self.assertEqual(sizes.to_dict(), {f"D{n:02d}": 12 if n in (12, 13, 14, 16) else 50 for n in range(1, 17)})
            votes = table[table["experiment"] == "D16"]
            self.assertEqual(int(votes["n0"].sum() + votes["n1"].sum()), 50)
            self.assertEqual((votes["predicted"] == NO_DECISION).sum(), 2)
            d15 = table[table["experiment"] == "D15"].groupby(["sequence", "frame"])["predicted"].sum()
            self.assertEqual(d15.tolist(), votes[votes["n0"] + votes["n1"] > 0]["n1"].tolist())
        metrics = metrics_table(table.assign(method="A"), {("A", d): 1 for d in sizes.index})
        self.assertEqual(len(metrics), 16)

    def test_d12_tie_prefers_fewer_features(self):
        run, _ = self.learned(self.cells)
        self.assertEqual(len(set(run.d12_validation.values())), 1)
        self.assertEqual(run.d12_source, "D10")


class SummaryTests(unittest.TestCase):
    def test_infinite_values_are_missing(self):
        cells = pd.DataFrame([{"sequence": "01", "frame": 0} | {n: v for n in FEATURES} for v in (2.0, 4.0, np.inf)])
        row = summarize_frames(cells, pd.DataFrame({"sequence": ["01"], "frame": [0]})).iloc[0]
        self.assertEqual((row["area_mean"], row["area_std"], row["area_median"]), (3, 1, 3))

    def test_single_cell_has_zero_std_and_empty_frame_stays(self):
        cells = pd.DataFrame([{"sequence": "01", "frame": 0} | {name: 2.0 for name in FEATURES}])
        frames = pd.DataFrame({"sequence": ["01", "02"], "frame": [0, 1]})
        table = summarize_frames(cells, frames)
        self.assertEqual(table.loc[0, "area_std"], 0)
        self.assertEqual(table["n_cells"].tolist(), [1, 0])
        self.assertTrue(np.isnan(table.loc[1, "area_mean"]))
        self.assertEqual(len(table.columns) - 3, 72)


if __name__ == "__main__":
    unittest.main()
