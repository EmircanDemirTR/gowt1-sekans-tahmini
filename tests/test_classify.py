import unittest

import numpy as np
import pandas as pd

from classify import (NO_DECISION, CentroidModel, ThresholdModel, classification_metrics, summarize_frames, vote)
from features import FEATURES
from selection import rank_features, top


def votes(n0, n1, d0, d1):
    return pd.DataFrame({"sequence": "01", "frame": 0, "predicted": [0] * n0 + [1] * n1, "d0": d0, "d1": d1})


class VoteTests(unittest.TestCase):
    frames = pd.DataFrame({"sequence": ["01"], "frame": [0], "label": [0]})

    def test_examples_from_assignment(self):
        for n0, n1, d0, d1, expected in ((8, 5, 1.0, 1.0, 0), (4, 4, 3.10, 2.70, 1), (3, 3, 2.50, 2.50, 0)):
            self.assertEqual(vote(votes(n0, n1, d0, d1), self.frames)["predicted"].item(), expected)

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


class SummaryTests(unittest.TestCase):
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
