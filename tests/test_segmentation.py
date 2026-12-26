import unittest

import numpy as np

from dataset import fully_annotated, gt_region, split_of
from objects import PostProcess, border_ids, extract_objects, fill_holes
from seg_metrics import marker_errors, match_by_iou, match_markers, pixel_metrics


def disk(shape, center, radius):
    y, x = np.indices(shape)
    return (y - center[0]) ** 2 + (x - center[1]) ** 2 <= radius ** 2


class SplitTests(unittest.TestCase):
    def test_block_edges(self):
        expected = {0: "test", 16: "test", 17: "buffer", 21: "buffer", 22: "val", 37: "val", 38: "buffer",
                    42: "buffer", 43: "train", 91: "train"}
        self.assertEqual({i: split_of(i) for i in expected}, expected)

    def test_unlabelled_neighbour_is_outside_region(self):
        gt = np.zeros((60, 100), dtype=int)
        st, tra = gt.copy(), gt.copy()
        gt[20:40, 10:30] = st[20:40, 10:30] = 4
        st[20:40, 40:60] = 5
        tra[28:32, 18:22], tra[28:32, 48:52] = 1, 2
        region = gt_region(gt, tra, st)
        self.assertTrue(region[30, 20] and region[30, 33])
        self.assertFalse(region[30, 37] or region[30, 50] or region[30, 90])
        tra[tra == 2] = 0
        self.assertFalse(gt_region(gt, tra, st).all())  # ST'deki ikinci nesnenin hâlâ GT karşılığı yok.
        st[st == 5] = 0
        self.assertTrue(gt_region(gt, tra, st).all())
        self.assertFalse(gt_region(gt * 0, tra, st).any())

    def test_two_objects_on_one_gt_are_not_full_coverage(self):
        gt, seen = np.array([[0, 1, 1, 0, 2, 0]]), np.array([[0, 2, 3, 0, 0, 0]])
        self.assertFalse(fully_annotated(gt, seen, seen))
        self.assertTrue(fully_annotated(gt, gt, gt))


class ObjectTests(unittest.TestCase):
    def test_holes_and_small_parts(self):
        mask = disk((80, 80), (40, 40), 20) & ~disk((80, 80), (40, 40), 5)
        mask[2:5, 2:5] = True
        self.assertTrue(fill_holes(mask)[40, 40])
        labels = extract_objects(mask, PostProcess(fill_holes=True, min_area=50))
        self.assertEqual(labels.max(), 1)
        self.assertEqual((labels > 0).sum(), disk((80, 80), (40, 40), 20).sum())

    def test_watershed_splits_touching_disks_but_not_one_disk(self):
        pair = disk((80, 120), (40, 40), 20) | disk((80, 120), (40, 74), 20)
        config = PostProcess(watershed_depth=1.5)
        self.assertEqual(extract_objects(pair, PostProcess()).max(), 1)
        labels = extract_objects(pair, config)
        self.assertEqual(labels.max(), 2)
        np.testing.assert_array_equal(labels > 0, pair)
        self.assertEqual(extract_objects(disk((80, 120), (40, 40), 20), config).max(), 1)

    def test_equal_distance_peaks_in_one_nucleus_are_one_marker(self):
        # Merkezleri 6 piksel arayla iki disk: eşit iki tepe, aralarındaki boyun yalnız 0,2 piksel sığ.
        nucleus = disk((80, 90), (40, 40), 20) | disk((80, 90), (40, 46), 20)
        self.assertEqual(extract_objects(nucleus, PostProcess(watershed_depth=1.5)).max(), 1)

    def test_border(self):
        labels = np.zeros((10, 10), dtype=int)
        labels[0, 3], labels[5, 5], labels[7, 9] = 1, 2, 3
        self.assertEqual(border_ids(labels).tolist(), [1, 3])


class MetricTests(unittest.TestCase):
    def test_pixel_counts(self):
        a, b = np.array([1, 1, 0, 0], bool), np.array([1, 0, 1, 0], bool)
        self.assertEqual(pixel_metrics(a, b), {"dice": .5, "iou": 1 / 3, "precision": .5, "recall": .5})
        self.assertTrue(np.isnan(pixel_metrics(a & b & False, b)["precision"]))

    def test_label_values_do_not_change_pixel_metrics(self):
        labels = np.array([0, 1, 12, 12])
        self.assertEqual(pixel_metrics(labels > 0, labels)["dice"], 1)

    def test_marker_error_types(self):
        tra = np.array([[1, 1, 0, 2, 3, 0, 4, 0, 7]])
        labels = np.array([[1, 2, 0, 3, 3, 0, 0, 4, 5]])
        errors = {name: ids.tolist() for name, ids in marker_errors(tra, labels).items()}
        self.assertEqual(errors, {"missed": [4], "split_markers": [1], "merged": [3], "spurious": [4], "clean": [7]})

    def test_marker_is_linked_only_to_its_largest_overlap(self):
        tra = np.array([[1] * 5 + [2] * 7])
        labels = np.array([[1] * 9 + [2] * 3])
        self.assertEqual([(t, o) for t, o, _ in match_markers(tra, labels)], [(1, 1)])

    def test_iou_matching_is_one_to_one(self):
        reference, labels = np.zeros((10, 20), int), np.zeros((10, 20), int)
        reference[:, :10], reference[:, 10:] = 1, 2
        labels[:, :9], labels[:, 9:14] = 1, 2
        self.assertEqual([(r, l) for r, l, _ in match_by_iou(reference, labels)], [(1, 1)])


if __name__ == "__main__":
    unittest.main()
