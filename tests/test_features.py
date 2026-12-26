import unittest

import numpy as np
from scipy import stats
from skimage.feature import graycomatrix, graycoprops

from features import (FEATURES, NORM_TEXTURE, TEXTURE, TextureConfig, extract_features, glcm, quantize,
                      texture_features, to_unit)

LIMITS = (0, 255)


class FeatureTests(unittest.TestCase):
    def setUp(self):
        self.image = np.random.default_rng(3).integers(0, 256, (40, 50), dtype=np.uint8)
        self.labels = np.zeros((40, 50), dtype=np.int32)
        self.labels[5:20, 6:24] = 1
        self.labels[22:36, 24:44] = 2

    def test_glcm_matches_skimage_on_rectangles(self):
        levels = quantize(to_unit(self.image, LIMITS), 32)
        ours = texture_features(levels, self.labels, TextureConfig(32, 1))
        for row, box in enumerate((np.s_[5:20, 6:24], np.s_[22:36, 24:44])):
            reference = graycomatrix(levels[box].astype(np.uint8), [1], [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
                                     levels=32, symmetric=True, normed=True)
            for name, prop in (("contrast", "contrast"), ("dissimilarity", "dissimilarity"),
                               ("homogeneity", "homogeneity"), ("energy", "energy"), ("asm", "ASM"),
                               ("correlation", "correlation"), ("joint_entropy", "entropy")):
                expected = (np.mean([stats.entropy(reference[..., 0, k].ravel(), base=2) for k in range(4)])
                            if prop == "entropy" else graycoprops(reference, prop).mean())
                self.assertAlmostEqual(ours.loc[row, name], expected, places=9, msg=name)
            self.assertAlmostEqual(ours.loc[row, "max_probability"], reference.max(axis=(0, 1)).mean())

    def test_glcm_uses_only_pairs_inside_one_object(self):
        labels = np.array([[1, 1, 2, 2], [0, 1, 2, 0]])
        matrix = glcm(np.array([[0, 1, 3, 3], [2, 1, 3, 2]]), labels, TextureConfig(4, 1))
        self.assertEqual(matrix[0, 0, 0, 1], 0.5)      # Tek yatay çift (0, 1) ve simetriği.
        self.assertEqual(matrix[0, 0, 1, 3], 0)        # Nesneler arası çift sayılmaz.
        self.assertEqual(matrix[1, 0, 3, 3], 1)
        self.assertEqual(matrix[0].sum(axis=(1, 2)).tolist(), [1, 0, 1, 1])  # 45° yönünde geçerli çift yok.

    def test_values_outside_mask_do_not_matter(self):
        changed = self.image.copy()
        changed[self.labels == 0] = 255
        first, second = (extract_features(x, self.labels, LIMITS) for x in (self.image, changed))
        np.testing.assert_array_equal(first.to_numpy(), second.to_numpy())

    def test_normalized_texture_ignores_brightness_and_contrast(self):
        dim = (self.image // 4).astype(np.uint8)
        bright = (dim * 3 + 40).astype(np.uint8)
        first, second = (extract_features(x, self.labels, LIMITS) for x in (dim, bright))
        np.testing.assert_allclose(first[list(NORM_TEXTURE)], second[list(NORM_TEXTURE)])
        self.assertFalse(np.allclose(first[list(TEXTURE)], second[list(TEXTURE)]))

    def test_glcm_settings_do_not_change_normalized_texture(self):
        first, second = (extract_features(self.image, self.labels, LIMITS, t) for t in (TextureConfig(), TextureConfig(16, 2)))
        np.testing.assert_array_equal(first[list(NORM_TEXTURE)], second[list(NORM_TEXTURE)])
        self.assertFalse(np.allclose(first[list(TEXTURE)], second[list(TEXTURE)]))

    def test_constant_object_is_missing_not_zero(self):
        flat = np.full_like(self.image, 80)
        table = extract_features(flat, self.labels, LIMITS)
        self.assertTrue(table[list(NORM_TEXTURE)].isna().all().all())
        self.assertTrue(table[["correlation", "skewness", "kurtosis"]].isna().all().all())
        self.assertTrue((table["contrast"] == 0).all() and (table["entropy"] == 0).all())

    def test_border_objects_are_kept_but_not_valid(self):
        self.labels[0:4, 0:6] = 3
        table = extract_features(self.image, self.labels, LIMITS)
        self.assertEqual(table["valid"].tolist(), [1, 1, 0])
        self.assertEqual(len([c for c in table if c in FEATURES]), 24)

    def test_gaps_in_object_ids_keep_rows_together(self):
        gapped = np.where(self.labels == 2, 12, self.labels)
        first, second = (extract_features(self.image, x, LIMITS) for x in (self.labels, gapped))
        self.assertEqual(second["object_id"].tolist(), [1, 12])
        np.testing.assert_allclose(first.drop(columns="object_id"), second.drop(columns="object_id"))

    def test_quantization_edges(self):
        self.assertEqual(quantize(np.array([0, 0.03124, 0.03125, 1.0]), 32).tolist(), [0, 0, 1, 31])


if __name__ == "__main__":
    unittest.main()
