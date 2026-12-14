"""Проверки отбора тайлов на границе допустимой площади."""

import unittest

import torch

from tile_dataset import Sample, usable_tile


class TileFilterTest(unittest.TestCase):
    def setUp(self):
        # У восьми из шестнадцати пикселей маска открыта. Одного канала достаточно.
        self.tile = Sample(
            image=torch.zeros((3, 4, 4), dtype=torch.uint8),
            mask=torch.zeros((4, 4), dtype=torch.uint8),
            label=torch.zeros((4, 4), dtype=torch.uint8),
        )
        self.tile["image"][1] = 100
        self.tile["mask"][:2] = 255
        self.tile["label"][0, 0] = 255

    def accepted(self):
        return usable_tile(self.tile, min_fraction=0.5, min_edges=1)

    def test_exact_half_and_one_edge(self):
        self.assertTrue(self.accepted())

    def test_less_than_half_inside_mask(self):
        self.tile["mask"][1, 3] = 0
        self.assertFalse(self.accepted())

    def test_black_pixels_do_not_count_toward_half(self):
        self.tile["image"][:, 1, 3] = 0
        self.assertFalse(self.accepted())

    def test_no_edges(self):
        self.tile["label"].zero_()
        self.assertFalse(self.accepted())

    def test_edges_outside_mask(self):
        self.tile["label"].zero_()
        self.tile["label"][3, 3] = 255
        self.assertFalse(self.accepted())

    def test_edges_on_black_pixels(self):
        self.tile["mask"].fill_(255)
        self.tile["image"][:, 0, 0] = 0
        self.assertFalse(self.accepted())


if __name__ == "__main__":
    unittest.main()
