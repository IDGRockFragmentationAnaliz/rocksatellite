"""Проверки отбора тайлов на границе допустимой площади."""

import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import shapefile
import torch

from tile_dataset import Sample, Tiler, iter_source_tiles, usable_tile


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


@unittest.skipUnless(find_spec("rasterio"), "Для VRT нужен rasterio")
class VrtTileTest(unittest.TestCase):
    def setUp(self):
        import rasterio
        from rasterio.transform import from_origin

        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.transform = from_origin(300000, 6100000, 4, 4)
        self.crs = rasterio.crs.CRS.from_epsg(32632)

    def raster(self, name, data):
        import rasterio
        from rasterio.shutil import copy

        path = self.root / name
        tif = path.with_suffix(".tif")
        with rasterio.open(
            tif, "w", driver="GTiff", width=data.shape[2], height=data.shape[1],
            count=data.shape[0], dtype="uint8", transform=self.transform, crs=self.crs,
        ) as dst:
            dst.write(data)
        if path.suffix.lower() == ".vrt":
            copy(tif, path, driver="VRT")
        return path

    def vector(self, name, method, pixels):
        path = self.root / name
        with shapefile.Writer(str(path)) as layer:
            layer.field("id", "N")
            getattr(layer, method)([[self.transform * pt for pt in pixels]])
            layer.record(1)
        path.with_suffix(".prj").write_text(self.crs.to_wkt(), encoding="utf-8")
        return path

    def test_map_coordinates_alpha_and_padding(self):
        rgba = np.full((4, 4, 4), 255, dtype=np.uint8)
        rgba[:3] = np.array([11, 22, 33], dtype=np.uint8)[:, None, None]
        rgba[3, 0, 0] = 0
        paths = {
            "image": self.raster("map.VRT", rgba),
            "mask": self.vector("area.shp", "poly", [(0, 0), (3, 0), (3, 4), (0, 4), (0, 0)]),
            "label": self.vector("traces.shp", "line", [(0.5, 1.5), (3.5, 1.5)]),
        }
        (tile, top, left), = iter_source_tiles(paths, Tiler((6, 6), (3, 3)))
        self.assertEqual((top, left), (-1, -1))
        self.assertEqual(tile["image"][:, 2, 2].tolist(), [11, 22, 33])
        self.assertFalse(tile["image"][:, 1, 1].any())
        mask = torch.zeros((6, 6), dtype=torch.uint8)
        mask[1:5, 1:4] = 255
        mask[1, 1] = 0
        self.assertTrue(torch.equal(tile["mask"], mask))
        label = torch.zeros_like(mask)
        label[2, 1:5] = 255
        self.assertTrue(torch.equal(tile["label"], label))

    def test_grayscale_with_raster_annotations_and_stride(self):
        gray = np.arange(1, 25, dtype=np.uint8).reshape(1, 4, 6)
        edges = np.zeros_like(gray)
        edges[0, 1, 3] = 255
        paths = {
            "image": self.raster("gray.vrt", gray),
            "mask": self.raster("mask.tif", np.full_like(gray, 255)),
            "label": self.raster("lines.tif", edges),
        }
        tiles = list(iter_source_tiles(paths, Tiler((4, 4), (2, 2))))
        self.assertEqual([(y, x) for _, y, x in tiles], [(0, 0), (0, 2)])
        for tile, _, x in tiles:
            expected = np.repeat(gray[:, :, x:x + 4], 3, axis=0)
            np.testing.assert_array_equal(tile["image"].numpy(), expected)
            self.assertEqual(tile["label"][1, 3 - x], 255)

    def test_reject_mismatched_crs(self):
        import rasterio

        area = self.vector("area.shp", "poly", [(0, 0), (4, 0), (4, 4), (0, 4), (0, 0)])
        area.with_suffix(".prj").write_text(rasterio.crs.CRS.from_epsg(4326).to_wkt())
        paths = {
            "image": self.raster("map.vrt", np.ones((3, 4, 4), dtype=np.uint8)),
            "mask": area,
            "label": self.vector("lines.shp", "line", [(0, 1), (3, 1)]),
        }
        with self.assertRaisesRegex(ValueError, "CRS"):
            list(iter_source_tiles(paths, Tiler((4, 4), (2, 2))))


if __name__ == "__main__":
    unittest.main()
