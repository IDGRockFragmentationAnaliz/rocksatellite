"""Показать случайный фрагмент Esri 1 м с линеаментами Ceccato 1:5000."""

import json
import math
import random
from pathlib import Path

import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import rasterio
import shapefile
import shapely
from matplotlib.collections import LineCollection
from rasterio.windows import Window
from shapely.geometry import shape

MANIFEST = Path(r"D:\Data\OrthophotoCrack\Bases\Ceccato_database\manifest.json")
SIZE = 512  # пикселей, 512 м на местности


def geometries(path, crs):
    if path.is_dir():
        files = list(path.glob("*.shp"))
        if len(files) != 1:
            raise ValueError(f"В {path} ожидается один шейпфайл, найдено {len(files)}")
        path = files[0]
    projection = path.with_suffix(".prj").read_text(encoding="utf-8-sig")
    if rasterio.crs.CRS.from_wkt(projection) != crs:
        raise ValueError(f"Система координат {path.name} отличается от системы координат карты")
    with shapefile.Reader(str(path)) as layer:
        return [
            shape(s.__geo_interface__)
            for s in layer.iterShapes()
            if s.shapeType != shapefile.NULL
        ]


def random_crop(seed=None):
    rng = random.Random(seed)
    record, = json.loads(MANIFEST.read_text(encoding="utf-8-sig"))
    root = MANIFEST.parent
    with rasterio.open(root / record["image"]) as src:
        area = shapely.union_all(geometries(root / record["mask"], src.crs))
        lines = geometries(root / record["traces"], src.crs)
        if area.is_empty or not lines:
            raise ValueError("Нет полигонов маски или линеаментов")
        shapely.prepare(area)
        tree = shapely.STRtree(lines)

        # Левый верхний угол выбираем на сетке исходных пикселей.
        bbox = src.window(*area.bounds)
        xmin = max(0, math.ceil(bbox.col_off))
        ymin = max(0, math.ceil(bbox.row_off))
        xmax = min(src.width, math.floor(bbox.col_off + bbox.width)) - SIZE
        ymax = min(src.height, math.floor(bbox.row_off + bbox.height)) - SIZE
        if xmin > xmax or ymin > ymax:
            raise ValueError(f"Область слишком мала для квадрата {SIZE} × {SIZE}")

        for _ in range(10_000):
            col, row = rng.randint(xmin, xmax), rng.randint(ymin, ymax)
            window = Window(col, row, SIZE, SIZE)
            left, bottom, right, top = src.window_bounds(window)
            square = shapely.box(left, bottom, right, top)
            if not area.covers(square):
                continue

            candidates = tree.geometries[tree.query(square)]
            parts = shapely.get_parts(shapely.intersection(candidates, square))
            segments = [
                np.asarray(part.coords)
                for part in parts
                if part.geom_type == "LineString" and part.length > 0
            ]
            if not segments or not src.dataset_mask(window=window).all():
                continue

            rgb = src.read((1, 2, 3), window=window)
            return np.moveaxis(rgb, 0, -1), (left, right, bottom, top), segments

    raise RuntimeError("Не удалось найти целый квадрат внутри маски со снимком и линеаментами")


def plot_crop(rgb, extent, segments):
    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.imshow(rgb, extent=extent, origin="upper", interpolation="nearest")
    overlay = LineCollection(segments, colors="black", linewidths=1.2, capstyle="round")
    overlay.set_path_effects([pe.withStroke(linewidth=3.2, foreground="white")])
    ax.add_collection(overlay, autolim=False)
    ax.set_axis_off()
    return fig


if __name__ == "__main__":
    plot_crop(*random_crop())
    plt.show()
