"""Показать случайный фрагмент Esri 4 м внутри area с разметкой линеаментов."""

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

DATA = Path(r"D:\Data\OrthophotoCrack\Bases\Thompson_database\data")
MAP = DATA / "map_4m.vrt"
AREA = DATA / "area" / "area.shp"
LINES = DATA / "lineaments" / "Remotely_Mapped_Lineaments.shp"
SIZE = 512  # пикселей, 2048 м на местности


def geometries(path, crs):
    projection = path.with_suffix(".prj").read_text(encoding="utf-8")
    if rasterio.crs.CRS.from_wkt(projection) != crs:
        raise ValueError(f"Система координат {path.name} отличается от {MAP.name}")
    with shapefile.Reader(str(path)) as layer:
        return [
            shapely.geometry.shape(s.__geo_interface__)
            for s in layer.iterShapes()
            if s.shapeType != shapefile.NULL
        ]


def random_crop(seed=None):
    rng = random.Random(seed)
    with rasterio.open(MAP) as src:
        area = shapely.union_all(geometries(AREA, src.crs))
        lines = geometries(LINES, src.crs)
        if area.is_empty or not lines:
            raise ValueError("Нет полигонов area или линеаментов")
        shapely.prepare(area)

        # Выбираем левый верхний угол на сетке исходных пикселей.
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

            parts = shapely.get_parts(shapely.intersection(lines, square))
            segments = [np.asarray(p.coords) for p in parts if p.geom_type == "LineString" and p.length > 0]
            if not segments:
                continue

            # Альфа-канал VRT равен нулю в местах без снимка.
            rgba = src.read((1, 2, 3, 4), window=window)
            if np.all(rgba[3] == 255):
                rgb = np.moveaxis(rgba[:3], 0, -1)
                return rgb, (left, right, bottom, top), segments

    raise RuntimeError("Не удалось найти целый квадрат внутри area со снимком и линеаментами")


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
