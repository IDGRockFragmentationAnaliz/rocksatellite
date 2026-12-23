"""Показать случайный фрагмент ортофото PNOA с линеаментами Sierra del Aramo."""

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

MANIFEST = Path(r"D:\Data\OrthophotoCrack\Bases\Araujo_database\manifest.json")
RESOLUTION = 1 # 0.5, 1 или 2 м/пиксель. None — случайная запись манифеста
SIZE = 512  # сторона фрагмента в пикселях
SEED = None  # целое число для повторяемого выбора, None — случайный фрагмент
MAX_ATTEMPTS = 10_000

FIGSIZE = (8, 8)
LINE_COLOR = "black"
LINE_WIDTH = 1.2
OUTLINE_COLOR = "white"
OUTLINE_WIDTH = 3.2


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


def crop_record(src, record, rng):
    root = MANIFEST.parent
    area = shapely.union_all(geometries(root / record["mask"], src.crs))
    lines = geometries(root / record["traces"], src.crs)
    if area.is_empty or not lines:
        raise ValueError("Нет полигонов маски или линеаментов")
    shapely.prepare(area)
    tree = shapely.STRtree(lines)

    bbox = src.window(*area.bounds)
    xmin = max(0, math.ceil(bbox.col_off))
    ymin = max(0, math.ceil(bbox.row_off))
    xmax = min(src.width, math.floor(bbox.col_off + bbox.width)) - SIZE
    ymax = min(src.height, math.floor(bbox.row_off + bbox.height)) - SIZE
    if xmin > xmax or ymin > ymax:
        raise ValueError(f"Область слишком мала для квадрата {SIZE} × {SIZE}")

    for _ in range(MAX_ATTEMPTS):
        window = Window(rng.randint(xmin, xmax), rng.randint(ymin, ymax), SIZE, SIZE)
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


def random_crop(seed=SEED, resolution=RESOLUTION):
    rng = random.Random(seed)
    records = json.loads(MANIFEST.read_text(encoding="utf-8-sig"))
    if not records:
        raise ValueError(f"Манифест {MANIFEST} пуст")
    rng.shuffle(records)
    for record in records:
        with rasterio.open(MANIFEST.parent / record["image"]) as src:
            if resolution is None or src.res == (resolution, resolution):
                return crop_record(src, record, rng)
    raise ValueError(f"В {MANIFEST} нет снимка с разрешением {resolution} м")


def plot_crop(rgb, extent, segments):
    fig = plt.figure(figsize=FIGSIZE)
    resolution = (extent[1] - extent[0]) / rgb.shape[1]
    fig.canvas.manager.set_window_title(f"Sierra del Aramo — {resolution:g} м/пиксель")
    ax = fig.add_axes((0, 0, 1, 1))
    ax.imshow(rgb, extent=extent, origin="upper", interpolation="nearest")
    overlay = LineCollection(segments, colors=LINE_COLOR, linewidths=LINE_WIDTH, capstyle="round")
    overlay.set_path_effects([pe.withStroke(linewidth=OUTLINE_WIDTH, foreground=OUTLINE_COLOR)])
    ax.add_collection(overlay, autolim=False)
    ax.set_axis_off()
    return fig


if __name__ == "__main__":
    plot_crop(*random_crop())
    plt.show()
