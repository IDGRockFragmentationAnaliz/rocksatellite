"""Чтение мозаики VRT и её разметки окнами в сетке Tiler."""

from contextlib import ExitStack
from pathlib import Path

import numpy as np
import rasterio
import shapefile
import torch
from rasterio.enums import ColorInterp
from rasterio.features import rasterize
from rasterio.transform import array_bounds
from rasterio.windows import Window

from rocknetmanager import Sample, Tiler
from rocknetmanager.manager_shapefile.mask_load import label_prepare, mask_prepare
from rocknetmanager.manager_shapefile.shape_load import shape_load


def _vector_reader(path: Path, src, field: str):
    """SHP с .prj использует координаты карты, без .prj — пиксели (x, -y)."""
    if path.is_dir():
        files = list(path.glob("*.shp"))
        if len(files) != 1:
            raise ValueError(f"{path}: ожидается один .shp, найдено {len(files)}")
        path = files[0]

    expected = "POLYGON" if field == "mask" else "POLYLINE"
    prj = path.with_suffix(".prj")
    if not prj.exists():
        lines, kind = shape_load(path)
        if not kind.startswith(expected):
            raise ValueError(f"{path}: ожидался {expected}, получен {kind}")
        draw = mask_prepare if field == "mask" else label_prepare

        def read_pixels(window):
            offset = np.array([window.col_off, window.row_off], dtype=np.int32)
            return draw([line - offset for line in lines], (window.height, window.width))

        return read_pixels

    crs = rasterio.crs.CRS.from_wkt(prj.read_text(encoding="utf-8-sig"))
    if crs != src.crs:
        raise ValueError(f"{path}: CRS разметки {crs} не совпадает с CRS VRT {src.crs}")

    with shapefile.Reader(str(path)) as layer:
        if not layer.shapeTypeName.startswith(expected):
            raise ValueError(f"{path}: ожидался {expected}, получен {layer.shapeTypeName}")
        shapes = [s for s in layer.iterShapes() if s.shapeType != shapefile.NULL]
    if not shapes:
        raise ValueError(f"{path}: слой не содержит геометрии")
    boxes = np.asarray([s.bbox for s in shapes])
    geometries = [s.__geo_interface__ for s in shapes]

    def read_map(window):
        transform = src.window_transform(window)
        size = (window.height, window.width)
        west, south, east, north = array_bounds(*size, transform)
        hits = np.flatnonzero(
            (boxes[:, 0] <= east) & (boxes[:, 2] >= west)
            & (boxes[:, 1] <= north) & (boxes[:, 3] >= south)
        )
        if not hits.size:
            return np.zeros(size, dtype=np.uint8)
        return rasterize(
            [geometries[i] for i in hits], out_shape=size, transform=transform,
            default_value=255, dtype="uint8",
        )

    return read_map


def _annotation_reader(stack, path: Path, src, field: str):
    if path.is_dir() or path.suffix.lower() == ".shp":
        return _vector_reader(path, src, field)

    layer = stack.enter_context(rasterio.open(path))
    if layer.shape != src.shape:
        raise ValueError(f"{path}: размер {field} {layer.shape} не совпадает с VRT {src.shape}")
    if layer.crs and (layer.crs != src.crs or not layer.transform.almost_equals(src.transform)):
        raise ValueError(f"{path}: геопривязка {field} не совпадает с VRT")

    def read_raster(window):
        return layer.read(1, window=window, masked=True, out_dtype="uint8").filled(0)

    return read_raster


def _image_bands(src):
    colors = src.colorinterp
    rgb = (ColorInterp.red, ColorInterp.green, ColorInterp.blue)
    if all(color in colors for color in rgb):
        bands = [colors.index(color) + 1 for color in rgb]
    elif src.count == 1 or (src.count == 2 and ColorInterp.alpha in colors):
        bands = [1]
    elif src.count >= 3:
        bands = [1, 2, 3]
    else:
        raise ValueError(f"{src.name}: нужен одноканальный или RGB-снимок")
    if any(src.dtypes[i - 1] != "uint8" for i in bands):
        raise ValueError(f"{src.name}: для RCF нужны 8-битные каналы VRT (Byte)")
    return bands


def iter_vrt_tiles(paths: dict[str, Path], tiler: Tiler):
    """Возвращает тайлы и координаты относительно исходного снимка."""
    with ExitStack() as stack:
        src = stack.enter_context(rasterio.open(paths["image"]))
        bands = _image_bands(src)
        read_mask = _annotation_reader(stack, paths["mask"], src, "mask")
        read_label = _annotation_reader(stack, paths["label"], src, "label")
        h, w = tiler.height, tiler.width
        pad_y, _, _, rows = tiler._axis_layout(src.height, h, tiler.stride_height)
        pad_x, _, _, cols = tiler._axis_layout(src.width, w, tiler.stride_width)

        for row in range(rows):
            top = row * tiler.stride_height - pad_y
            for col in range(cols):
                left = col * tiler.stride_width - pad_x
                # Читаем только пересечение со снимком. Отступы остаются нулевыми.
                window = Window(left, top, w, h).crop(src.height, src.width)
                mask = read_mask(window)
                if not mask.any():
                    continue
                label = read_label(window)
                if not np.any((label >= 128) & (mask >= 128)):
                    continue

                image = src.read(bands, window=window)
                missing = src.dataset_mask(window=window) == 0
                mask[missing] = 0
                image[:, missing] = 0
                if len(bands) == 1:
                    image = np.repeat(image, 3, axis=0)

                if window.height != h or window.width != w:
                    y, x = window.row_off - top, window.col_off - left
                    pad = ((y, h - window.height - y), (x, w - window.width - x))
                    image = np.pad(image, ((0, 0), *pad))
                    mask = np.pad(mask, pad)
                    label = np.pad(label, pad)
                yield Sample(
                    image=torch.from_numpy(image),
                    mask=torch.from_numpy(mask),
                    label=torch.from_numpy(label),
                ), top, left
