"""Нарезка изображений, линий и масок из исходных JSON-манифестов для RCF."""

import csv
import json
import sys
import tomllib
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from torchvision.io import write_png

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from rocknetmanager import Sample, Tiler, save_tile


def required_path(value, root: Path, field: str) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} должен содержать путь")
    return (root / value.strip()).resolve()


def read_sources(manifest: Path) -> list[dict[str, Path]]:
    if manifest.is_dir():
        manifest = manifest / "manifest.json"
    records = json.loads(manifest.read_text(encoding="utf-8-sig"))
    if not isinstance(records, list) or not records:
        raise ValueError(f"{manifest}: ожидается непустой список снимков")

    sources = []
    for index, record in enumerate(records, 1):
        where = f"{manifest}, запись {index}"
        if not isinstance(record, dict):
            raise ValueError(f"{where}: ожидается объект с image, traces и mask")
        paths = {}
        for key in ("image", "traces", "mask"):
            path = required_path(record.get(key), manifest.parent, f"{where}, {key}")
            if not path.exists() or (key == "image" and not path.is_file()):
                raise FileNotFoundError(f"{where}: не найден {key} — {path}")
            paths["label" if key == "traces" else key] = path
        sources.append(paths)
    return sources


def usable_tile(tile: Sample, min_fraction: float, min_edges: int) -> bool:
    # Как в EdgeManifestDataset, игнорируем чёрные пиксели и область вне маски.
    valid = tile["mask"].numpy() >= 128
    valid &= tile["image"].numpy().any(axis=0)
    count = np.count_nonzero(valid)
    if count == 0 or count < min_fraction * valid.size:
        return False

    edges = tile["label"].numpy() >= 128
    return np.count_nonzero(valid & edges) >= min_edges


def iter_source_tiles(paths: dict[str, Path], tiler: Tiler):
    if paths["image"].suffix.lower() == ".vrt":
        # Для прежних наборов с PNG зависимость от rasterio не нужна.
        try:
            from vrt_tiles import iter_vrt_tiles
        except ModuleNotFoundError as error:
            if error.name == "rasterio":
                raise RuntimeError("Для чтения VRT установите rasterio") from error
            raise
        yield from iter_vrt_tiles(paths, tiler)
        return

    sample = Sample.load_sample(paths, thickness=1)
    pad_left, pad_top, _, _ = tiler.get_padding(sample)
    for tile, top, left in tiler.iter_with_coordinates(sample):
        yield tile, top - pad_top, left - pad_left


def tile_source(
    paths: dict[str, Path],
    prefix: str,
    tiler: Tiler,
    min_fraction: float,
    min_edges: int,
    root: Path,
    writer,
) -> int:
    data = root / "data"
    (data / "mask").mkdir(parents=True, exist_ok=True)
    count = 0

    for tile, top, left in iter_source_tiles(paths, tiler):
        if not usable_tile(tile, min_fraction, min_edges):
            continue

        # Координаты относительно исходного снимка, включая отступы по краям.
        name = f"{prefix}_y{top:05d}_x{left:05d}"
        image, label = save_tile(tile, data, name)
        mask = data / "mask" / f"{name}.png"
        write_png(tile["mask"].unsqueeze(0), str(mask))
        writer.writerow(p.relative_to(root).as_posix() for p in (image, label, mask))
        count += 1
    return count


def prepare(config_path: Path = PROJECT_ROOT / "config.toml") -> int:
    with config_path.open("rb") as stream:
        config = tomllib.load(stream)
    train = config.get("train-data", {})
    manifests = train.get("initial-train-manifest")
    if not isinstance(manifests, list) or not manifests:
        raise ValueError("[train-data].initial-train-manifest должен быть списком путей")
    output = required_path(
        train.get("train-manifest"), config_path.parent, "[train-data].train-manifest"
    )

    settings = config.get("tiling", {})
    size = settings.get("size", 1024)
    if type(size) is not int or size < 1:
        raise ValueError("[tiling].size должен быть положительным целым числом")
    stride = settings.get("stride", max(1, size // 2))
    min_fraction = settings.get("min-valid-fraction", 0.5)
    if type(min_fraction) not in (int, float) or not 0 <= min_fraction <= 1:
        raise ValueError("[tiling].min-valid-fraction должен быть в диапазоне от 0 до 1")
    min_edges = settings.get("min-edge-pixels", 1)
    if type(stride) is not int or type(min_edges) is not int or min_edges < 1:
        raise ValueError("В [tiling] нужны целые числа, min-edge-pixels >= 1")
    tiler = Tiler(size=(size, size), stride=(stride, stride))

    sources = []
    for value in manifests:
        manifest = required_path(value, config_path.parent, "initial-train-manifest")
        sources.extend(read_sources(manifest))

    output.parent.mkdir(parents=True, exist_ok=True)
    total = 0
    # До завершения нарезки сохраняем прежний набор и манифест без изменений.
    with TemporaryDirectory(dir=output.parent) as tmp:
        root = Path(tmp)
        staged = root / output.name
        with staged.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
            for index, paths in enumerate(sources, 1):
                prefix = f"{index:04d}_{paths['image'].stem}"
                saved = tile_source(
                    paths, prefix, tiler, min_fraction, min_edges, root, writer
                )
                print(f"[{index}/{len(sources)}] {paths['image'].name}: {saved}", flush=True)
                total += saved

        if not total:
            raise ValueError("Нет пригодных тайлов. Проверьте маски, линии и настройки [tiling]")
        for folder in (root / "data").iterdir():
            target = output.parent / "data" / folder.name
            target.mkdir(parents=True, exist_ok=True)
            for png in folder.iterdir():
                png.replace(target / png.name)
        staged.replace(output)

    print(f"Сохранено тайлов: {total}. Манифест: {output}")
    return total


if __name__ == "__main__":
    try:
        prepare()
    except (OSError, ValueError, RuntimeError) as error:
        raise SystemExit(f"Ошибка подготовки данных: {error}") from None
