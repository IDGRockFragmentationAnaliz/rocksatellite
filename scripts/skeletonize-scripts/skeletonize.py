"""Скелетизация карт границ методом Couprie, как в rockpidinettrain.

python scripts/skeletonize-scripts/skeletonize.py D:/Data/site/rcf/edges
python scripts/skeletonize-scripts/skeletonize.py D:/Data/sites --pattern "*_bsds500.png"

Вход — один PNG, папка карт или набор <снимок>/rcf/edges/*.png.
Результаты сохраняются под исходными именами в edges_thin рядом с edges.
Для произвольной папки карт edges_thin создаётся внутри неё.
"""

import argparse
import sys
import tomllib
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Для запуска из PyCharm можно указать путь здесь или в [validation].folder_validation.
INPUT_PATH = None
LAMBDA = 0
THRESHOLD = 32


def configured_input() -> Path:
    config_path = PROJECT_ROOT / "config.toml"
    if config_path.is_file():
        with config_path.open("rb") as stream:
            folder = tomllib.load(stream).get("validation", {}).get("folder_validation")
        if folder:
            return PROJECT_ROOT / folder
    raise ValueError("Укажите входной PNG или папку в аргументах, INPUT_PATH или config.toml.")


def find_maps(path: Path, pattern: str) -> list[Path]:
    if path.is_file():
        if path.suffix.lower() != ".png":
            raise ValueError(f"Ожидается карта границ в формате PNG: {path}")
        return [path]
    if not path.is_dir():
        raise FileNotFoundError(f"Нет файла или папки: {path}")

    # На уровне набора или снимка не захватываем исходные фото, маски и разметку.
    folders = [path / "rcf/edges", *path.glob("*/rcf/edges")]
    folders = [folder for folder in folders if folder.is_dir()] or [path]
    maps = sorted(
        image for folder in folders for image in folder.glob("*.png")
        if image.is_file() and image.match(pattern)
    )
    if not maps:
        raise ValueError(f"В {path} не найдены карты PNG по шаблону {pattern}")
    return maps


def skeletonize(source: Path, lam: int, threshold: int, progress: bool) -> Path:
    from pygradskeleton import couprie

    # imdecode/imencode поддерживают пути с кириллицей в Windows.
    data = np.fromfile(source, dtype=np.uint8)
    edges = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE) if data.size else None
    if edges is None:
        raise ValueError(f"Не удалось прочитать карту границ: {source}")

    thin = couprie(edges, lam=lam, threshold=threshold, progress=progress)
    folder = source.parent
    if folder.name.lower() == "edges":
        folder = folder.parent
    output = folder / "edges_thin" / source.name
    output.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(".png", thin)
    if not ok:
        raise OSError(f"Не удалось закодировать PNG: {output}")
    encoded.tofile(output)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("input", nargs="?", type=Path, default=INPUT_PATH, help="PNG или каталог")
    parser.add_argument("--pattern", default="*.png", help="Шаблон имён карт в каталоге")
    parser.add_argument("--lam", type=int, default=LAMBDA, help="Параметр lambda метода Couprie")
    parser.add_argument("--threshold", type=int, default=THRESHOLD, help="Порог от 0 до 255")
    parser.add_argument("--no-progress", action="store_true", help="Скрыть прогресс внутри карты")
    args = parser.parse_args()
    if not 0 <= args.threshold <= 255:
        parser.error("--threshold должен быть от 0 до 255")

    path = args.input or configured_input()
    maps = find_maps(path.resolve(), args.pattern)
    print(f"Карт: {len(maps)}, lambda={args.lam}, threshold={args.threshold}")
    for index, source in enumerate(maps, 1):
        print(f"[{index}/{len(maps)}] {source}", flush=True)
        output = skeletonize(source, args.lam, args.threshold, not args.no_progress)
        print(f"  -> {output}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, cv2.error) as error:
        raise SystemExit(f"Ошибка скелетизации: {error}") from None
