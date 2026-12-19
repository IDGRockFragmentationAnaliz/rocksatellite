"""Дообучение PiDiNet на тайлах image / label / mask из tile_dataset.py."""

import sys
import tomllib
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torch import nn
from tqdm.auto import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from rockedgesdetectors import NumpyImagenetAdapter
from rockedgesdetectors.edge_data import (
    IMAGENET_MEAN, IMAGENET_STD, EdgeManifestDataset, create_edge_loaders,
)
from rockedgesdetectors.pidinet.config import config_model
from rockedgesdetectors.pidinet.models import PiDiNet
from rockedgesdetectors.pyrcf.train.runner import print_metrics, seed_everything
from rockedgesdetectors.pyrcf.train.trainer import EpochMetrics
from rockedgesdetectors.pyrcf.train.validation_images import _panel
from rocknetmanager.save_checkpoint import save_checkpoint
from rocknetmanager.train import ModelTrain

CONFIG_PATH = PROJECT_ROOT / "config.toml"
CHECKPOINT_FOLDER = PROJECT_ROOT / "save_models" / "pidinet"
TEST_IMAGE_FOLDER = PROJECT_ROOT / "test_images"
RESUME_CHECKPOINT = None  # Например, CHECKPOINT_FOLDER / "checkpoint_010.pth"
EPOCHS = 99
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-3


def load_train_paths(config_path: Path = CONFIG_PATH) -> tuple[Path, Path]:
    with config_path.open("rb") as stream:
        settings = tomllib.load(stream).get("train-data", {})
    paths = []
    for key in ("train-manifest", "initial-checkpoint-pidinet"):
        value = settings.get(key)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{config_path}: укажите [train-data].{key}")
        path = config_path.parent / value.strip()
        if not path.is_file():
            raise FileNotFoundError(f"[train-data].{key}: файл не найден — {path}")
        paths.append(path)
    return paths[0], paths[1]


class PiDiNetDataset(EdgeManifestDataset):
    """Совместимость с прямой загрузкой отдельных примеров PiDiNet."""

    def __init__(self, manifest_path: Path, crop_size: int | None = None):
        super().__init__(manifest_path, crop_size=crop_size, crop_mode="center",
                         normalization="pidinet")


def create_optimizer(module: PiDiNet) -> torch.optim.Adam:
    conv, bn, relu = module.get_weights()
    return torch.optim.Adam(
        [
            {"params": conv, "weight_decay": WEIGHT_DECAY},
            {"params": bn, "weight_decay": 0.1 * WEIGHT_DECAY},
            {"params": relu, "weight_decay": 0.0},
        ],
        lr=LEARNING_RATE,
        betas=(0.9, 0.99),
    )


def load_pidinet(checkpoint_path: Path, device: torch.device, *, resume=False):
    module = PiDiNet(60, config_model("carv4"), dil=24, sa=True)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    # Исходные веса и сохранённые эпохи используют префикс DataParallel.
    model = nn.DataParallel(module).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    optimizer = create_optimizer(model.module)
    if resume:
        optimizer.load_state_dict(checkpoint["optimizer"])
        return model, optimizer, int(checkpoint["epoch"]) + 1
    return model, optimizer, 1


@torch.inference_mode()
def save_previews(model, paths, folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    predictor = NumpyImagenetAdapter(model, output_selector=lambda outputs: outputs[-1])
    predictor.eval()
    for path in paths:
        with Image.open(path) as source:
            image = np.array(source.convert("RGB"))
        probability = predictor(image)
        edges = np.rint(probability.clip(0, 1) * 255).astype(np.uint8)
        pair = np.concatenate((image, np.repeat(edges[..., None], 3, axis=2)), axis=1)
        Image.fromarray(pair).save(folder / f"{path.stem}.jpg", quality=95)


def create_loaders(manifest, validation_fraction, seed, num_workers, validation_crop_size=768,
                   *, crop_size=768, augment_flips=True, augment_rotations=True):
    return create_edge_loaders(
        manifest, normalization="pidinet", validation_fraction=validation_fraction,
        seed=seed, num_workers=num_workers, pin_memory=torch.cuda.is_available(),
        crop_size=crop_size, validation_crop_size=validation_crop_size,
        augment_flips=augment_flips, augment_rotations=augment_rotations,
    )


def save_comparison(path: Path, image, target, probability):
    """Четыре панели RCF с обратной нормализацией RGB для PiDiNet."""
    rgb = image.permute(1, 2, 0).numpy() * IMAGENET_STD + IMAGENET_MEAN
    bgr = np.rint(rgb[..., ::-1] * 255).clip(0, 255).astype(np.uint8)
    target = target.numpy()
    ignored = target == 2
    label = np.where(ignored, 64, (target == 1) * 255).astype(np.uint8)
    probability = probability.detach().cpu().numpy().clip(0, 1)
    prediction = np.rint(probability * 255).astype(np.uint8)
    alpha = probability[..., None]
    orange = np.array([0, 90, 255], dtype=np.float32)
    overlay = np.rint(bgr * (1 - alpha) + orange * alpha).astype(np.uint8)
    overlay[ignored] = bgr[ignored] // 3
    prediction[ignored] = 64
    comparison = np.vstack((
        np.hstack((_panel(bgr, "Input"), _panel(overlay, "PiDiNet overlay"))),
        np.hstack((_panel(label, "Ground truth"), _panel(prediction, "PiDiNet probability"))),
    ))
    ok, encoded = cv2.imencode(".jpg", comparison)
    if not ok:
        raise OSError(f"Не удалось сохранить сводку: {path}")
    encoded.tofile(path)


def run_epoch(model, loader, device, epoch, *, optimizer=None, image_folder=None, image_limit=None):
    """Общая функция потерь для обучения и проверки пяти выходов PiDiNet."""
    training = optimizer is not None
    model.train(training)
    split = "train" if training else "validation"
    if not training and image_folder is not None:
        image_folder.mkdir(parents=True, exist_ok=True)
    total = fused = positives = 0.0
    progress = tqdm(loader, desc=f"PiDiNet {split} {epoch}")
    with torch.set_grad_enabled(training):
        for index, (images, targets) in enumerate(progress):
            if training:
                optimizer.zero_grad(set_to_none=True)
                if not (targets != 2).any():
                    continue
            outputs = model(images.to(device, non_blocking=True))
            target = targets.to(device, non_blocking=True)
            losses = [ModelTrain.cross_entropy_loss(out, target, 1.1) for out in outputs]
            loss = sum(losses)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"PiDiNet {split}: некорректная ошибка на эпохе {epoch}")
            if training:
                loss.backward()
                optimizer.step()
            elif image_folder is not None and (image_limit is None or index < image_limit):
                # Загрузчик выдаёт по одному тайлу и не перемешивает проверочную выборку.
                subset = loader.dataset
                name = subset.dataset.samples[subset.indices[index]].image.stem
                save_comparison(image_folder / f"{index + 1:04d}_{name}.jpg",
                                images[0], targets[0, 0], outputs[-1][0, 0])
            total += loss.item()
            fused += losses[-1].item()
            positives += (targets == 1).sum().item()
            progress.set_postfix(loss=f"{total / (index + 1):.3f}")
    batches = len(loader)
    metrics = EpochMetrics(total / batches, fused / batches, positives / batches, batches)
    print_metrics(epoch, split, metrics)
    return metrics


def run_training(
    train_manifest: Path,
    initial_checkpoint: Path,
    checkpoint_folder: Path,
    *,
    epochs: int = EPOCHS,
    resume_checkpoint: Path | None = None,
    test_image_folder: Path = TEST_IMAGE_FOLDER,
    num_workers: int = 2,
    validation_fraction: float = 0.1,
    save_validation_images: bool = True,
    validation_image_limit: int | None = None,
    validation_crop_size: int = 768,
    seed: int = 42,
    crop_size: int = 768,
    augment_flips: bool = True,
    augment_rotations: bool = True,
) -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("Для обучения PiDiNet требуется CUDA")

    if validation_image_limit is not None and (
        type(validation_image_limit) is not int or validation_image_limit < 1
    ):
        raise ValueError("validation_image_limit должен быть положительным целым числом или None")
    seed_everything(seed)
    train, validation = create_loaders(
        train_manifest, validation_fraction, seed, num_workers, validation_crop_size,
        crop_size=crop_size, augment_flips=augment_flips, augment_rotations=augment_rotations,
    )
    device = torch.device("cuda")
    model, optimizer, start_epoch = load_pidinet(
        resume_checkpoint or initial_checkpoint, device,
        resume=resume_checkpoint is not None,
    )
    if start_epoch > epochs:
        raise ValueError(f"Первая эпоха {start_epoch} больше заданного числа эпох {epochs}")

    print(f"PiDiNet: train={len(train.dataset)}, "
          f"validation={len(validation.dataset) if validation is not None else 0}")

    def validate(epoch):
        if validation is None:
            return None
        folder = checkpoint_folder / "validation" / f"epoch_{epoch:03d}"
        return run_epoch(
            model, validation, device, epoch, image_limit=validation_image_limit,
            image_folder=folder if save_validation_images else None,
        )

    # Отдельные снимки без разметки остаются опциональными и не входят в метрики.
    previews = sorted(
        p for p in test_image_folder.glob("*")
        if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
    )
    preview_folder = checkpoint_folder / "previews"
    if resume_checkpoint is None:
        if save_validation_images:
            validate(0)
        if previews:
            save_previews(model, previews, preview_folder / "epoch_000")

    for epoch in range(start_epoch, epochs + 1):
        print(f"PiDiNet: эпоха {epoch}/{epochs}")
        training = run_epoch(model, train, device, epoch, optimizer=optimizer)
        checked = validate(epoch)
        save_checkpoint(
            {
                "epoch": epoch,
                "state_dict": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "metrics": {
                    "train": asdict(training),
                    "validation": asdict(checked) if checked is not None else None,
                },
            },
            epoch, checkpoint_folder,
        )
        if previews:
            save_previews(model, previews, preview_folder / f"epoch_{epoch:03d}")


def main():
    try:
        manifest, initial = load_train_paths()
    except (OSError, ValueError) as error:
        raise SystemExit(f"Ошибка конфигурации PiDiNet: {error}") from None
    run_training(manifest, initial, CHECKPOINT_FOLDER, resume_checkpoint=RESUME_CHECKPOINT)


if __name__ == "__main__":
    main()
