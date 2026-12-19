"""Fine-tune RCF on image/edge[/mask] manifest pairs."""

import sys
import tomllib
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = PROJECT_ROOT / "config.toml"


def resolve_config_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def load_train_paths(config_path: Path = CONFIG_PATH) -> tuple[Path, Path]:
    if not config_path.is_file():
        raise ValueError(
            f"Config not found: {config_path}. Copy config.example.toml to "
            "config.toml in the project root and set [train-data].train-manifest "
            "and [train-data].initial-checkpoint-rcf."
        )

    with config_path.open("rb") as config_file:
        config = tomllib.load(config_file)

    train_data = config.get("train-data")
    if not isinstance(train_data, dict):
        raise ValueError("Config must contain a [train-data] section.")

    paths = []
    for key in ("train-manifest", "initial-checkpoint-rcf"):
        value = train_data.get(key)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"[train-data].{key} must be a nonempty path string.")
        path = resolve_config_path(value)
        if not path.is_file():
            raise ValueError(f"File for [train-data].{key} not found: {path}")
        paths.append(path)
    return paths[0], paths[1]


def main():
    try:
        train_manifest, initial_checkpoint = load_train_paths()
    except (OSError, ValueError) as error:
        raise SystemExit(f"RCF configuration error: {error}") from None

    # Support direct execution from PyCharm or any working directory.
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))
    from rockedgesdetectors.pyrcf.train import TrainingConfig, run_training

    train_config = TrainingConfig(
        train_manifest=train_manifest,
        initial_checkpoint=initial_checkpoint,
        resume_checkpoint=None,
        checkpoint_folder=PROJECT_ROOT / "save_models" / "rcf",
        epochs=10,
        crop_size=768,
        batch_size=1,
        accumulation_steps=10,
        num_workers=2,
        validation_fraction=0.1,
        save_validation_images=True,
        validation_image_limit=None,  # Все примеры. Для первых пяти укажите 5.
        seed=42,
        learning_rate=1e-6,
        momentum=0.9,
        weight_decay=2e-4,
        lr_step_size=3,
        lr_gamma=0.1,
        negative_pixel_weight=1.1,
        label_threshold=0.5,
        ignore_ambiguous=True,
        min_edge_pixels_per_crop=5,
        crop_attempts=10,
        gradient_clip_norm=10000.0,
        augment_flips=True,
        augment_rotations=True,
        save_every_epochs=1,
        device="cuda",
    )

    run_training(train_config)


if __name__ == "__main__":
    main()
