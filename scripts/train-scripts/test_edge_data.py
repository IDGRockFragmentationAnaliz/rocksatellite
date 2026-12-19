"""Совпадение геометрии, классов и разбиения для RCF и PiDiNet."""

import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

import numpy as np
import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import train_pidinet
from rockedgesdetectors.edge_data import BGR_MEAN, IMAGENET_MEAN, IMAGENET_STD, EdgeManifestDataset
from rockedgesdetectors.pyrcf.train import runner


def restore_rgb(tensor, network):
    pixels = tensor.permute(1, 2, 0).numpy()
    if network == "rcf":
        pixels = (pixels + BGR_MEAN)[..., ::-1]
    else:
        pixels = (pixels * IMAGENET_STD + IMAGENET_MEAN) * 255
    return np.rint(pixels).astype(np.uint8)


class SharedLoaderTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        rows, cols = np.indices((13, 13), dtype=np.uint8)
        self.image = np.stack((rows + 1, cols + 20, rows * 13 + cols), axis=2)
        self.image[5, 6] = 0
        edges = np.zeros_like(rows)
        edges[2:10, 4] = 255
        edges[7, 9] = 127
        mask = np.full_like(rows, 255)
        mask[:4, :5] = 0
        self.label = (edges >= 128).astype(np.float32)
        self.label[(mask == 0) | (edges == 127) | ~self.image.any(axis=2)] = 2
        for name, array in (("rgb", self.image), ("edges", edges), ("mask", mask)):
            Image.fromarray(array).save(root / f"{name}.png")
        self.manifest = root / "train.lst"
        self.manifest.write_text("rgb.png\tedges.png\tmask.png\n" * 10, encoding="utf-8")

    def test_rotations_and_reflections_keep_all_classes_aligned(self):
        for network in ("rcf", "pidinet"):
            dataset = EdgeManifestDataset(
                self.manifest, normalization=network, crop_size=None,
                augment=True, augment_rotations=True,
            )
            for turns in range(4):
                for flips in ((), (0,), (1,), (0, 1)):
                    with self.subTest(network=network, turns=turns, flips=flips):
                        dataset.rng = Mock()
                        dataset.rng.randrange.return_value = turns
                        dataset.rng.random.side_effect = [0.0 if i in flips else 0.9 for i in (0, 1)]
                        image, label = dataset[0]
                        expected = np.flip(np.rot90(self.image, turns), flips)
                        target = np.flip(np.rot90(self.label, turns), flips)
                        np.testing.assert_array_equal(restore_rgb(image, network), expected)
                        np.testing.assert_array_equal(label[0].numpy(), target)

    def test_two_networks_use_same_split_crops_and_augmentations(self):
        cfg = runner.TrainingConfig(
            self.manifest, Path("weights"), Path("output"), device="cpu",
            num_workers=0, crop_size=9, seed=42, validation_fraction=0.2,
            augment_flips=True, augment_rotations=True,
        )
        rcf_train, rcf_val = runner.create_loaders(cfg)
        pid_train, pid_val = train_pidinet.create_loaders(
            self.manifest, 0.2, 42, 0, crop_size=9, validation_crop_size=9,
        )
        self.assertEqual(rcf_train.dataset.indices, pid_train.dataset.indices)
        self.assertEqual(rcf_val.dataset.indices, pid_val.dataset.indices)
        for _ in range(2):
            for (rcf, y1), (pid, y2) in zip(rcf_train, pid_train, strict=True):
                np.testing.assert_array_equal(restore_rgb(rcf[0], "rcf"), restore_rgb(pid[0], "pidinet"))
                self.assertTrue(torch.equal(y1, y2))
            for loader, network in ((rcf_val, "rcf"), (pid_val, "pidinet")):
                for image, label in loader:
                    np.testing.assert_array_equal(restore_rgb(image[0], network), self.image[2:11, 2:11])
                    np.testing.assert_array_equal(label[0, 0].numpy(), self.label[2:11, 2:11])


if __name__ == "__main__":
    unittest.main()
