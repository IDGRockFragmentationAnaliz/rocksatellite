"""Проверки загрузки тайлов PiDiNet без GPU и предобученных весов."""

import math
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from PIL import Image

from train_pidinet import ModelTrain, PiDiNetDataset, create_loaders, load_train_paths, run_epoch


class PiDiNetTrainingTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.manifest = self.root / "train.lst"
        rgb = Image.new("RGB", (4, 1), (255, 0, 0))
        rgb.putpixel((3, 0), (0, 0, 0))
        rgb.save(self.root / "source tile.png")
        edges = Image.new("L", (4, 1), 255)
        edges.putpixel((1, 0), 0)
        edges.save(self.root / "edges.png")
        mask = Image.new("L", (4, 1), 255)
        mask.putpixel((2, 0), 0)
        mask.save(self.root / "mask.png")
        self.manifest.write_text("source tile.png\tedges.png\tmask.png\n", encoding="utf-8")

    def test_mask_and_black_pixels_do_not_affect_gradients(self):
        image, target = PiDiNetDataset(self.manifest)[0]
        self.assertEqual(target.tolist(), [[[1, 0, 2, 2]]])
        torch.testing.assert_close(
            image[:, 0, 0], torch.tensor([(1 - 0.485) / 0.229, -0.456 / 0.224, -0.406 / 0.225])
        )
        prediction = torch.full_like(target, 0.5, requires_grad=True)
        ModelTrain.cross_entropy_loss(prediction, target, 1.1).backward()
        torch.testing.assert_close(prediction.grad, torch.tensor([[[-1.0, 1.1, 0.0, 0.0]]]))

    def test_two_columns_keep_black_pixels_ignored(self):
        self.manifest.write_text("source tile.png\tedges.png\n", encoding="utf-8")
        _, target = PiDiNetDataset(self.manifest)[0]
        self.assertEqual(target.tolist(), [[[1, 0, 1, 2]]])

    def test_config_uses_pidinet_weights(self):
        config = self.root / "config.toml"
        weights = self.root / "pidi.pth"
        weights.touch()
        config.write_text(
            '[train-data]\ntrain-manifest = "train.lst"\n'
            'initial-checkpoint-rcf = "rcf.pth"\ninitial-checkpoint-pidinet = "pidi.pth"\n',
            encoding="utf-8",
        )
        self.assertEqual(load_train_paths(config), (self.manifest, weights))

    def test_validation_split_and_image_limit(self):
        class FixedPrediction(torch.nn.Module):
            def forward(self, image):
                if self.training or torch.is_grad_enabled():
                    raise AssertionError("Validation must run in eval mode without gradients")
                return [torch.full_like(image[:, :1], 0.5)] * 5

        with Image.open(self.root / "source tile.png") as original:
            for i in range(10):
                original.save(self.root / f"tile_{i}.png")
        self.manifest.write_text("".join(
            f"tile_{i}.png\tedges.png\tmask.png\n" for i in range(10)
        ), encoding="utf-8")
        train, val = create_loaders(self.manifest, 0.3, 42, 0, validation_crop_size=4)
        self.assertEqual(len(train.dataset), 7)
        self.assertEqual(len(val.dataset), 3)
        self.assertTrue(set(train.dataset.indices).isdisjoint(val.dataset.indices))
        _, repeated = create_loaders(self.manifest, 0.3, 42, 0, validation_crop_size=4)
        self.assertEqual(val.dataset.indices, repeated.dataset.indices)

        model = FixedPrediction()
        epoch = self.root / "epoch_000"
        rng = torch.get_rng_state()
        metrics = run_epoch(model, val, "cpu", 0, image_folder=epoch, image_limit=1)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertEqual(metrics.batches, 3)
        self.assertEqual(metrics.positive_pixels, 1)
        self.assertAlmostEqual(metrics.fused_bce, 1.05 * math.log(2), places=5)
        self.assertAlmostEqual(metrics.loss, 5 * metrics.fused_bce, places=5)
        pictures = list(epoch.glob("*.jpg"))
        self.assertEqual([p.name for p in pictures], [f"0001_tile_{val.dataset.indices[0]}.jpg"])
        with Image.open(pictures[0]) as picture:
            self.assertEqual(picture.size, (2 * (4 + 8), 2 * (4 + 44)))
        self.assertEqual(run_epoch(model, val, "cpu", 1), metrics)
        self.assertEqual(list(self.root.rglob("*.jpg")), pictures)

    def test_disabled_validation_uses_all_samples(self):
        train, val = create_loaders(self.manifest, 0, 42, 0)
        self.assertIsNone(val)
        self.assertEqual(len(train.dataset), 1)


if __name__ == "__main__":
    unittest.main()
