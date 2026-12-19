import unittest
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from src.masks import make_mask, nearest_fill
from src.diffusion_model import ConditionalUNet, make_schedulers, masked_noise_loss

class CoreTests(unittest.TestCase):
    def test_masks_are_reproducible_and_64_square(self):
        for kind in ("pixel", "rectangle", "stripe"):
            first = make_mask(kind, 0.25, 42)
            second = make_mask(kind, 0.25, 42)
            self.assertEqual(first.shape, (64, 64))
            self.assertTrue(np.array_equal(first, second))
            self.assertTrue(0.20 <= 1 - float(first.mean()) <= 0.30)

    def test_nearest_fill_preserves_known_pixels(self):
        mask = make_mask("rectangle", 0.25, 42)
        source = np.arange(4096).reshape(64, 64)
        result = nearest_fill(source, mask)
        self.assertTrue(np.array_equal(result[mask.astype(bool)], source[mask.astype(bool)]))

    def test_unknown_region_loss_has_finite_gradient(self):
        model = ConditionalUNet(base=8, time_dim=32)
        scheduler, _ = make_schedulers()
        x = torch.randn(2, 1, 64, 64)
        mask = torch.ones_like(x)
        mask[:, :, :16, :] = 0
        loss = masked_noise_loss(model, x, mask, torch.tensor([10, 20]), torch.randn_like(x), scheduler)
        loss.backward()
        self.assertTrue(torch.isfinite(loss).item())
        self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all().item() for p in model.parameters()))

if __name__ == "__main__":
    unittest.main()
