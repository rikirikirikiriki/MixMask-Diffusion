from __future__ import annotations
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from src.masks import make_mask, nearest_fill
from src.diffusion_model import ConditionalUNet, make_schedulers, masked_noise_loss, inpaint_ddim
from scripts.recompute_metrics import recompute


def main():
    started = time.perf_counter()
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checks = {}
    masks = {kind: make_mask(kind, 0.25, 42) for kind in ("pixel", "rectangle", "stripe")}
    checks["mask_shape_and_ratio"] = all(m.shape == (64, 64) and 0.20 <= 1 - float(m.mean()) <= 0.30 for m in masks.values())
    sample = np.arange(4096, dtype=np.uint8).reshape(64, 64)
    fill = nearest_fill(sample, masks["rectangle"])
    checks["nearest_fill_preserves_known"] = bool(np.array_equal(fill[masks["rectangle"].astype(bool)], sample[masks["rectangle"].astype(bool)]))

    model = ConditionalUNet().to(device)
    scheduler, _ = make_schedulers()
    x0 = torch.randint(0, 2, (2, 1, 64, 64), device=device).float() * 2 - 1
    mask = torch.from_numpy(np.stack([masks["rectangle"], masks["stripe"]])).float().unsqueeze(1).to(device)
    noise = torch.randn_like(x0)
    timestep = torch.tensor([10, 100], device=device)
    loss = masked_noise_loss(model, x0, mask, timestep, noise, scheduler)
    loss.backward()
    checks["finite_forward_backward"] = bool(torch.isfinite(loss).item() and all(p.grad is None or torch.isfinite(p.grad).all().item() for p in model.parameters()))
    model.eval()
    with torch.no_grad():
        completed = inpaint_ddim(model, x0 * mask, mask, seed=42, steps=4)
    checks["inference_shape"] = list(completed.shape) == [2, 1, 64, 64]
    checks["known_pixels_preserved"] = bool(torch.equal(completed[mask.bool()], (x0 * mask)[mask.bool()]))

    loaded = []
    for name in ("Random-DDPM", "MixMask-DDPM"):
        checkpoint = ROOT / "results" / "training" / f"{name}_best.pt"
        if checkpoint.exists():
            state = torch.load(checkpoint, map_location="cpu")
            probe = ConditionalUNet()
            probe.load_state_dict(state["model"])
            loaded.append(name)
    checkpoints_present = any((ROOT / "results" / "training" / f"{name}_best.pt").exists() for name in ("Random-DDPM", "MixMask-DDPM"))
    checks["formal_checkpoints_loaded"] = (len(loaded) == 2) if checkpoints_present else None
    checks["formal_checkpoint_check"] = "loaded" if len(loaded) == 2 else ("skipped_no_weights_in_public_source_bundle" if not checkpoints_present else "failed")

    recomputed = recompute()
    checks["evaluation_recomputed"] = len(recomputed) == 3
    checks["all"] = all(value for key, value in checks.items() if key not in {"inference_shape", "formal_checkpoints_loaded", "formal_checkpoint_check"}) and checks["inference_shape"] and (checks["formal_checkpoints_loaded"] is not False)
    report = {"python": sys.version, "torch": torch.__version__, "cuda": torch.version.cuda, "device": str(device), "loaded_formal_checkpoints": loaded, "loss": float(loss.detach().cpu()), "elapsed_seconds": time.perf_counter() - started, "checks": checks}
    (ROOT / "results" / "quick_verify.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    if not checks["all"]:
        raise SystemExit(1)

if __name__ == "__main__":
    main()
