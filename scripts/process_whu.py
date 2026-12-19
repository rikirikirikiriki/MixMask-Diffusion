"""Scan WHU labels, validate, resize to 64x64, filter and sample deterministically."""
from __future__ import annotations
import csv, hashlib, json, random
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "WHU"
OUT = ROOT / "data" / "processed" / "WHU_64"
RESULTS = ROOT / "results"
SEED = 42
TARGETS = {"train": 2000, "val": 200, "test": 200}

def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""): h.update(b)
    return h.hexdigest()

def find_split_dirs():
    found = {}
    for split in TARGETS:
        split_dirs = [p for p in RAW.rglob(split) if p.is_dir()]
        label_dirs = [q for p in split_dirs for q in p.iterdir() if q.is_dir() and q.name.lower() in {"label", "labels", "mask", "masks"}]
        if not label_dirs: raise FileNotFoundError(f"no label directory for {split}")
        found[split] = sorted(label_dirs, key=lambda p: len(p.parts))[0]
    return found

def read_label(path: Path):
    with Image.open(path) as im:
        im.load()
        arr = np.asarray(im)
        shape = list(arr.shape)
        if arr.ndim == 3:
            arr = arr[..., 0]
        vals = np.unique(arr).tolist()
        # WHU masks are binary; any positive label is building.
        binary = (arr > 0).astype(np.uint8)
        resized = Image.fromarray(binary * 255).resize((64, 64), Image.Resampling.NEAREST)
        out = (np.asarray(resized) >= 128).astype(np.uint8)
        return out, shape, vals

def save_preview(rows, path):
    rows = rows[:25]
    canvas = Image.new("RGB", (5 * 96, 5 * 96), "white")
    d = ImageDraw.Draw(canvas)
    for i, row in enumerate(rows):
        im = Image.fromarray((row["array"] * 255).astype(np.uint8)).resize((80, 80), Image.Resampling.NEAREST).convert("RGB")
        x, y = (i % 5) * 96 + 8, (i // 5) * 96 + 8
        canvas.paste(im, (x, y)); d.text((x, y + 81), f'{i}: {row["split"]}', fill="black")
    canvas.save(path)

def main():
    split_dirs = find_split_dirs(); all_rows = []; stats = {}; errors = []
    for split, label_dir in split_dirs.items():
        files = sorted([p for p in label_dir.iterdir() if p.is_file() and p.suffix.lower() in {".tif", ".tiff", ".png", ".jpg", ".jpeg"}])
        seen_hash = defaultdict(list); valid = []; dims = Counter(); classes = Counter(); below = 0
        for p in files:
            try:
                digest = sha256(p); seen_hash[digest].append(str(p.relative_to(RAW)))
                arr, shape, vals = read_label(p); dims[tuple(shape)] += 1
                classes.update(map(str, vals)); ratio = float(arr.mean())
                if ratio < 0.05: below += 1
                else: valid.append({"split": split, "source_path": str(p.relative_to(RAW)), "source_id": p.stem, "sha256": digest, "orig_shape": shape, "orig_classes": vals, "building_fraction_64": ratio, "array": arr})
            except Exception as e:
                errors.append({"split": split, "path": str(p.relative_to(RAW)), "error": repr(e)})
        dup_groups = {k:v for k,v in seen_hash.items() if len(v)>1}
        rng = random.Random(SEED); rng.shuffle(valid); chosen = valid[:min(TARGETS[split], len(valid))]
        split_out = OUT / split; split_out.mkdir(parents=True, exist_ok=True)
        arrays = np.stack([r["array"] for r in chosen]) if chosen else np.empty((0,64,64), dtype=np.uint8)
        np.save(split_out / "labels.npy", arrays)
        for i, r in enumerate(chosen): r["processed_path"] = str((split_out / f"{i:04d}.npy").relative_to(ROOT)); np.save(split_out / f"{i:04d}.npy", r["array"])
        all_rows.extend(chosen)
        stats[split] = {"label_dir": str(label_dir.relative_to(RAW)), "raw_files": len(files), "valid_after_filter": len(valid), "selected": len(chosen), "target": TARGETS[split], "below_5pct": below, "dimensions": {str(k):v for k,v in dims.items()}, "pixel_classes": dict(classes), "duplicate_hash_groups": len(dup_groups)}
        save_preview(chosen, RESULTS / f"preview_{split}.png")
    manifest = OUT / "manifest.csv"; manifest.parent.mkdir(parents=True, exist_ok=True)
    fields = ["split","source_path","source_id","sha256","orig_shape","orig_classes","building_fraction_64","processed_path"]
    with manifest.open("w", newline="", encoding="utf-8") as f:
        w=csv.DictWriter(f, fieldnames=fields); w.writeheader()
        for r in all_rows: w.writerow({k: json.dumps(r[k], ensure_ascii=False) if k in {"orig_shape","orig_classes"} else r[k] for k in fields})
    report={"seed":SEED,"targets":TARGETS,"raw_root":str(RAW),"processed_root":str(OUT),"splits":stats,"errors":errors,"formal_data_only":True,"rgb_used":False}
    (RESULTS / "whu_data_stats.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(report,ensure_ascii=False,indent=2))

if __name__ == "__main__": main()
