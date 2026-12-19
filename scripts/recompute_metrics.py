from __future__ import annotations
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVAL = ROOT / "results" / "evaluation"
CONDITIONS = ["pixel_25", "rectangle_25", "stripe_25", "rectangle_10", "rectangle_40"]
METHODS = ["Nearest Fill", "Random-DDPM", "MixMask-DDPM"]


def recompute():
    source = list(csv.DictReader((EVAL / "per_image_metrics.csv").open(encoding="utf-8-sig")))
    if not source:
        raise RuntimeError("per_image_metrics.csv is empty")
    keys = [(r["sample_index"], r["condition"], r["method"]) for r in source]
    if len(keys) != len(set(keys)):
        raise RuntimeError("duplicate sample/condition/method records")
    expected = 200 * len(CONDITIONS) * len(METHODS)
    if len(source) != expected:
        raise RuntimeError(f"expected {expected} rows, found {len(source)}")
    summary = {}
    for condition in CONDITIONS:
        for method in METHODS:
            rows = [r for r in source if r["condition"] == condition and r["method"] == method]
            if len(rows) != 200:
                raise RuntimeError(f"{condition}/{method} has {len(rows)} rows")
            tp = sum(int(r["tp"]) for r in rows)
            fp = sum(int(r["fp"]) for r in rows)
            fn = sum(int(r["fn"]) for r in rows)
            denom = tp + fp + fn
            summary[(condition, method)] = tp / denom if denom else None
    main = []
    for method in METHODS:
        values = [summary[(condition, method)] for condition in CONDITIONS[:3]]
        main.append({"method": method, "pixel_25": values[0], "rectangle_25": values[1], "stripe_25": values[2], "mean_iou": sum(values) / 3})
    return main


if __name__ == "__main__":
    calculated = recompute()
    expected = list(csv.DictReader((EVAL / "main_table.csv").open(encoding="utf-8-sig")))
    if len(expected) != len(calculated):
        raise SystemExit("main_table.csv row count mismatch")
    for got, ref in zip(calculated, expected):
        for key in ("pixel_25", "rectangle_25", "stripe_25", "mean_iou"):
            if abs(got[key] - float(ref[key])) > 1e-12:
                raise SystemExit(f"main table mismatch for {got['method']} {key}: {got[key]} != {ref[key]}")
    print("PASS: recomputed 3,000 records and main_table.csv")
    for row in calculated:
        print(row)
