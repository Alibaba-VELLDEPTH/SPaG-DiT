"""GPU inference script for SpaG-DiT multilingual text-to-image generation."""
import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    rows = json.loads(args.manifest.read_text(encoding="utf-8"))["data_list"]
    args.output.mkdir(parents=True, exist_ok=True)

    sys.path.insert(0, str(SOURCE))

    import torch
    from PIL import Image
    from detectron2.config import LazyConfig, instantiate

    assert torch.cuda.is_available(), "CUDA GPU is required for inference."
    cfg = LazyConfig.load(str(SOURCE / "configs/spag_dit_infer.py"), keys="CONFIG")
    predictor = instantiate(cfg.predictor)
    builder = instantiate(cfg.dataloader.test.dataset.sample_builder)

    for row in rows:
        sample_id = row["sample_id"]
        target = args.output / f"{sample_id}.png"
        record_path = args.output / f"{sample_id}.json"
        if record_path.exists() and target.is_file():
            with Image.open(target) as check:
                check.verify()
            continue

        start = time.time()
        sample = builder(row)
        generated = predictor._forward_single_image(sample)[0]
        generated.save(target)
        record = {
            "sample_id": sample_id,
            "language": row["language"],
            "prompt": row["prompt"],
            "image_path": row["image_path"],
            "prediction_path": str(target),
            "elapsed_seconds": time.time() - start,
            "status": "success",
        }
        record_path.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(
            json.dumps(
                {
                    "sample_id": sample_id,
                    "language": row["language"],
                    "status": "success",
                    "seconds": round(record["elapsed_seconds"], 2),
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
