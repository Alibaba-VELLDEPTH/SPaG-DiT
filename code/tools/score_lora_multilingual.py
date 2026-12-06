"""GPU evaluation script for multilingual OCR accuracy (Sen.ACC, NED) and image quality (LPIPS, SSIM)."""
import argparse
import importlib.util
import json
import math
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
METRIC = ROOT / "spag_dit/metrics.py"
LANGUAGES = {"Korean": "ko", "Hindi": "hi", "Arabic": "ar", "Japanese": "ja", "Bangla": "bn"}


def indexed_ocr_scores(predicted, truth, ned):
    """Ordered line matching between predicted and ground-truth text lines."""
    count = max(len(predicted), len(truth), 1)
    if not predicted and not truth:
        return [1.0], [1.0]
    acc, similarities = [], []
    for index in range(count):
        if index >= len(predicted) or index >= len(truth):
            acc.append(0.0)
            similarities.append(0.0)
        else:
            acc.append(float(predicted[index] == truth[index]))
            similarities.append(float(ned(predicted[index], truth[index])))
    return acc, similarities


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--generation", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    import easyocr
    import numpy as np
    import torch
    from PIL import Image

    assert torch.cuda.is_available(), "CUDA GPU is required for evaluation."
    rows = json.loads(args.manifest.read_text(encoding="utf-8"))["data_list"]
    args.output.mkdir(parents=True, exist_ok=True)

    easyocr_dir = Path(os.environ.get("EASYOCR_MODULE_PATH", str(Path.home() / ".EasyOCR")))
    download_enabled = os.environ.get("SPAG_EASYOCR_DOWNLOAD", "0") == "1"
    ocr_model_dir = easyocr_dir / "model"

    spec = importlib.util.spec_from_file_location("native_image_metrics", METRIC)
    native = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(native)

    readers = {}
    records = []
    with torch.inference_mode():
        for row in rows:
            sample_id = row["sample_id"]
            record_path = args.output / f"{sample_id}.json"
            if record_path.exists():
                records.append(json.loads(record_path.read_text(encoding="utf-8")))
                continue

            generation = json.loads((args.generation / f"{sample_id}.json").read_text(encoding="utf-8"))
            prediction_path = Path(generation["prediction_path"])
            gt_image_path = Path(row["image_path"])
            if not gt_image_path.is_file():
                alt_gt = args.manifest.parent / gt_image_path
                if alt_gt.is_file():
                    gt_image_path = alt_gt

            language = LANGUAGES[row["language"]]
            if language not in readers:
                readers[language] = easyocr.Reader(
                    [language],
                    gpu=True,
                    model_storage_directory=str(ocr_model_dir),
                    download_enabled=download_enabled,
                )

            with Image.open(prediction_path) as image:
                predicted = image.convert("RGB")
            with Image.open(gt_image_path) as image:
                truth_image = image.convert("RGB")

            texts = [text.strip() for text in readers[language].readtext(np.array(predicted), detail=0) if text.strip()]
            truth = row["ocr_result"]["texts"]
            acc, ned = indexed_ocr_scores(texts, truth, native.calculate_ned)
            metrics = native.calculate_image_metrics(predicted, truth_image)
            assert all(v is not None and math.isfinite(float(v)) for v in metrics.values()), metrics

            record = dict(
                sample_id=sample_id,
                language=row["language"],
                prompt=row["prompt"],
                image_path=row["image_path"],
                prediction_path=str(prediction_path),
                ground_truth_texts=truth,
                predicted_texts=texts,
                sen_acc_slots=acc,
                ned_slots=ned,
                total_lines=len(acc),
                sen_acc=sum(acc) / len(acc),
                ned=sum(ned) / len(ned),
                status="success",
                **metrics,
            )
            record_path.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            records.append(record)
            print(
                json.dumps(
                    {
                        "sample_id": sample_id,
                        "language": row["language"],
                        "sen_acc": round(record["sen_acc"], 4),
                        "ned": round(record["ned"], 4),
                    }
                ),
                flush=True,
            )

    (args.output / "per_image.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
