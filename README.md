# SpaG-DiT: Enhancing Spatial Grounding for Diffusion Transformers

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

Official code release for **SpaG-DiT: Enhancing Spatial Grounding for Diffusion Transformers** (Zongliang Wu, Benlei Cui, Longtao Huang, Xiaoqian Xia, Yupeng Cao, Hui Xue, Tuo Chen, Haiwen Hong, Xin Yuan).

## Release Plan

- [x] Training, inference, and evaluation code (`code/`, `train.sh`, `run_inference.sh`, `run_score.sh`)
- [x] Example training and inference samples (`samples/`)
- [ ] Pretrained LoRA checkpoint (coming soon on Hugging Face)
- [ ] Multilingual evaluation set (coming soon on Hugging Face)

## Repository Structure

- `code/spag_dit/`: Core SpaG-DiT framework (CDPE transformer, pipeline, training model, data builders, and evaluation metrics).
- `code/configs/`: Training (`spag_dit_train.py`) and inference (`spag_dit_infer.py`) configurations.
- `code/train.py`: Training entry point.
- `code/tools/`: Multilingual inference (`run_lora_multilingual_generation.py`) and OCR/image-quality scoring (`score_lora_multilingual.py`).
- `code/requirements/`: Environment requirements for training/inference (`requirements_train_infer.txt`) and evaluation (`requirements_eval.txt`).
- `samples/train/multilingual/`: Example training sample with prompt and OCR annotations.
- `samples/inference/multilingual/`: Example inference samples with prompts, ground-truth images, and reference outputs.
- `run_inference.sh`, `run_score.sh`, `train.sh`: Portable launchers (automatically source `local.env` if present).
- `local.env.example`: Configuration template for local paths (copy to `local.env`, which is ignored by `.gitignore`).

## Weights and Evaluation Set

- **Base model**: Obtain [`Qwen/Qwen-Image`](https://huggingface.co/Qwen/Qwen-Image) separately and set `SPAG_QWEN_BASE` to its local path or Hugging Face model ID.
- **LoRA checkpoint & 2,500-image multilingual evaluation set**: Coming soon on Hugging Face. Once available, place them at `checkpoint/model.safetensors` and `test_set/manifest.json`, or override via `SPAG_LORA_CKPT` and `SPAG_TEST_MANIFEST`.

## Hardware Requirements

| Task | Recommended GPU VRAM | Host RAM | Notes |
|---|---|---|---|
| **Inference** (`run_inference.sh`) | >= 80 GB | >= 64 GB | BF16, Qwen-Image + LoRA (rank 256), 50 steps |
| **Training** (`train.sh`) | >= 120 GB (single-GPU) | >= 128 GB | `batch_size=1`, resolution 512, LoRA rank 256 (BF16). For 80 GB GPUs, enable gradient checkpointing for less VRAM. |

- **Disk space**: ~55 GB for `Qwen/Qwen-Image`, ~7.2 GB for the LoRA checkpoint, and ~0.5 GB for the 2,500-image evaluation set.

## Environment Setup

Tested with Python 3.10 and PyTorch 2.5.1.

### Training & Inference Environment

```bash
python -m pip install -r code/requirements/requirements_train_infer.txt
python -m pip install --no-build-isolation 'git+https://github.com/facebookresearch/detectron2.git'
```

### Evaluation Environment

Keep the evaluation environment separate from training/inference because `pyiqa==0.1.13` pins an older `transformers` version:

```bash
python -m pip install -r code/requirements/requirements_eval.txt
```

## Quick Start

Copy `local.env.example` to `local.env` and set your local paths, or export environment variables directly:

### Inference

```bash
export PYTHON=/path/to/python
export SPAG_QWEN_BASE=/path/to/Qwen-Image
export SPAG_LORA_CKPT=/path/to/model.safetensors
bash run_inference.sh
```

By default, `run_inference.sh` runs on `samples/inference/multilingual/manifest.json` (seed 42, 50 steps, true CFG scale 4.0) and writes outputs to `outputs/inference/`. Override `SPAG_EVAL_MANIFEST` and `SPAG_OUTPUT_DIR` for full evaluation sets.

### Evaluation (OCR Sen.ACC / NED & LPIPS / SSIM)

```bash
export SPAG_METRICS_PYTHON=/path/to/metrics-python
export SPAG_EVAL_MANIFEST=/path/to/test_set/manifest.json
export SPAG_GEN_DIR=$PWD/outputs/inference
export SPAG_SCORE_DIR=$PWD/outputs/scores
export SPAG_EASYOCR_DOWNLOAD=1  # or set EASYOCR_MODULE_PATH for offline weights
bash run_score.sh
```

### Training

```bash
export PYTHON=/path/to/python
export SPAG_QWEN_BASE=/path/to/Qwen-Image
export SPAG_TRAIN_MANIFEST=/path/to/train.json
export SPAG_TEST_MANIFEST=/path/to/test_set/manifest.json
export SPAG_TRAIN_OUTPUT_DIR=$PWD/outputs/training
bash train.sh
```

Default training configuration: LoRA rank 256 (text + MLP LoRA), AdamW (`lr=5e-5`, `weight_decay=1e-2`), BF16, shortest side 512 with aspect-ratio bucketing.

## License

This project is licensed under the **Apache License 2.0**. See [LICENSE](LICENSE) for details. The base model `Qwen/Qwen-Image` and third-party dependencies remain subject to their respective licenses.

## Citation

```bibtex
@inproceedings{wu2026spagdit,
  title={SpaG-DiT: Enhancing Spatial Grounding for Diffusion Transformers},
  author={Wu, Zongliang and Cui, Benlei and Huang, Longtao and Xia, Xiaoqian and Cao, Yupeng and Xue, Hui and Chen, Tuo and Hong, Haiwen and Yuan, Xin},
  booktitle={NeurIPS},
  year={2026}
}
```
