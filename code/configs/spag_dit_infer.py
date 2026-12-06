"""SpaG-DiT multilingual inference configuration."""
import os
import torch
from detectron2.config import LazyCall as L
from diffusers.schedulers import FlowMatchEulerDiscreteScheduler
from transformers import Qwen2_5_VLForConditionalGeneration

from spag_dit.models.lora_utils import add_qwen_image_diffusers_lora
from spag_dit.models.pipeline import SpaGDiTPipeline
from spag_dit.models.predictor import SpaGDiTPredictor
from spag_dit.models.utils import load_ckpt

from .common.lr_scheduler import lr_scheduler
from .common.optim import AdamW as optimizer
from .common.train import train
from .data_multilingual import dataloader
from .model_cdpe import model

base = os.environ.get("SPAG_QWEN_BASE", "Qwen/Qwen-Image")
out = os.environ.get("SPAG_OUTPUT_DIR", "./outputs/inference")
lora_path = os.environ.get("SPAG_LORA_CKPT", "./checkpoint/model.safetensors")

train.output_dir = out
train.accelerator.mix_precision = "bf16"

pipe = L(SpaGDiTPipeline)(
    text_encoder=L(Qwen2_5_VLForConditionalGeneration.from_pretrained)(
        pretrained_model_name_or_path=base,
        torch_dtype=torch.bfloat16,
        subfolder="text_encoder",
    ),
    vae=model.vae,
    transformer=model.dit,
    tokenizer=model.tokenizer,
    scheduler=L(FlowMatchEulerDiscreteScheduler)(),
)

pipe.transformer = L(add_qwen_image_diffusers_lora)(dit=pipe.transformer, rank=256, mlp_lora=True)
pipe.transformer = L(load_ckpt)(model=pipe.transformer, ckpt_path=lora_path, strict=False)

predictor = L(SpaGDiTPredictor)(
    pipe=pipe,
    num_inference_steps=50,
)

dataloader.test.dataset.dataset_anno.anno_path = os.environ.get(
    "SPAG_EVAL_MANIFEST", "./samples/inference/multilingual/manifest.json"
)
dataloader.test.batch_size = 1
dataloader.test.num_workers = 0
dataloader.evaluator.image_save_dir = out + "/images"
dataloader.evaluator.html_path = out + "/vis.html"

CONFIG = dict(
    model=model,
    train=train,
    optimizer=optimizer,
    lr_scheduler=lr_scheduler,
    dataloader=dataloader,
    predictor=predictor,
)
