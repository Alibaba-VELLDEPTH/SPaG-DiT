import os
from detectron2.config import LazyCall as L

from spag_dit.models.lora_utils import add_qwen_image_diffusers_lora

from .common.lr_scheduler import lr_scheduler
from .common.optim import AdamW as optimizer
from .common.train import train
from .data_multilingual import dataloader
from .model_cdpe import model

num_gpus = 1
batch_size = 2

train.output_dir = os.environ.get("SPAG_TRAIN_OUTPUT_DIR", "./outputs/training")
train.max_iter = 4000 * 1000
train.checkpointer.period = 2000
train.eval_period = 11125000000000

model.dit = L(add_qwen_image_diffusers_lora)(dit=model.dit, rank=256, mlp_lora=True)

dataloader.train.batch_sampler.batch_size = batch_size

lr_scheduler.name = "constant_with_warmup"
lr_scheduler.num_warmup_steps = 200 * num_gpus

optimizer.lr = 5e-5
optimizer.weight_decay = 1e-2

train.accelerator.mix_precision = "bf16"

CONFIG = dict(
    model=model,
    train=train,
    optimizer=optimizer,
    lr_scheduler=lr_scheduler,
    dataloader=dataloader,
)
