from detectron2.config import LazyCall as L
from diffusers.optimization import get_scheduler

lr_scheduler = L(get_scheduler)(
    name="constant_with_warmup",
    num_warmup_steps=500,
    num_training_steps="${train.max_iter}",
)

constant_scheduler = L(get_scheduler)(
    name="constant",
    num_training_steps="${train.max_iter}",
)
