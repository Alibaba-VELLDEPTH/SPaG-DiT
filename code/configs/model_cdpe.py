import os
import torch
from detectron2.config import LazyCall as L
from diffusers.models.autoencoders import AutoencoderKLQwenImage
from diffusers.schedulers.scheduling_flow_match_euler_discrete import FlowMatchEulerDiscreteScheduler
from transformers import Qwen2_5_VLForConditionalGeneration, Qwen2Tokenizer

from spag_dit.models.cdpe_transformer import SpaGDiTTransformer2DModel
from spag_dit.models.training_model import SpaGDiTTrainingModel
from spag_dit.models.utils import disable_grad

qwen_image_path = os.environ.get("SPAG_QWEN_BASE", "Qwen/Qwen-Image")

dit = L(SpaGDiTTransformer2DModel.from_pretrained)(
    pretrained_model_name_or_path=qwen_image_path,
    subfolder="transformer",
    torch_dtype=torch.bfloat16,
)

vae = L(disable_grad)(
    model=L(AutoencoderKLQwenImage.from_pretrained)(
        pretrained_model_name_or_path=qwen_image_path,
        subfolder="vae",
        torch_dtype=torch.bfloat16,
    )
)

text_encoder = L(Qwen2_5_VLForConditionalGeneration.from_pretrained)(
    pretrained_model_name_or_path=qwen_image_path,
    torch_dtype=torch.bfloat16,
    subfolder="text_encoder",
)

noise_scheduler = L(FlowMatchEulerDiscreteScheduler.from_pretrained)(
    pretrained_model_name_or_path=qwen_image_path,
    torch_dtype=torch.bfloat16,
    subfolder="scheduler",
    shift=3.0,
)

tokenizer = L(Qwen2Tokenizer.from_pretrained)(
    pretrained_model_name_or_path=qwen_image_path,
    subfolder="tokenizer",
)

model = L(SpaGDiTTrainingModel)(
    mllm=L(disable_grad)(model=text_encoder),
    noise_scheduler=noise_scheduler,
    modules_dump_in_torch=["dit"],
    dit=dit,
    vae=vae,
    tokenizer=tokenizer,
    pretrained_model_path=qwen_image_path,
)
