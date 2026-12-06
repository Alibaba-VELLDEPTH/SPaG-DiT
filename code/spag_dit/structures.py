from dataclasses import dataclass
from typing import Any, Dict, Optional, List

import torch
from PIL import Image

__all__ = [
    "SDXLSample",
    "SDXLInferenceSample",
    "TrainingSample",
    "InferenceSample",
    "FluxInjectionSample",
    "FluxInjectionInferenceSample",
]


@dataclass
class SDXLSample:
    """
    Training sample for SDXL.
    """

    # a torch.FloatTensor of shape (C x H x W) in the range [0.0, 1.0]
    image: torch.Tensor

    crop_coords_top_left: torch.Tensor
    original_size: torch.Tensor  # a tensor of shape (2,)
    target_size: torch.Tensor  # a tensor of shape (2,)

    # outpainting mask, a torch.FloatTensor of shape (C x H x W) but its value is 0 or 1.
    mask: Optional[torch.Tensor] = None

    image_pil: Optional[Image.Image] = None

    # a torch.FloatTensor of shape (C x H x W) in the range [0.0, 1.0]
    cond_image: Optional[torch.Tensor] = None

    # a torch.FloatTensor of shape (C x H x W) in the range [0.0, 1.0]
    cond_image_bg: Optional[torch.Tensor] = None

    # 用于blip反推prompt的image, 当其不为None时, prompt field应为空。
    blip_image: Optional[torch.Tensor] = None

    # prompt_image. ip-adapter里里的image prompt
    prompt_image: Optional[torch.Tensor] = None

    # text prompt
    prompt: str = ""
    text_embeds1: Optional[torch.Tensor] = None
    text_embeds2: Optional[torch.Tensor] = None
    pooled_text_embeds: Optional[torch.Tensor] = None
    text_embeds3: Optional[torch.Tensor] = None


@dataclass
class SDXLInferenceSample:
    image: Image.Image
    prompt: Optional[str] = None
    # 辅助信息
    image_name: Optional[str] = None
    url: Optional[str] = None


@dataclass
class TrainingSample:
    """
    Training sample for Flux.
    """

    # a torch.FloatTensor of shape (C x H x W) in the range [0.0, 1.0]
    image: torch.Tensor

    # outpainting mask, a torch.FloatTensor of shape (C x H x W) but its value is 0 or 1.
    mask: Optional[torch.Tensor] = None

    text_mask: Optional[torch.Tensor] = None

    image_pil: Optional[Image.Image] = None
    image_url: Optional[str] = None
    

    # a torch.FloatTensor of shape (C x H x W) in the range [0.0, 1.0]
    cond_image: Optional[torch.Tensor] = None

    # a torch.FloatTensor of shape (C x H x W) in the range [0.0, 1.0]
    cond_image_bg: Optional[torch.Tensor] = None

    # 用于blip反推prompt的image, 当其不为None时, prompt field应为空。
    blip_image: Optional[torch.Tensor] = None

    # prompt_image. ip-adapter里里的image prompt
    prompt_image: Optional[torch.Tensor] = None

    # redux_image
    redux_image: Optional[Image.Image] = None

    # text prompt and embeddings.
    prompt: str = ""
    text_embeds: Optional[torch.Tensor] = None
    pooled_text_embeds: Optional[torch.Tensor] = None
    sample_weight: float = None
    # reward members.
    reward_prompt: str = None  # if it is None, use `prompt` field for reward.
    reward_image: Optional[torch.Tensor] = None  # if it is None, use `image` field for reward.
    text_position: Optional[Dict] = None
    ocr_res: Optional[Dict] = None


# TODO: 目前这个类的成员和SDXLInferenceSample是一样的，需要考虑合并成一个类，或者搞个基类。
@dataclass
class InferenceSample:
    image: Image.Image
    prompt: Optional[str] = None
    # 辅助信息
    image_name: Optional[str] = None
    url: Optional[str] = None


@dataclass
class TextSample:
    prompt: str


@dataclass
class FluxInjectionSample(TrainingSample):
    injection_images: Dict[str, torch.Tensor] = None


@dataclass
class FluxInjectionInferenceSample(InferenceSample):
    injection_images: Dict[str, Image.Image] = None
    mask: Optional[Image.Image] = None
    mask_path: str = ""


@dataclass
class SpaGDiTInferenceSample(InferenceSample):
    image: Optional[Any] = None
    mask: Optional[Any] = None
    prompt: Optional[str] = None
    text_position: Optional[Any] = None
    control_image: Optional[Any] = None
