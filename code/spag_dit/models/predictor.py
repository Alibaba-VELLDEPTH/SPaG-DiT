from contextlib import contextmanager
from typing import List, Optional, Tuple, Union

import torch
from accelerate.utils import extract_model_from_parallel
from diffusers import QwenImagePipeline
from PIL import Image

from spag_dit.models.pipeline import SpaGDiTBasePipeline
from spag_dit.models.training_model import SpaGDiTBaseTrainingModel, SpaGDiTTrainingModel
from spag_dit.structures import SpaGDiTInferenceSample as InferenceSample


from abc import ABC, abstractmethod

from torch import nn

# from .sdxl_controlnet import SDXLTrainingModel


class BasePredictor(ABC, nn.Module):
    @abstractmethod
    def from_training_model(self, sdxl):
        raise NotImplemented



class SpaGDiTPredictor(BasePredictor):
    def __init__(
        self,
        pipe: QwenImagePipeline,
        prompt_format: Optional[str] = None,
        guidance=30.0,
        num_inference_steps=50,
        image_size: Optional[Tuple[int, int]] = None,
        negative_prompt="watermark, signature, text font, blurry, bad quality, blurry, bad, ugly, terrible, painting, 3d, render, comic, anime, bad hands, bad anatomy, bad body, bad face, bad teeth, bad arms, bad legs, deformities",
        use_positive_magic=True,
        seed=100,
        device="cuda",
    ):
        super().__init__()
        self.device = device
        self.pipe = pipe.to(device)
        self.prompt_format = prompt_format
        self.guidance = guidance
        self.num_inference_steps = num_inference_steps
        self.image_size = image_size
        self.negative_prompt = negative_prompt
        self.seed = seed
        self.positive_magic = " Ultra HD, 4K, cinematic composition." if use_positive_magic else ""

    @contextmanager
    def from_training_model(
        self,
        training_model: Union[SpaGDiTBaseTrainingModel, SpaGDiTTrainingModel, None],
    ):
        if training_model is None:
            return
        if isinstance(training_model, (SpaGDiTBaseTrainingModel, SpaGDiTTrainingModel)):
            dit = training_model.dit
        else:
            raise ValueError(f"Unsupported training model type: {type(training_model)}")
        dit = extract_model_from_parallel(dit)
        self.pipe.transformer.load_state_dict(dit.state_dict())
        yield self

    @torch.no_grad()
    def _forward_single_image(self, sample: InferenceSample) -> List[Image.Image]:
        assert sample.prompt is not None
        prompt = sample.prompt
        image = sample.image
        text_position = getattr(sample, "text_position", None)

        if self.prompt_format is not None:
            prompt = self.prompt_format.format(prompt)
        prompt = prompt + self.positive_magic

        width, height = image.size
        if width * height > 995 * 1200:
            width = width // 2
            height = height // 2

        if isinstance(self.pipe, SpaGDiTBasePipeline):
            res_image = self.pipe(
                prompt=prompt,
                text_position=text_position,
                negative_prompt=self.negative_prompt,
                width=width,
                height=height,
                num_inference_steps=self.num_inference_steps,
                max_sequence_length=640,
                generator=torch.Generator(device="cuda").manual_seed(42),
            ).images[0]
        else:
            res_image = self.pipe(
                prompt=prompt,
                negative_prompt=self.negative_prompt,
                width=width,
                height=height,
                num_inference_steps=self.num_inference_steps,
                max_sequence_length=640,
                generator=torch.Generator(device="cuda").manual_seed(42),
            ).images[0]

        return [res_image]

    def __call__(self, samples: List[InferenceSample]) -> List[List[Image.Image]]:
        return [self._forward_single_image(sample) for sample in samples]
