import torch
from qwen_vl_utils import process_vision_info
from torchvision.transforms import ToPILImage
from transformers import Qwen2_5_VLForConditionalGeneration
import re
from copy import deepcopy
import inspect
from typing import Any, Callable, Dict, List, Optional, Union

import numpy as np
import torch
from transformers import Qwen2Tokenizer
from diffusers.utils import deprecate, is_torch_xla_available, logging, replace_example_docstring
from diffusers.pipelines.pipeline_utils import DiffusionPipeline
from diffusers.pipelines.qwenimage.pipeline_output import QwenImagePipelineOutput
from diffusers.loaders import QwenImageLoraLoaderMixin
from typing import List,Tuple
from torch import Tensor

from diffusers.utils.torch_utils import randn_tensor
from diffusers.image_processor import VaeImageProcessor
from diffusers.loaders import QwenImageLoraLoaderMixin
from diffusers.models import AutoencoderKLQwenImage, QwenImageTransformer2DModel
from diffusers.schedulers import FlowMatchEulerDiscreteScheduler

from einops import rearrange, repeat


# Copyright 2025 Qwen-Image Team and The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.







def _split_user_part(user_part: str, type: str = "text",
                     symbol: str = '"',
                     wrap_with=("“", "”")):
    """
    解析 user_part 中由 symbol 包裹的片段，返回分段列表。

    type:
      - "text": symbol 内部逐字符输出（忽略空白），每个字符用 wrap_with 包裹。
      - "obj" : symbol 内部整体输出为一个对象，用 wrap_with 包裹。

    symbol:
      用来界定块的单一字符（如 '"', '`', '@' 等）。

    wrap_with:
      输出对象的包裹符号 (left, right)，例如 ("“", "”")。

    额外规则（仅在 type=="obj" 且 symbol=="@" 时启用）:
      输入形如:  xxx @yyy@ zzz
      输出希望把 @ 保留在相邻片段边界上：
        - 前一段结尾补一个 '@'（变成 'xxx @' 的效果）
        - 后一段开头补一个 '@'（变成 '@ zzz' 的效果）
      即：把原来用于包裹 yyy 的两个 '@' 分别“归属”到左右相邻片段。
    """
    if type not in ("text", "obj"):
        raise ValueError("type must be 'text' or 'obj'")

    left_wrap, right_wrap = wrap_with
    result = []
    in_block = False
    temp = ""
    block_content = ""

    for char in user_part:
        if char == symbol:
            if not in_block:
                if temp:
                    result.append(temp)
                    temp = ""
            else:
                if type == "obj" and block_content:
                    result.append(f"{left_wrap}{block_content}{right_wrap}")
                    block_content = ""
            in_block = not in_block
            continue

        if in_block:
            if type == "text":
                if not char.isspace():
                    result.append(f"{left_wrap}{char}{right_wrap}")
                    # and (char not in ['"',"'"])
            else:
                block_content += char
        else:
            temp += char

    if in_block and type == "obj" and block_content:
        result.append(f"{left_wrap}{block_content}{right_wrap}")
    if temp:
        result.append(temp)

    # 仅对 obj + '@' 做一次后处理：把两个 '@' 分摊到左右相邻元素
    if type == "obj" and symbol == "@":
        for i, part in enumerate(result):
            if part.startswith(left_wrap) and part.endswith(right_wrap):
                if i - 1 >= 0:
                    result[i - 1] += "@"
                if i + 1 < len(result):
                    result[i + 1] = "@" + result[i + 1]

    return result



def split_string(
    s: str,
    type: str = "text",
    system_len: int = 80,
    symbol: str = '"',
    wrap_with=("“", "”"),
    *,
    boundary_mode: str = "len",   # "marker" | "len"
    user_marker: str = "<|im_start|>user\n",
    normalize_quotes: bool = True,
):
    """
    将输入字符串 s 拆分为「system_part」和「解析后的 user_part」。

    该函数适用于形如：
        <|im_start|>system\n ... <|im_end|>\n<|im_start|>user\n ... <|im_end|>\n<|im_start|>assistant\n
    的拼接文本。

    分割逻辑（system_part / user_part）：
    - boundary_mode="marker"（默认）：
        以 user_marker（默认 "<|im_start|>user\\n"）在 s 中第一次出现的位置作为边界；
        system_part 为该 marker 之前的内容，user_part 为从该 marker 开始的剩余内容。
        若找不到 marker，则回退为 boundary_mode="len" 的行为。
    - boundary_mode="len"：
        以 system_len 个字符为边界硬切：
            system_part = s[:system_len]
            user_part   = s[system_len:]
        注意：这种方式可能在单词/标记中间截断。

    user_part 解析逻辑：
    - type="text":
        对 user_part 中由 symbol 包裹的内容逐字符拆开（忽略空白），每个字符用 wrap_with 包裹。
    - type="obj":
        对 user_part 中由 symbol 包裹的内容作为整体输出一个对象，用 wrap_with 包裹。
    - type="obj*":
        同 type="obj"，但分隔符使用 '*'。
    - type="logo@":
        同 type="obj"，但分隔符使用 '@'。
    - type="obj_coco":
        同 type="obj"，分隔符使用 symbol（保留该分支以兼容旧调用）。

    预处理：
    - normalize_quotes=True 时，会将中文引号 “ ” 统一替换成英文双引号 "，
      以避免输入中混用引号导致的解析差异。

    返回：
        一个 list，形如 [system_part] + parsed_user_part
        其中 parsed_user_part 是由 _split_user_part() 解析得到的片段列表。
    """
    if normalize_quotes:
        s = s.replace("“", '"').replace("”", '"')

    # 1) 拆出 system_part 和 user_part
    if boundary_mode not in ("marker", "len"):
        raise ValueError("boundary_mode must be 'marker' or 'len'")

    if boundary_mode == "marker":
        idx = s.find(user_marker)
        if idx != -1:
            cut = idx + len(user_marker)
            system_part = s[:cut]
            user_part = s[cut:]
        else:
            # marker 不存在时回退为固定长度切分
            system_part = s[:system_len]
            user_part = s[system_len:]
    else:  # boundary_mode == "len"
        system_part = s[:system_len]
        user_part = s[system_len:]

    # 2) 对 user_part 做解析
    if type in ("text", "obj"):
        parsed_user = _split_user_part(user_part, type=type, symbol=symbol, wrap_with=wrap_with)
    elif type == "text*":
        parsed_user = _split_user_part(user_part, type="text", symbol="*", wrap_with=wrap_with)
    elif type == "obj*":
        parsed_user = _split_user_part(user_part, type="obj", symbol="*", wrap_with=wrap_with)
    elif type == "logo@":
        parsed_user = _split_user_part(user_part, type="obj", symbol="@", wrap_with=wrap_with)
    elif type == "obj_coco":
        parsed_user = _split_user_part(user_part, type="obj", symbol=symbol, wrap_with=wrap_with)
    else:
        raise ValueError("unknown type")

    return [system_part] + parsed_user

if is_torch_xla_available():
    import torch_xla.core.xla_model as xm

    XLA_AVAILABLE = True
else:
    XLA_AVAILABLE = False


logger = logging.get_logger(__name__)  # pylint: disable=invalid-name

EXAMPLE_DOC_STRING = """
    Examples:
        ```py
        >>> import torch
        >>> from diffusers import QwenImagePipeline

        >>> pipe = QwenImagePipeline.from_pretrained("Qwen/Qwen-Image", torch_dtype=torch.bfloat16)
        >>> pipe.to(device)
        >>> prompt = "A cat holding a sign that says hello world"
        >>> # Depending on the variant being used, the pipeline call will slightly vary.
        >>> # Refer to the pipeline documentation for more details.
        >>> image = pipe(prompt, num_inference_steps=50).images[0]
        >>> image.save("qwenimage.png")
        ```
"""


def calculate_shift(
    image_seq_len,
    base_seq_len: int = 256,
    max_seq_len: int = 4096,
    base_shift: float = 0.5,
    max_shift: float = 1.15,
):
    m = (max_shift - base_shift) / (max_seq_len - base_seq_len)
    b = base_shift - m * base_seq_len
    mu = image_seq_len * m + b
    return mu


# Copied from diffusers.pipelines.stable_diffusion.pipeline_stable_diffusion.retrieve_timesteps
def retrieve_timesteps(
    scheduler,
    num_inference_steps: Optional[int] = None,
    device: Optional[Union[str, torch.device]] = None,
    timesteps: Optional[List[int]] = None,
    sigmas: Optional[List[float]] = None,
    **kwargs,
):
    r"""
    Calls the scheduler's `set_timesteps` method and retrieves timesteps from the scheduler after the call. Handles
    custom timesteps. Any kwargs will be supplied to `scheduler.set_timesteps`.

    Args:
        scheduler (`SchedulerMixin`):
            The scheduler to get timesteps from.
        num_inference_steps (`int`):
            The number of diffusion steps used when generating samples with a pre-trained model. If used, `timesteps`
            must be `None`.
        device (`str` or `torch.device`, *optional*):
            The device to which the timesteps should be moved to. If `None`, the timesteps are not moved.
        timesteps (`List[int]`, *optional*):
            Custom timesteps used to override the timestep spacing strategy of the scheduler. If `timesteps` is passed,
            `num_inference_steps` and `sigmas` must be `None`.
        sigmas (`List[float]`, *optional*):
            Custom sigmas used to override the timestep spacing strategy of the scheduler. If `sigmas` is passed,
            `num_inference_steps` and `timesteps` must be `None`.

    Returns:
        `Tuple[torch.Tensor, int]`: A tuple where the first element is the timestep schedule from the scheduler and the
        second element is the number of inference steps.
    """
    if timesteps is not None and sigmas is not None:
        raise ValueError("Only one of `timesteps` or `sigmas` can be passed. Please choose one to set custom values")
    if timesteps is not None:
        accepts_timesteps = "timesteps" in set(inspect.signature(scheduler.set_timesteps).parameters.keys())
        if not accepts_timesteps:
            raise ValueError(
                f"The current scheduler class {scheduler.__class__}'s `set_timesteps` does not support custom"
                f" timestep schedules. Please check whether you are using the correct scheduler."
            )
        scheduler.set_timesteps(timesteps=timesteps, device=device, **kwargs)
        timesteps = scheduler.timesteps
        num_inference_steps = len(timesteps)
    elif sigmas is not None:
        accept_sigmas = "sigmas" in set(inspect.signature(scheduler.set_timesteps).parameters.keys())
        if not accept_sigmas:
            raise ValueError(
                f"The current scheduler class {scheduler.__class__}'s `set_timesteps` does not support custom"
                f" sigmas schedules. Please check whether you are using the correct scheduler."
            )
        scheduler.set_timesteps(sigmas=sigmas, device=device, **kwargs)
        timesteps = scheduler.timesteps
        num_inference_steps = len(timesteps)
    else:
        scheduler.set_timesteps(num_inference_steps, device=device, **kwargs)
        timesteps = scheduler.timesteps
    return timesteps, num_inference_steps


class SpaGDiTBasePipeline(DiffusionPipeline, QwenImageLoraLoaderMixin):
    r"""
    修改了encode prompt，把文本中单字符的空间位置(text_position)映射到图像 patch 网格，并通过 txt_ids 送进 transformer
    The QwenImage pipeline for text-to-image generation.

    Args:
        transformer ([`QwenImageTransformer2DModel`]):
            Conditional Transformer (MMDiT) architecture to denoise the encoded image latents.
        scheduler ([`FlowMatchEulerDiscreteScheduler`]):
            A scheduler to be used in combination with `transformer` to denoise the encoded image latents.
        vae ([`AutoencoderKL`]):
            Variational Auto-Encoder (VAE) Model to encode and decode images to and from latent representations.
        text_encoder ([`Qwen2.5-VL-7B-Instruct`]):
            [Qwen2.5-VL-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct), specifically the
            [Qwen2.5-VL-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct) variant.
        tokenizer (`QwenTokenizer`):
            Tokenizer of class
            [CLIPTokenizer](https://huggingface.co/docs/transformers/en/model_doc/clip#transformers.CLIPTokenizer).
    """

    model_cpu_offload_seq = "text_encoder->transformer->vae"
    _callback_tensor_inputs = ["latents", "prompt_embeds"]

    def __init__(
        self,
        scheduler: FlowMatchEulerDiscreteScheduler,
        vae: AutoencoderKLQwenImage,
        text_encoder: Qwen2_5_VLForConditionalGeneration,
        tokenizer: Qwen2Tokenizer,
        transformer: QwenImageTransformer2DModel,
        data_type = "text",
    ):
        super().__init__()

        self.register_modules(
            vae=vae,
            text_encoder=text_encoder,
            tokenizer=tokenizer,
            transformer=transformer,
            scheduler=scheduler,
        )
        self.vae_scale_factor = 2 ** len(self.vae.temperal_downsample) if getattr(self, "vae", None) else 8
        # QwenImage latents are turned into 2x2 patches and packed. This means the latent width and height has to be divisible
        # by the patch size. So the vae scale factor is multiplied by the patch size to account for this
        self.image_processor = VaeImageProcessor(vae_scale_factor=self.vae_scale_factor * 2)
        self.tokenizer_max_length = 1024
        self.prompt_template_encode = "<|im_start|>system\nDescribe the image by detailing the color, shape, size, texture, quantity, text, spatial relationships of the objects and background:<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n"
        self.prompt_template_encode_start_idx = 34
        self.default_sample_size = 128
        self.data_type = data_type

    def _extract_masked_hidden(self, hidden_states: torch.Tensor, mask: torch.Tensor):
        bool_mask = mask.bool()
        valid_lengths = bool_mask.sum(dim=1)
        selected = hidden_states[bool_mask]
        split_result = torch.split(selected, valid_lengths.tolist(), dim=0)

        return split_result

    def _get_qwen_prompt_embeds(
        self,
        prompt: Union[str, List[str]] = None,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ):
        device = device or self._execution_device
        dtype = dtype or self.text_encoder.dtype

        prompt = [prompt] if isinstance(prompt, str) else prompt

        template = self.prompt_template_encode
        drop_idx = self.prompt_template_encode_start_idx
        txt = [template.format(e) for e in prompt]
        txt_tokens = self.tokenizer(
            txt, max_length=self.tokenizer_max_length + drop_idx, padding=True, truncation=True, return_tensors="pt"
        ).to(device)
        encoder_hidden_states = self.text_encoder(
            input_ids=txt_tokens.input_ids,
            attention_mask=txt_tokens.attention_mask,
            output_hidden_states=True,
        )
        hidden_states = encoder_hidden_states.hidden_states[-1]
        split_hidden_states = self._extract_masked_hidden(hidden_states, txt_tokens.attention_mask)
        split_hidden_states = [e[drop_idx:] for e in split_hidden_states]
        attn_mask_list = [torch.ones(e.size(0), dtype=torch.long, device=e.device) for e in split_hidden_states]
        max_seq_len = max([e.size(0) for e in split_hidden_states])
        prompt_embeds = torch.stack(
            [torch.cat([u, u.new_zeros(max_seq_len - u.size(0), u.size(1))]) for u in split_hidden_states]
        )
        encoder_attention_mask = torch.stack(
            [torch.cat([u, u.new_zeros(max_seq_len - u.size(0))]) for u in attn_mask_list]
        )

        prompt_embeds = prompt_embeds.to(dtype=dtype, device=device)

        return prompt_embeds, encoder_attention_mask




    def find_nth_occurrence(self, ori_txt: str, target_txt: str, n: int) -> int:
        r"""
        在原始字符串(ori_txt)中查找目标字符串(target_txt)第 n 次出现的起始下标。

        Args:
            ori_txt (str): 被搜索的原始字符串。
            target_txt (str): 需要查找的目标字符串。
            n (int): 希望查找第几次出现（从 1 开始计数）。

        Returns:
            int: 如果找到，返回目标字符串第 n 次出现的起始下标。
                如果找不到第 n 次出现，或输入无效（n < 1 或 target_txt 为空），则返回 -1。
        """
        # --- 输入有效性检查 ---
        if n < 1:
            print("错误：参数 n (第几次出现) 必须是大于等于1的整数。")
            return -1
        if not target_txt:
            print("错误：参数 target_txt (需要搜索的string) 不能为空。")
            return -1

        # --- 核心查找逻辑 ---
        start_index = -1
        for i in range(n):
            # str.find(substring, start) 方法会从 start 指定的下标开始向后查找
            # 第一次循环时，start_index+1 是 0，从头开始找
            # 后续循环时，start_index 会是上一次找到的位置，+1 后可以保证找到下一个
            start_index = ori_txt.find(target_txt, start_index + 1)
            
            # 如果 find 方法返回 -1，说明从当前位置再也找不到目标字符串了
            # 这也意味着不存在“第n次”出现
            if start_index == -1:
                return -1
                
        # 如果循环正常结束，start_index 保存的就是第 n 次出现的位置
        return start_index



    def check_inputs(
        self,
        prompt,
        height,
        width,
        negative_prompt=None,
        prompt_embeds=None,
        negative_prompt_embeds=None,
        prompt_embeds_mask=None,
        negative_prompt_embeds_mask=None,
        callback_on_step_end_tensor_inputs=None,
        max_sequence_length=None,
    ):
        if height % (self.vae_scale_factor * 2) != 0 or width % (self.vae_scale_factor * 2) != 0:
            logger.warning(
                f"`height` and `width` have to be divisible by {self.vae_scale_factor * 2} but are {height} and {width}. Dimensions will be resized accordingly"
            )

        if callback_on_step_end_tensor_inputs is not None and not all(
            k in self._callback_tensor_inputs for k in callback_on_step_end_tensor_inputs
        ):
            raise ValueError(
                f"`callback_on_step_end_tensor_inputs` has to be in {self._callback_tensor_inputs}, but found {[k for k in callback_on_step_end_tensor_inputs if k not in self._callback_tensor_inputs]}"
            )

        if prompt is not None and prompt_embeds is not None:
            raise ValueError(
                f"Cannot forward both `prompt`: {prompt} and `prompt_embeds`: {prompt_embeds}. Please make sure to"
                " only forward one of the two."
            )
        elif prompt is None and prompt_embeds is None:
            raise ValueError(
                "Provide either `prompt` or `prompt_embeds`. Cannot leave both `prompt` and `prompt_embeds` undefined."
            )
        elif prompt is not None and (not isinstance(prompt, str) and not isinstance(prompt, list)):
            raise ValueError(f"`prompt` has to be of type `str` or `list` but is {type(prompt)}")

        if negative_prompt is not None and negative_prompt_embeds is not None:
            raise ValueError(
                f"Cannot forward both `negative_prompt`: {negative_prompt} and `negative_prompt_embeds`:"
                f" {negative_prompt_embeds}. Please make sure to only forward one of the two."
            )

        if prompt_embeds is not None and prompt_embeds_mask is None:
            raise ValueError(
                "If `prompt_embeds` are provided, `prompt_embeds_mask` also have to be passed. Make sure to generate `prompt_embeds_mask` from the same text encoder that was used to generate `prompt_embeds`."
            )
        if negative_prompt_embeds is not None and negative_prompt_embeds_mask is None:
            raise ValueError(
                "If `negative_prompt_embeds` are provided, `negative_prompt_embeds_mask` also have to be passed. Make sure to generate `negative_prompt_embeds_mask` from the same text encoder that was used to generate `negative_prompt_embeds`."
            )

        if max_sequence_length is not None and max_sequence_length > 1024:
            raise ValueError(f"`max_sequence_length` cannot be greater than 1024 but is {max_sequence_length}")

    @staticmethod
    def _pack_latents(latents, batch_size, num_channels_latents, height, width):
        latents = latents.view(batch_size, num_channels_latents, height // 2, 2, width // 2, 2)
        latents = latents.permute(0, 2, 4, 1, 3, 5)
        latents = latents.reshape(batch_size, (height // 2) * (width // 2), num_channels_latents * 4)

        return latents

    @staticmethod
    def _unpack_latents(latents, height, width, vae_scale_factor):
        batch_size, num_patches, channels = latents.shape

        # VAE applies 8x compression on images but we must also account for packing which requires
        # latent height and width to be divisible by 2.
        height = 2 * (int(height) // (vae_scale_factor * 2))
        width = 2 * (int(width) // (vae_scale_factor * 2))

        latents = latents.view(batch_size, height // 2, width // 2, channels // 4, 2, 2)
        latents = latents.permute(0, 3, 1, 4, 2, 5)

        latents = latents.reshape(batch_size, channels // (2 * 2), 1, height, width)

        return latents


    def enable_vae_slicing(self):
        r"""
        Enable sliced VAE decoding. When this option is enabled, the VAE will split the input tensor in slices to
        compute decoding in several steps. This is useful to save some memory and allow larger batch sizes.
        """
        depr_message = f"Calling `enable_vae_slicing()` on a `{self.__class__.__name__}` is deprecated and this method will be removed in a future version. Please use `pipe.vae.enable_slicing()`."
        deprecate(
            "enable_vae_slicing",
            "0.40.0",
            depr_message,
        )
        self.vae.enable_slicing()

    def disable_vae_slicing(self):
        r"""
        Disable sliced VAE decoding. If `enable_vae_slicing` was previously enabled, this method will go back to
        computing decoding in one step.
        """
        depr_message = f"Calling `disable_vae_slicing()` on a `{self.__class__.__name__}` is deprecated and this method will be removed in a future version. Please use `pipe.vae.disable_slicing()`."
        deprecate(
            "disable_vae_slicing",
            "0.40.0",
            depr_message,
        )
        self.vae.disable_slicing()

    def enable_vae_tiling(self):
        r"""
        Enable tiled VAE decoding. When this option is enabled, the VAE will split the input tensor into tiles to
        compute decoding and encoding in several steps. This is useful for saving a large amount of memory and to allow
        processing larger images.
        """
        depr_message = f"Calling `enable_vae_tiling()` on a `{self.__class__.__name__}` is deprecated and this method will be removed in a future version. Please use `pipe.vae.enable_tiling()`."
        deprecate(
            "enable_vae_tiling",
            "0.40.0",
            depr_message,
        )
        self.vae.enable_tiling()

    def disable_vae_tiling(self):
        r"""
        Disable tiled VAE decoding. If `enable_vae_tiling` was previously enabled, this method will go back to
        computing decoding in one step.
        """
        depr_message = f"Calling `disable_vae_tiling()` on a `{self.__class__.__name__}` is deprecated and this method will be removed in a future version. Please use `pipe.vae.disable_tiling()`."
        deprecate(
            "disable_vae_tiling",
            "0.40.0",
            depr_message,
        )
        self.vae.disable_tiling()


    def prepare_latents(
        self,
        batch_size,
        num_channels_latents,
        height,
        width,
        dtype,
        device,
        generator,
        latents=None,
    ):
        # VAE applies 8x compression on images but we must also account for packing which requires
        # latent height and width to be divisible by 2.
        height = 2 * (int(height) // (self.vae_scale_factor * 2))
        width = 2 * (int(width) // (self.vae_scale_factor * 2))

        shape = (batch_size, 1, num_channels_latents, height, width)

        if latents is not None:
            return latents.to(device=device, dtype=dtype)

        if isinstance(generator, list) and len(generator) != batch_size:
            raise ValueError(
                f"You have passed a list of generators of length {len(generator)}, but requested an effective batch"
                f" size of {batch_size}. Make sure the batch size matches the length of the generators."
            )

        latents = randn_tensor(shape, generator=generator, device=device, dtype=dtype)
        latents = self._pack_latents(latents, batch_size, num_channels_latents, height, width)

        return latents

    @property
    def guidance_scale(self):
        return self._guidance_scale

    @property
    def attention_kwargs(self):
        return self._attention_kwargs

    @property
    def num_timesteps(self):
        return self._num_timesteps

    @property
    def current_timestep(self):
        return self._current_timestep

    @property
    def interrupt(self):
        return self._interrupt


    def encode_prompt(        
            self,
        prompt: Union[str, List[str]],
        device: Optional[torch.device] = None,
        num_images_per_prompt: int = 1,
        prompt_embeds: Optional[torch.Tensor] = None,
        prompt_embeds_mask: Optional[torch.Tensor] = None,
        max_sequence_length: int = 1024,
        text_position = None,
    ):
        """
        Args:
            prompt (str or List[str], optional): prompt to be encoded
            device (torch.device): torch device
            num_images_per_prompt (int): number of images to be generated per prompt
            prompt_embeds (torch.Tensor, optional): Pre-generated embeddings. If provided, embeddings won't be recomputed.
            prompt_embeds_mask (torch.Tensor, optional): Pre-generated attention mask matching prompt_embeds.
            max_sequence_length (int): max sequence length after padding/truncation.
            text_position (List[Dict], optional): 每个样本关于单字符在原始 prompt 文本中的坐标映射，
                形如：[{ '字': { idx_in_prompt:int -> [x,y], ... }, ... }, ...]，与 forward 中一致。
        Returns:
            prompt_embeds: [batchnum_images_per_prompt, seq_len, hidden_size]
            prompt_embeds_mask: [batchnum_images_per_prompt, seq_len]
            postion_lists: List[List[List[int]]], 长度与 batch*num_images_per_prompt 对齐，每个内部 list 长度为 seq_len，每个元素为 [x,y]
        """
        import re
        device = device or self._execution_device





        # def forward(self, caption, ref_images=None, text_position=None):
        if isinstance(prompt, list):
            text_list = prompt
        else:
            text_list = [prompt]
        ref_images = [None] * len(text_list)
        embs = torch.zeros(
            len(text_list),
            max_sequence_length,
            self.text_encoder.config.hidden_size,
            dtype=torch.bfloat16,
            device=device,
        )
        # hidden_states = torch.zeros(
        #     len(text_list),
        #     max_sequence_length,
        #     self.text_encoder.config.hidden_size,
        #     dtype=torch.bfloat16,
        #     device=torch.cuda.current_device(),
        # )
        masks = torch.zeros(
            len(text_list),
            max_sequence_length,
            dtype=torch.long,
            device=device,
        )
        input_ids_list = []
        attention_mask_list = []
        emb_list = []
        if isinstance(text_position, dict):
            text_position = [x for x in text_position.items()]
            
        postion_lists = []
        for idx, (txt, imgs) in enumerate(zip(text_list, ref_images)):
            if "obj" not in self.data_type:
                sub_text_position = text_position[idx]
            else:
                sub_text_position = text_position
            messages = [{"role": "user", "content": []}]

            # messages[0]["content"].append({"type": "text", "text": f"{self.prefix}"})

            # if imgs is not None:
            #     if isinstance(imgs, list):
            #         # 如果是列表，则逐个处理
            #         for img in imgs:
            #             messages[0]["content"].append({"type": "image", "image": to_pil(img)})
            #     else:
            #         # 如果是单个图像对象，直接处理
            #         messages[0]["content"].append({"type": "image", "image": to_pil(imgs)})

            # 再添加 text
            messages[0]["content"] = f"{txt}"

            # messages_send_to_template = deepcopy(messages)
            # messages_send_to_template[0]["content"] = messages[0]["content"][1]['text']
            # Preparation for inference
            text = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, add_vision_id=True
            )

            # image_inputs, video_inputs = process_vision_info(messages)
            drop_idx = self.prompt_template_encode_start_idx
            inputs = self.tokenizer(
                text=[text],
                max_length=self.tokenizer_max_length + drop_idx, 
                padding=True, truncation=True, return_tensors="pt"
            )

            old_inputs_ids = inputs.input_ids
            old_postion_list = [[0,0]  for _  in range(old_inputs_ids.shape[1])]
            text_split_list = split_string(text,type=self.data_type)

            token_list = []
            new_postion_list = []
            
            ## 匹配中文引号中的绘制文本
            pattern = r'[“"\'](.*?)["”\']'
            txt_find_dict = {}

            for text_each in text_split_list:
                ## NOTE 考虑多次出现
                if text_each in txt_find_dict:
                    find_time = txt_find_dict[text_each] + 1
                else:
                    txt_find_dict[text_each] = 1
                    find_time = 1

                ## text 会加中文引号 单独处理
                is_position_item=False
                if '”' in text_each:
                    single_txt = re.findall(pattern, text_each)[0]if len(re.findall(pattern, text_each)) == 1 else text_each
                    is_position_item = True
                else:
                    single_txt = text_each

                ## 找到当前分割字符 对应原来字符串的位置
                cur_txt_idx = self.find_nth_occurrence(txt, single_txt, find_time)
                if "obj" in self.data_type:
                    found = next((d for d in sub_text_position if single_txt in d), None)
                else:
                    found = (single_txt not in sub_text_position)

                if is_position_item and sub_text_position is not None:
                    if not found or cur_txt_idx == -1 or ("text" in self.data_type and cur_txt_idx not in sub_text_position[single_txt]):
                        cur_txt_postion = [0 ,0]
                    else:
                        if "text" in self.data_type:
                            cur_txt_postion = sub_text_position[single_txt][cur_txt_idx]
                        elif "obj" in self.data_type:
                            cur_txt_postion = found[single_txt][single_txt]
                            sub_text_position.remove(found)  # 删除已使用的项
                        else:
                            cur_txt_postion = sub_text_position[single_txt][single_txt]
                else:
                    cur_txt_postion = [0 ,0]

                
                txt_inputs = self.tokenizer(
                    text=text_each,
                    max_length=self.tokenizer_max_length + drop_idx, 
                    padding=True, truncation=True, return_tensors="pt"
                    # max_length=max_sequence_length #self.tokenizer_max_length + drop_idx,
                )
    
                token_each = txt_inputs.input_ids


                if token_each[0][0] == 2073 and token_each[0][-1] == 854:
                    token_each = token_each[:, 1:-1]
                    token_list.append(token_each)
                else:
                    token_list.append(token_each)

                for token_num_idx in range(token_each.shape[1]):
                    new_postion_list.append(cur_txt_postion)
                    
            new_txt_ids = torch.cat(token_list, dim=1).to(device)
            new_txt_ids = new_txt_ids.to(old_inputs_ids.device)

            idx1 = (old_inputs_ids == 151645).nonzero(as_tuple=True)[1][0]  # 第一个 im 结束符
            idx2 = (new_txt_ids == 151645).nonzero(as_tuple=True)[1][0]  #  第一个 im 结束符
            # 原先是为了以图片为分隔符151653，保留图片，现在没有图片了，以im_end为分隔符151645
            inputs.input_ids = torch.cat([old_inputs_ids[0, :idx1], new_txt_ids[0, idx2:]], dim=0).unsqueeze(0)
            postion_list = old_postion_list[:idx1] + new_postion_list[idx2:]
            inputs.attention_mask = (inputs.input_ids > 0).long()
            outputs = self.text_encoder(
                input_ids=inputs.input_ids.to(device),
                attention_mask=inputs.attention_mask.to(device),
                # pixel_values=inputs.pixel_values.to(device),
                # image_grid_thw=inputs.image_grid_thw.to(device),
                output_hidden_states=True,
            )

            postion_lists.append(postion_list)

            emb = outputs["hidden_states"][-1]

            assert emb.shape[1] == len(postion_list), "postion ids mismatch"

            padding_needed = max_sequence_length - len(postion_list)
            
            if padding_needed >= 0:
                for padding_ids in range(padding_needed):
                    postion_list.append([0, 0])

                embs[idx, : min(max_sequence_length, emb.shape[1])] = emb[0, :][: max_sequence_length]

                masks[idx, : max_sequence_length] = torch.ones(
                    (max_sequence_length),
                    dtype=torch.long,
                    device=device,
                )
                # masks[idx, : min(max_sequence_length, emb.shape[1])] = torch.ones(
                #     (min(max_sequence_length, emb.shape[1])),
                #     dtype=torch.long,
                #     device=torch.cuda.current_device(),
                # )
            else:
                postion_list = postion_list[: max_sequence_length]

                embs[idx, : min(max_sequence_length, emb.shape[1])] = emb[0, :][: max_sequence_length]

                masks[idx, : min(max_sequence_length, emb.shape[1])] = torch.ones(
                    (min(max_sequence_length, emb.shape[1])),
                    dtype=torch.long,
                    device=device,
                )

            #


        return embs, masks, postion_lists


    def encode_prompt_pre(
        self,
        prompt: Union[str, List[str]],
        device: Optional[torch.device] = None,
        num_images_per_prompt: int = 1,
        prompt_embeds: Optional[torch.Tensor] = None,
        prompt_embeds_mask: Optional[torch.Tensor] = None,
        max_sequence_length: int = 1024,
        text_position = None,
    ):
        r"""

        Args:
            prompt (`str` or `List[str]`, *optional*):
                prompt to be encoded
            device: (`torch.device`):
                torch device
            num_images_per_prompt (`int`):
                number of images that should be generated per prompt
            prompt_embeds (`torch.Tensor`, *optional*):
                Pre-generated text embeddings. Can be used to easily tweak text inputs, *e.g.* prompt weighting. If not
                provided, text embeddings will be generated from `prompt` input argument.
        """
        device = device or self._execution_device

        prompt = [prompt] if isinstance(prompt, str) else prompt
        batch_size = len(prompt) if prompt_embeds is None else prompt_embeds.shape[0]

        if prompt_embeds is None:
            prompt_embeds, prompt_embeds_mask = self._get_qwen_prompt_embeds(prompt, device)

        prompt_embeds = prompt_embeds[:, :max_sequence_length]
        prompt_embeds_mask = prompt_embeds_mask[:, :max_sequence_length]

        _, seq_len, _ = prompt_embeds.shape
        prompt_embeds = prompt_embeds.repeat(1, num_images_per_prompt, 1)
        prompt_embeds = prompt_embeds.view(batch_size * num_images_per_prompt, seq_len, -1)
        prompt_embeds_mask = prompt_embeds_mask.repeat(1, num_images_per_prompt, 1)
        prompt_embeds_mask = prompt_embeds_mask.view(batch_size * num_images_per_prompt, seq_len)

        return prompt_embeds, prompt_embeds_mask,None

    def align_text_positions_to_image_grid(
        self,
        text_embeds: torch.Tensor,
        text_positions: List[List[List[float]]],
        img_ids: torch.Tensor,  # ← 保留这个参数
        device: torch.device,
        dtype: torch.dtype,
        clamp: bool = True,
    ) -> torch.Tensor:
        """
        改进版本：结合两种方法的优点
        
        Args:
            text_embeds: (bs, seq_len, hidden_size)
            text_positions: 相对坐标 [x, y]，范围 [0, 1]
            img_ids: (bs, num_patches, 3)，从模型实际使用的网格生成
            clamp: 是否限制坐标范围
        
        Returns:
            text_ids: (bs, seq_len, 3)
        """
        bs, text_seq_len, _ = text_embeds.shape
        
        # ========== 方法1：从 img_ids 推断（更安全）==========
        img_ids_first = img_ids[0]  # (num_patches, 3)
        
        # 推断网格尺寸
        max_y = img_ids_first[:, 1].max().item()
        max_x = img_ids_first[:, 2].max().item()
        min_y = img_ids_first[:, 1].min().item()
        min_x = img_ids_first[:, 2].min().item()
        
        grid_h = int(max_y - min_y + 1)
        grid_w = int(max_x - min_x + 1)
        
        # 验证网格的完整性
        expected_patches = grid_h * grid_w
        actual_patches = img_ids.shape[1]
        
        if expected_patches != actual_patches:
            print(f"[WARNING] 网格可能不完整: 推断{grid_h}x{grid_w}={expected_patches}, 实际{actual_patches}")
        
        # ========== 转换文本位置 ==========
        # 截断到最大序列长度
        max_len = min(text_seq_len, 640)
        text_positions_truncated = [pos[:max_len] for pos in text_positions]
        
        # 转换为张量 (bs, max_len, 2)
        text_positions_tensor = torch.tensor(
            text_positions_truncated,
            device=device,
            dtype=dtype
        )
        
        # 相对坐标 [0, 1] → 绝对坐标 [min, max]
        # 注意：使用连续坐标，不要离散化
        grid_y = min_y + text_positions_tensor[..., 1] * (max_y - min_y)
        grid_x = min_x + text_positions_tensor[..., 0] * (max_x - min_x)
        
        # ========== 边界处理 ==========
        if clamp:
            grid_y = torch.clamp(grid_y, min_y, max_y)
            grid_x = torch.clamp(grid_x, min_x, max_x)
        
        # ========== 构建输出 ==========
        text_ids = torch.zeros(bs, text_seq_len, 3, device=device, dtype=dtype)
        
        # 填充实际有位置的部分
        text_ids[:, :max_len, 0] = 0  # 时间维度（单帧为0）
        text_ids[:, :max_len, 1] = grid_y
        text_ids[:, :max_len, 2] = grid_x
        
        # 剩余部分保持为0（padding）
        
        return text_ids





    

    @torch.no_grad()
    @replace_example_docstring(EXAMPLE_DOC_STRING)
    def __call__(        self,
        prompt: Union[str, List[str]] = None,
        text_position = None,
        negative_prompt: Union[str, List[str]] = None,
        true_cfg_scale: float = 4.0,
        height: Optional[int] = None,
        width: Optional[int] = None,
        num_inference_steps: int = 50,
        sigmas: Optional[List[float]] = None,
        guidance_scale: Optional[float] = None,
        num_images_per_prompt: int = 1,
        generator: Optional[Union[torch.Generator, List[torch.Generator]]] = None,
        latents: Optional[torch.Tensor] = None,
        prompt_embeds: Optional[torch.Tensor] = None,
        prompt_embeds_mask: Optional[torch.Tensor] = None,
        negative_prompt_embeds: Optional[torch.Tensor] = None,
        negative_prompt_embeds_mask: Optional[torch.Tensor] = None,
        output_type: Optional[str] = "pil",
        return_dict: bool = True,
        attention_kwargs: Optional[Dict[str, Any]] = None,
        callback_on_step_end: Optional[Callable[[int, int, Dict], None]] = None,
        callback_on_step_end_tensor_inputs: List[str] = ["latents"],
        max_sequence_length: int = 512,
    ):
        r"""
        Function invoked when calling the pipeline for generation.

        Args:
            prompt (`str` or `List[str]`, *optional*):
                The prompt or prompts to guide the image generation. If not defined, one has to pass `prompt_embeds`.
                instead.
        Examples:

        Returns:
            [`~pipelines.qwenimage.QwenImagePipelineOutput`] or `tuple`:
            [`~pipelines.qwenimage.QwenImagePipelineOutput`] if `return_dict` is True, otherwise a `tuple`. When
            returning a tuple, the first element is a list with the generated images.
        """

        height = height or self.default_sample_size * self.vae_scale_factor
        width = width or self.default_sample_size * self.vae_scale_factor

        # 1. Check inputs. Raise error if not correct
        self.check_inputs(
            prompt,
            height,
            width,
            negative_prompt=negative_prompt,
            prompt_embeds=prompt_embeds,
            negative_prompt_embeds=negative_prompt_embeds,
            prompt_embeds_mask=prompt_embeds_mask,
            negative_prompt_embeds_mask=negative_prompt_embeds_mask,
            callback_on_step_end_tensor_inputs=callback_on_step_end_tensor_inputs,
            max_sequence_length=max_sequence_length,
        )

        self._guidance_scale = guidance_scale
        self._attention_kwargs = attention_kwargs
        self._current_timestep = None
        self._interrupt = False

        # 2. Define call parameters
        if prompt is not None and isinstance(prompt, str):
            batch_size = 1
        elif prompt is not None and isinstance(prompt, list):
            batch_size = len(prompt)
            if self.data_type == "obj_coco":
                style_prompt = "COCO style: "
                # 对 batch 中每个 prompt 加前缀
                try:
                    prompt = [style_prompt + p for p in prompt]
                except Exception as e:
                    print(e)
                    prompt = [[style_prompt] + p for p in prompt]
        else:
            batch_size = prompt_embeds.shape[0]

        device = self._execution_device

        has_neg_prompt = negative_prompt is not None or (
            negative_prompt_embeds is not None and negative_prompt_embeds_mask is not None
        )

        if true_cfg_scale > 1 and not has_neg_prompt:
            logger.warning(
                f"true_cfg_scale is passed as {true_cfg_scale}, but classifier-free guidance is not enabled since no negative_prompt is provided."
            )
        elif true_cfg_scale <= 1 and has_neg_prompt:
            logger.warning(
                " negative_prompt is passed but classifier-free guidance is not enabled since true_cfg_scale <= 1"
            )

        do_true_cfg = true_cfg_scale > 1 and has_neg_prompt
        prompt_embeds, prompt_embeds_mask,position_list = self.encode_prompt(
            prompt=prompt,
            text_position=text_position,
            prompt_embeds=prompt_embeds,
            prompt_embeds_mask=prompt_embeds_mask,
            device=device,
            num_images_per_prompt=num_images_per_prompt,
            max_sequence_length=max_sequence_length,
        )


        if do_true_cfg:
            text_position_zero = []
            text_position_zero.append({'': [0,0]})
            negative_prompt_embeds, negative_prompt_embeds_mask,_ = self.encode_prompt(
                prompt=negative_prompt,
                prompt_embeds=negative_prompt_embeds,
                text_position=text_position_zero,
                prompt_embeds_mask=negative_prompt_embeds_mask,
                device=device,
                num_images_per_prompt=num_images_per_prompt,
                max_sequence_length=max_sequence_length,
            )

        # 4. Prepare latent variables
        num_channels_latents = self.transformer.config.in_channels // 4
        latents = self.prepare_latents(
            batch_size * num_images_per_prompt,
            num_channels_latents,
            height,
            width,
            prompt_embeds.dtype,
            device,
            generator,
            latents,
        )
        img_shapes = [[(1, height // self.vae_scale_factor // 2, width // self.vae_scale_factor // 2)]] * batch_size

        # 5. Prepare timesteps
        sigmas = np.linspace(1.0, 1 / num_inference_steps, num_inference_steps) if sigmas is None else sigmas
        image_seq_len = latents.shape[1]
        mu = calculate_shift(
            image_seq_len,
            self.scheduler.config.get("base_image_seq_len", 256),
            self.scheduler.config.get("max_image_seq_len", 4096),
            self.scheduler.config.get("base_shift", 0.5),
            self.scheduler.config.get("max_shift", 1.15),
        )
        timesteps, num_inference_steps = retrieve_timesteps(
            self.scheduler,
            num_inference_steps,
            device,
            sigmas=sigmas,
            mu=mu,
        )
        num_warmup_steps = max(len(timesteps) - num_inference_steps * self.scheduler.order, 0)
        self._num_timesteps = len(timesteps)

        # handle guidance
        if self.transformer.config.guidance_embeds and guidance_scale is None:
            raise ValueError("guidance_scale is required for guidance-distilled model.")
        elif self.transformer.config.guidance_embeds:
            guidance = torch.full([1], guidance_scale, device=device, dtype=torch.float32)
            guidance = guidance.expand(latents.shape[0])
        elif not self.transformer.config.guidance_embeds and guidance_scale is not None:
            logger.warning(
                f"guidance_scale is passed as {guidance_scale}, but ignored since the model is not guidance-distilled."
            )
            guidance = None
        elif not self.transformer.config.guidance_embeds and guidance_scale is None:
            guidance = None

        if self.attention_kwargs is None:
            self._attention_kwargs = {}

        txt_seq_lens = prompt_embeds_mask.sum(dim=1).tolist() if prompt_embeds_mask is not None else None
        negative_txt_seq_lens = (
            negative_prompt_embeds_mask.sum(dim=1).tolist() if negative_prompt_embeds_mask is not None else None
        )

        
        start_h = start_w = 0
        h = img_shapes[0][0][1]*2
        w = img_shapes[0][0][2]*2
        img_ids = torch.zeros((h // 2, w // 2, 3), device=latents.device)
        img_ids[..., 1] = img_ids[..., 1] + torch.arange(start_h, start_h + h // 2, device=latents.device)[:, None]
        img_ids[..., 2] = img_ids[..., 2] + torch.arange(start_w, start_w + w // 2, device=latents.device)[None, :]
        img_ids = repeat(img_ids, "h w c -> b (h w) c", b=batch_size)

        
        # txt_ids = self.align_text_positions_to_image_grid(prompt_embeds, 
        #                                                   position_list, 
        #                                                   img_ids,
        #                                                     latents.device, 
        #                                                     latents.dtype,
        #                                                     # img_id_shape=[bs,h // 2,w // 2]
        #                                                     )

        # txt_ids = self.align_text_positions_to_image_grid(prompt_embeds, position_list, None, latents.device, latents.dtype)


        # 6. Denoising loop
        self.scheduler.set_begin_index(0)
        with self.progress_bar(total=num_inference_steps) as progress_bar:
            for i, t in enumerate(timesteps):
                if self.interrupt:
                    continue

                self._current_timestep = t
                # broadcast to batch dimension in a way that's compatible with ONNX/Core ML
                timestep = t.expand(latents.shape[0]).to(latents.dtype)
                with self.transformer.cache_context("cond"):
                    noise_pred = self.transformer(
                        hidden_states=latents,
                        timestep=timestep / 1000,
                        guidance=guidance,
                        txt_ids=position_list,
                        encoder_hidden_states_mask=prompt_embeds_mask,
                        encoder_hidden_states=prompt_embeds,
                        img_shapes=img_shapes,
                        txt_seq_lens=txt_seq_lens,
                        attention_kwargs=self.attention_kwargs,
                        return_dict=False,
                    )[0]

                if do_true_cfg:
                    with self.transformer.cache_context("uncond"):
                        neg_noise_pred = self.transformer(
                            hidden_states=latents,
                            timestep=timestep / 1000,
                            guidance=guidance,
                            encoder_hidden_states_mask=negative_prompt_embeds_mask,
                            encoder_hidden_states=negative_prompt_embeds,
                            img_shapes=img_shapes,
                            txt_seq_lens=negative_txt_seq_lens,
                            attention_kwargs=self.attention_kwargs,
                            return_dict=False,
                        )[0]
                    comb_pred = neg_noise_pred + true_cfg_scale * (noise_pred - neg_noise_pred)

                    cond_norm = torch.norm(noise_pred, dim=-1, keepdim=True)
                    noise_norm = torch.norm(comb_pred, dim=-1, keepdim=True)
                    noise_pred = comb_pred * (cond_norm / noise_norm)

                # compute the previous noisy sample x_t -> x_t-1
                latents_dtype = latents.dtype
                latents = self.scheduler.step(noise_pred, t, latents, return_dict=False)[0]

                if latents.dtype != latents_dtype:
                    if torch.backends.mps.is_available():
                        # some platforms (eg. apple mps) misbehave due to a pytorch bug: https://github.com/pytorch/pytorch/pull/99272
                        latents = latents.to(latents_dtype)

                if callback_on_step_end is not None:
                    callback_kwargs = {}
                    for k in callback_on_step_end_tensor_inputs:
                        callback_kwargs[k] = locals()[k]
                    callback_outputs = callback_on_step_end(self, i, t, callback_kwargs)

                    latents = callback_outputs.pop("latents", latents)
                    prompt_embeds = callback_outputs.pop("prompt_embeds", prompt_embeds)

                # call the callback, if provided
                if i == len(timesteps) - 1 or ((i + 1) > num_warmup_steps and (i + 1) % self.scheduler.order == 0):
                    progress_bar.update()

                if XLA_AVAILABLE:
                    xm.mark_step()

        self._current_timestep = None
        if output_type == "latent":
            image = latents
        else:
            latents = self._unpack_latents(latents, height, width, self.vae_scale_factor)
            latents = latents.to(self.vae.dtype)
            latents_mean = (
                torch.tensor(self.vae.config.latents_mean)
                .view(1, self.vae.config.z_dim, 1, 1, 1)
                .to(latents.device, latents.dtype)
            )
            latents_std = 1.0 / torch.tensor(self.vae.config.latents_std).view(1, self.vae.config.z_dim, 1, 1, 1).to(
                latents.device, latents.dtype
            )
            latents = latents / latents_std + latents_mean
            image = self.vae.decode(latents, return_dict=False)[0][:, :, 0]
            image = self.image_processor.postprocess(image, output_type=output_type)

        # Offload all models
        self.maybe_free_model_hooks()

        if not return_dict:
            return (image,)

        return QwenImagePipelineOutput(images=image)
    

class SpaGDiTPipeline(SpaGDiTBasePipeline):
    r"""
    V2：在 __call__ 中改走 encode_prompt_pre (原版encode方式),不做文本位置对齐。

    The QwenImage pipeline for text-to-image generation.

    Args:
        transformer ([`QwenImageTransformer2DModel`]):
            Conditional Transformer (MMDiT) architecture to denoise the encoded image latents.
        scheduler ([`FlowMatchEulerDiscreteScheduler`]):
            A scheduler to be used in combination with `transformer` to denoise the encoded image latents.
        vae ([`AutoencoderKL`]):
            Variational Auto-Encoder (VAE) Model to encode and decode images to and from latent representations.
        text_encoder ([`Qwen2.5-VL-7B-Instruct`]):
            [Qwen2.5-VL-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct), specifically the
            [Qwen2.5-VL-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct) variant.
        tokenizer (`QwenTokenizer`):
            Tokenizer of class
            [CLIPTokenizer](https://huggingface.co/docs/transformers/en/model_doc/clip#transformers.CLIPTokenizer).
    """

    model_cpu_offload_seq = "text_encoder->transformer->vae"
    _callback_tensor_inputs = ["latents", "prompt_embeds"]
    def __init__(
        self,
        scheduler,
        vae,
        text_encoder,
        tokenizer,
        transformer,
        ):
        super().__init__(
            scheduler=scheduler,
            vae=vae,
            text_encoder=text_encoder,
            tokenizer=tokenizer,
            transformer=transformer,
        )

    @torch.no_grad()
    @replace_example_docstring(EXAMPLE_DOC_STRING)
    def __call__(        self,
        prompt: Union[str, List[str]] = None,
        text_position = None,
        negative_prompt: Union[str, List[str]] = None,
        true_cfg_scale: float = 4.0,
        height: Optional[int] = None,
        width: Optional[int] = None,
        num_inference_steps: int = 50,
        sigmas: Optional[List[float]] = None,
        guidance_scale: Optional[float] = None,
        num_images_per_prompt: int = 1,
        generator: Optional[Union[torch.Generator, List[torch.Generator]]] = None,
        latents: Optional[torch.Tensor] = None,
        prompt_embeds: Optional[torch.Tensor] = None,
        prompt_embeds_mask: Optional[torch.Tensor] = None,
        negative_prompt_embeds: Optional[torch.Tensor] = None,
        negative_prompt_embeds_mask: Optional[torch.Tensor] = None,
        output_type: Optional[str] = "pil",
        return_dict: bool = True,
        attention_kwargs: Optional[Dict[str, Any]] = None,
        callback_on_step_end: Optional[Callable[[int, int, Dict], None]] = None,
        callback_on_step_end_tensor_inputs: List[str] = ["latents"],
        max_sequence_length: int = 512,
    ):
        r"""
        Function invoked when calling the pipeline for generation.

        Args:
            prompt (`str` or `List[str]`, *optional*):
                The prompt or prompts to guide the image generation. If not defined, one has to pass `prompt_embeds`.
                instead.
        Examples:

        Returns:
            [`~pipelines.qwenimage.QwenImagePipelineOutput`] or `tuple`:
            [`~pipelines.qwenimage.QwenImagePipelineOutput`] if `return_dict` is True, otherwise a `tuple`. When
            returning a tuple, the first element is a list with the generated images.
        """

        height = height or self.default_sample_size * self.vae_scale_factor
        width = width or self.default_sample_size * self.vae_scale_factor

        # 1. Check inputs. Raise error if not correct
        self.check_inputs(
            prompt,
            height,
            width,
            negative_prompt=negative_prompt,
            prompt_embeds=prompt_embeds,
            negative_prompt_embeds=negative_prompt_embeds,
            prompt_embeds_mask=prompt_embeds_mask,
            negative_prompt_embeds_mask=negative_prompt_embeds_mask,
            callback_on_step_end_tensor_inputs=callback_on_step_end_tensor_inputs,
            max_sequence_length=max_sequence_length,
        )

        self._guidance_scale = guidance_scale
        self._attention_kwargs = attention_kwargs
        self._current_timestep = None
        self._interrupt = False

        # 2. Define call parameters
        if prompt is not None and isinstance(prompt, str):
            batch_size = 1
        elif prompt is not None and isinstance(prompt, list):
            batch_size = len(prompt)
        else:
            batch_size = prompt_embeds.shape[0]

        device = self._execution_device

        has_neg_prompt = negative_prompt is not None or (
            negative_prompt_embeds is not None and negative_prompt_embeds_mask is not None
        )

        if true_cfg_scale > 1 and not has_neg_prompt:
            logger.warning(
                f"true_cfg_scale is passed as {true_cfg_scale}, but classifier-free guidance is not enabled since no negative_prompt is provided."
            )
        elif true_cfg_scale <= 1 and has_neg_prompt:
            logger.warning(
                " negative_prompt is passed but classifier-free guidance is not enabled since true_cfg_scale <= 1"
            )

        do_true_cfg = true_cfg_scale > 1 and has_neg_prompt
        prompt_embeds, prompt_embeds_mask,position_list = self.encode_prompt_pre(
            prompt=prompt,
            text_position=text_position,
            prompt_embeds=prompt_embeds,
            prompt_embeds_mask=prompt_embeds_mask,
            device=device,
            num_images_per_prompt=num_images_per_prompt,
            max_sequence_length=max_sequence_length,
        )

        
        if do_true_cfg:
            # encode_prompt indexes this list once per negative prompt.
            text_position_zero = [{'': [0, 0]} for _ in range(batch_size)]
            negative_prompt_embeds, negative_prompt_embeds_mask,_ = self.encode_prompt(
                prompt=negative_prompt,
                prompt_embeds=negative_prompt_embeds,
                text_position=text_position_zero,
                prompt_embeds_mask=negative_prompt_embeds_mask,
                device=device,
                num_images_per_prompt=num_images_per_prompt,
                max_sequence_length=max_sequence_length,
            )

        # 4. Prepare latent variables
        num_channels_latents = self.transformer.config.in_channels // 4
        latents = self.prepare_latents(
            batch_size * num_images_per_prompt,
            num_channels_latents,
            height,
            width,
            prompt_embeds.dtype,
            device,
            generator,
            latents,
        )
        img_shapes = [[(1, height // self.vae_scale_factor // 2, width // self.vae_scale_factor // 2)]] * batch_size

        # 5. Prepare timesteps
        sigmas = np.linspace(1.0, 1 / num_inference_steps, num_inference_steps) if sigmas is None else sigmas
        image_seq_len = latents.shape[1]
        mu = calculate_shift(
            image_seq_len,
            self.scheduler.config.get("base_image_seq_len", 256),
            self.scheduler.config.get("max_image_seq_len", 4096),
            self.scheduler.config.get("base_shift", 0.5),
            self.scheduler.config.get("max_shift", 1.15),
        )
        timesteps, num_inference_steps = retrieve_timesteps(
            self.scheduler,
            num_inference_steps,
            device,
            sigmas=sigmas,
            mu=mu,
        )
        num_warmup_steps = max(len(timesteps) - num_inference_steps * self.scheduler.order, 0)
        self._num_timesteps = len(timesteps)

        # handle guidance
        if self.transformer.config.guidance_embeds and guidance_scale is None:
            raise ValueError("guidance_scale is required for guidance-distilled model.")
        elif self.transformer.config.guidance_embeds:
            guidance = torch.full([1], guidance_scale, device=device, dtype=torch.float32)
            guidance = guidance.expand(latents.shape[0])
        elif not self.transformer.config.guidance_embeds and guidance_scale is not None:
            logger.warning(
                f"guidance_scale is passed as {guidance_scale}, but ignored since the model is not guidance-distilled."
            )
            guidance = None
        elif not self.transformer.config.guidance_embeds and guidance_scale is None:
            guidance = None

        if self.attention_kwargs is None:
            self._attention_kwargs = {}

        txt_seq_lens = prompt_embeds_mask.sum(dim=1).tolist() if prompt_embeds_mask is not None else None
        negative_txt_seq_lens = (
            negative_prompt_embeds_mask.sum(dim=1).tolist() if negative_prompt_embeds_mask is not None else None
        )

        


        # txt_ids = self.align_text_positions_to_image_grid(prompt_embeds, position_list, None, latents.device, latents.dtype)


        # 6. Denoising loop
        self.scheduler.set_begin_index(0)
        with self.progress_bar(total=num_inference_steps) as progress_bar:
            for i, t in enumerate(timesteps):
                if self.interrupt:
                    continue

                self._current_timestep = t
                # broadcast to batch dimension in a way that's compatible with ONNX/Core ML
                timestep = t.expand(latents.shape[0]).to(latents.dtype)
                with self.transformer.cache_context("cond"):
                    noise_pred = self.transformer(
                        hidden_states=latents,
                        timestep=timestep / 1000,
                        guidance=guidance,
                        txt_ids=position_list,
                        encoder_hidden_states_mask=prompt_embeds_mask,
                        encoder_hidden_states=prompt_embeds,
                        img_shapes=img_shapes,
                        txt_seq_lens=txt_seq_lens,
                        attention_kwargs=self.attention_kwargs,
                        return_dict=False,
                    )[0]

                if do_true_cfg:
                    with self.transformer.cache_context("uncond"):
                        neg_noise_pred = self.transformer(
                            hidden_states=latents,
                            timestep=timestep / 1000,
                            guidance=guidance,
                            encoder_hidden_states_mask=negative_prompt_embeds_mask,
                            encoder_hidden_states=negative_prompt_embeds,
                            img_shapes=img_shapes,
                            txt_seq_lens=negative_txt_seq_lens,
                            attention_kwargs=self.attention_kwargs,
                            return_dict=False,
                        )[0]
                    comb_pred = neg_noise_pred + true_cfg_scale * (noise_pred - neg_noise_pred)

                    cond_norm = torch.norm(noise_pred, dim=-1, keepdim=True)
                    noise_norm = torch.norm(comb_pred, dim=-1, keepdim=True)
                    noise_pred = comb_pred * (cond_norm / noise_norm)

                # compute the previous noisy sample x_t -> x_t-1
                latents_dtype = latents.dtype
                latents = self.scheduler.step(noise_pred, t, latents, return_dict=False)[0]

                if latents.dtype != latents_dtype:
                    if torch.backends.mps.is_available():
                        # some platforms (eg. apple mps) misbehave due to a pytorch bug: https://github.com/pytorch/pytorch/pull/99272
                        latents = latents.to(latents_dtype)

                if callback_on_step_end is not None:
                    callback_kwargs = {}
                    for k in callback_on_step_end_tensor_inputs:
                        callback_kwargs[k] = locals()[k]
                    callback_outputs = callback_on_step_end(self, i, t, callback_kwargs)

                    latents = callback_outputs.pop("latents", latents)
                    prompt_embeds = callback_outputs.pop("prompt_embeds", prompt_embeds)

                # call the callback, if provided
                if i == len(timesteps) - 1 or ((i + 1) > num_warmup_steps and (i + 1) % self.scheduler.order == 0):
                    progress_bar.update()

                if XLA_AVAILABLE:
                    xm.mark_step()

        self._current_timestep = None
        if output_type == "latent":
            image = latents
        else:
            latents = self._unpack_latents(latents, height, width, self.vae_scale_factor)
            latents = latents.to(self.vae.dtype)
            latents_mean = (
                torch.tensor(self.vae.config.latents_mean)
                .view(1, self.vae.config.z_dim, 1, 1, 1)
                .to(latents.device, latents.dtype)
            )
            latents_std = 1.0 / torch.tensor(self.vae.config.latents_std).view(1, self.vae.config.z_dim, 1, 1, 1).to(
                latents.device, latents.dtype
            )
            latents = latents / latents_std + latents_mean
            image = self.vae.decode(latents, return_dict=False)[0][:, :, 0]
            image = self.image_processor.postprocess(image, output_type=output_type)

        # Offload all models
        self.maybe_free_model_hooks()

        if not return_dict:
            return (image,)

        return QwenImagePipelineOutput(images=image)
