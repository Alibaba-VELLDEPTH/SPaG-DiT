import torch
from qwen_vl_utils import process_vision_info
from torchvision.transforms import ToPILImage
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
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
from diffusers.pipelines.qwenimage.pipeline_qwenimage import QwenImagePipeline
from diffusers.loaders import QwenImageLoraLoaderMixin
from typing import List,Tuple
from torch import Tensor

from diffusers.utils.torch_utils import randn_tensor
from diffusers.image_processor import VaeImageProcessor
from diffusers.loaders import QwenImageLoraLoaderMixin
from diffusers.models import AutoencoderKLQwenImage, QwenImageTransformer2DModel
from diffusers.schedulers import FlowMatchEulerDiscreteScheduler
import math





to_pil = ToPILImage()

Qwen25VL_7b_PREFIX = """Given a user prompt, generate an "Enhanced prompt" that provides detailed visual descriptions suitable for image generation. Evaluate the level of detail in the user prompt:
- If the prompt is simple, focus on adding specifics about colors, shapes, sizes, textures, and spatial relationships to create vivid and concrete scenes.
- If the prompt is already detailed, refine and enhance the existing details slightly without overcomplicating.\n
Here are examples of how to transform or refine prompts:
- User Prompt: A cat sleeping -> Enhanced: A small, fluffy white cat curled up in a round shape, sleeping peacefully on a warm sunny windowsill, surrounded by pots of blooming red flowers.
- User Prompt: A busy city street -> Enhanced: A bustling city street scene at dusk, featuring glowing street lamps, a diverse crowd of people in colorful clothing, and a double-decker bus passing by towering glass skyscrapers.\n
Please generate only the enhanced description for the prompt below and avoid including any additional commentary or evaluations:
User Prompt:"""


# def split_string(s, type="text"):
#     # 统一处理中文引号
#     s = s.replace("“", '"').replace("”", '"')
#     result = []
#     in_quotes = False
#     temp = ""
#     quote_content = ""

#     in_bold = False      # 是否在 ** ... ** 中
#     bold_content = ""
#     i = 0
#     length = len(s)

#     while i < length:
#         char = s[i]

#         # 处理 ** 粗体标记（只在 type == "obj" 时生效）
#         if type == "obj" and char == '*' and i + 1 < length and s[i + 1] == '*':
#             # 遇到 ** 切换粗体状态
#             if in_bold:
#                 # 结束粗体：把粗体内容作为一个整体对象加入结果
#                 if bold_content:
#                     # 先把之前临时累积的普通内容加入
#                     if temp:
#                         result.append(temp)
#                         temp = ""
#                     result.append("“" + bold_content + "”")
#                     bold_content = ""
#             else:
#                 # 开始粗体：把之前的普通内容先加入
#                 if temp:
#                     result.append(temp)
#                     temp = ""
#             in_bold = not in_bold
#             i += 2
#             continue

#         # 如果当前在粗体内部，则直接累加到 bold_content
#         if in_bold and type == "obj":
#             bold_content += char
#             i += 1
#             continue

#         # 处理双引号逻辑（原有逻辑）
#         if char == '"' and i > 80:
#             if not in_quotes and temp:
#                 result.append(temp)
#                 temp = ""
#             if in_quotes and type == "obj":
#                 if quote_content:
#                     result.append("“" + quote_content + "”")
#                     quote_content = ""
#             in_quotes = not in_quotes
#             i += 1
#             continue

#         if in_quotes:
#             if type == "text":
#                 if char.isspace():
#                     pass
#                 else:
#                     result.append("“" + char + "”")
#             else:  # type == "obj"
#                 quote_content += char
#         else:
#             temp += char

#         i += 1

#     # 收尾处理：未闭合的引号和粗体
#     if in_quotes and type == "obj" and quote_content:
#         result.append("“" + quote_content + "”")
#     if in_bold and type == "obj" and bold_content:
#         # 若粗体未闭合，仍将其作为一个整体对象
#         if temp:
#             result.append(temp)
#             temp = ""
#         result.append("“" + bold_content + "”")
#     if temp:
#         result.append(temp)

#     return result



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

import cv2
import matplotlib.pyplot as plt
from pathlib import Path
from typing import List, Optional


def visualize_single_head_attention(
    img_pil,
    attention_vec: np.ndarray,
    grid_h: int,
    grid_w: int,
    save_dir: Path,
    layer_idx: int,
    head_idx: int,
    prompt_str: str,
    temporal: int = 1,
    b_idx: int = 0,
) -> None:
    """
    对单个 head 的一个 query token -> image tokens 的注意力进行详细可视化。

    参数
    ----
    img_pil: PIL.Image.Image
        原图
    attention_vec: np.ndarray, shape (num_img_tokens,)
        对所有视觉 token 的注意力（已经选好了某个 query 的一行）
    grid_h, grid_w: int
        视觉 token 的空间网格大小（H, W）
    save_dir: Path
        保存目录
    layer_idx, head_idx: int
        层号 & 头号，用于文件命名
    prompt_str: str
        当前样本的文本 prompt，仅用于标题和文件名
    temporal: int
        时间维度（若是视频/多帧视觉 token），简单场景下为 1
    b_idx: int
        batch 中的索引，用于文件命名
    """

    img_np = np.array(img_pil.detach().cpu().float().permute(1,2,0).numpy())
    Path(save_dir).mkdir(parents=True, exist_ok=True)

    # ========= 处理 attention_vec，考虑 temporal =========
    expected_len = temporal * grid_h * grid_w
    attn = attention_vec
    if attn.shape[0] < expected_len:
        attn = np.pad(attn, (0, expected_len - attn.shape[0]))
    elif attn.shape[0] > expected_len:
        attn = attn[:expected_len]

    if temporal > 1:
        attn_3d = attn.reshape(temporal, grid_h, grid_w)
        attn_2d = attn_3d[0]      # 简单取第 0 帧
    else:
        attn_2d = attn.reshape(grid_h, grid_w)

    # 归一化
    attn_2d = (attn_2d - attn_2d.min()) / (attn_2d.max() - attn_2d.min() + 1e-8)

    # 上采样到原图大小
    attn_resized = cv2.resize(
        attn_2d,
        (img_np.shape[1], img_np.shape[0]),
        interpolation=cv2.INTER_CUBIC
    )

    attention_weights = attn  # flatten 的注意力

    # ========= 绘图 =========
    fig = plt.figure(figsize=(20, 12))
    gs = fig.add_gridspec(2, 3, hspace=0.3, wspace=0.3)

    # 1. 原图
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.imshow(img_np)
    ax1.set_title('Original Image', fontsize=12, fontweight='bold')
    ax1.axis('off')

    # 2. Attention Grid
    ax2 = fig.add_subplot(gs[0, 1])
    im2 = ax2.imshow(attn_2d, cmap='jet', aspect='auto')
    ax2.set_title(f'Attention Grid\n({grid_h}×{grid_w} patches)', fontsize=12, fontweight='bold')
    for i in range(grid_h + 1):
        ax2.axhline(i - 0.5, color='white', linewidth=0.5, alpha=0.5)
    for j in range(grid_w + 1):
        ax2.axvline(j - 0.5, color='white', linewidth=0.5, alpha=0.5)
    plt.colorbar(im2, ax=ax2, fraction=0.046)

    # 3. Overlay
    ax3 = fig.add_subplot(gs[0, 2])
    ax3.imshow(img_np)
    im3 = ax3.imshow(attn_resized, cmap='jet', alpha=0.5)
    ax3.set_title('Overlay', fontsize=12, fontweight='bold')
    ax3.axis('off')
    plt.colorbar(im3, ax=ax3, fraction=0.046)

    # 4. 直方图
    ax4 = fig.add_subplot(gs[1, 0])
    ax4.hist(attention_weights[:grid_h * grid_w], bins=50, alpha=0.7, color='steelblue')
    ax4.axvline(attention_weights.mean(), color='red', linestyle='--',
                linewidth=2, label=f'Mean: {attention_weights.mean():.4f}')
    ax4.set_xlabel('Attention Weight', fontsize=10)
    ax4.set_ylabel('Count', fontsize=10)
    ax4.set_title('Attention Distribution', fontsize=12, fontweight='bold')
    ax4.legend()
    ax4.grid(alpha=0.3)

    # 5. Top-K patches
    ax5 = fig.add_subplot(gs[1, 1])
    top_k = min(10, grid_h * grid_w)
    top_indices = np.argsort(attention_weights[:grid_h * grid_w])[-top_k:][::-1]
    ax5.imshow(attn_2d, cmap='jet', aspect='auto')
    for rank, idx in enumerate(top_indices):
        i = idx // grid_w
        j = idx % grid_w
        if i < grid_h and j < grid_w:
            ax5.plot(j, i, 'w*', markersize=12, markeredgecolor='black', markeredgewidth=1)
            ax5.text(j, i, str(rank + 1), color='black',
                     ha='center', va='center', fontsize=8, fontweight='bold',
                     bbox=dict(boxstyle='circle', facecolor='yellow', alpha=0.8))
    ax5.set_title(f'Top-{top_k} Attention Patches', fontsize=12, fontweight='bold')

    # 6. Top-5 区域在原图上高亮
    ax6 = fig.add_subplot(gs[1, 2])
    ax6.imshow(img_np)
    ax6.imshow(attn_resized, cmap='jet', alpha=0.2)

    patch_height = img_np.shape[0] / grid_h
    patch_width = img_np.shape[1] / grid_w

    for rank, idx in enumerate(top_indices[:5]):
        i = idx // grid_w
        j = idx % grid_w
        if i < grid_h and j < grid_w:
            y1 = int(i * patch_height)
            y2 = int((i + 1) * patch_height)
            x1 = int(j * patch_width)
            x2 = int((j + 1) * patch_width)
            rect = plt.Rectangle(
                (x1, y1), x2 - x1, y2 - y1,
                fill=False, edgecolor='red', linewidth=3
            )
            ax6.add_patch(rect)
            center_x = (x1 + x2) // 2
            center_y = (y1 + y2) // 2
            ax6.text(center_x, center_y, str(rank + 1),
                     color='white', ha='center', va='center',
                     fontsize=14, fontweight='bold',
                     bbox=dict(boxstyle='circle', facecolor='red', alpha=0.8))
    ax6.set_title('Top-5 Regions on Image', fontsize=12, fontweight='bold')
    ax6.axis('off')

    fig.suptitle(
        f'Layer {layer_idx}, Head {head_idx}\n'
        f'Prompt: "{prompt_str}"\n'
        f'Grid: {grid_h}×{grid_w}',
        fontsize=14,
        fontweight='bold'
    )

    plt.tight_layout()

    safe_prompt = str(prompt_str)[-50::].replace(' ', '_').replace('/', '_')
    save_path = save_dir +f"/attn_L{layer_idx}_H{head_idx}_b{b_idx}_{safe_prompt}.png"
    plt.savefig(save_path, dpi=200, bbox_inches='tight')
    print(f"✓ Saved attention vis: {save_path}")
    plt.close()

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
        >>> pipe.to("cuda")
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



class QwenImageConditionerBase(DiffusionPipeline, QwenImageLoraLoaderMixin):
    r"""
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

        text_encoder: Qwen2_5_VLForConditionalGeneration,
        tokenizer: Qwen2Tokenizer,

    ):
        super().__init__()

        self.register_modules(

            text_encoder=text_encoder,
            tokenizer=tokenizer,
        )
        self.vae_scale_factor = 2 ** len(self.vae.temperal_downsample) if getattr(self, "vae", None) else 8
        # QwenImage latents are turned into 2x2 patches and packed. This means the latent width and height has to be divisible
        # by the patch size. So the vae scale factor is multiplied by the patch size to account for this
        # self.image_processor = VaeImageProcessor(vae_scale_factor=self.vae_scale_factor * 2)
        self.tokenizer_max_length = 1024
        self.prompt_template_encode = "<|im_start|>system\nDescribe the image by detailing the color, shape, size, texture, quantity, text, spatial relationships of the objects and background:<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n"
        self.prompt_template_encode_start_idx = 34
        self.default_sample_size = 128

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

    def encode_prompt(
        self,
        prompt: Union[str, List[str]],
        device: Optional[torch.device] = None,
        num_images_per_prompt: int = 1,
        prompt_embeds: Optional[torch.Tensor] = None,
        prompt_embeds_mask: Optional[torch.Tensor] = None,
        max_sequence_length: int = 1024,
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

        return prompt_embeds, prompt_embeds_mask


    @torch.no_grad()
    @replace_example_docstring(EXAMPLE_DOC_STRING)
    def __call__(
        self,
    ):
        r"""
        Function invoked when calling the pipeline for generation.
        Examples:

        Returns:
            [`~pipelines.qwenimage.QwenImagePipelineOutput`] or `tuple`:
            [`~pipelines.qwenimage.QwenImagePipelineOutput`] if `return_dict` is True, otherwise a `tuple`. When
            returning a tuple, the first element is a list with the generated images.
        """
        pass


class SpaGDiTConditionerPipeline(QwenImagePipeline):
    r"""
    The QwenImage pipeline for text-to-image generation.

    Args:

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
        scheduler: FlowMatchEulerDiscreteScheduler=None,
        vae: AutoencoderKLQwenImage=None,
        transformer: QwenImageTransformer2DModel=None,
        text_encoder: Qwen2_5_VLForConditionalGeneration=None,
        tokenizer: Qwen2Tokenizer=None,
        max_length=640,
        device="cuda",
        dtype=torch.bfloat16,
        processor: AutoProcessor=None,
        data_type = "text",

    ):
        super().__init__(scheduler=scheduler,vae=vae,transformer=transformer,
                         text_encoder=text_encoder,tokenizer=tokenizer)
        # DiffusionPipeline.__init__()
        # QwenImageLoraLoaderMixin.__init__()
        self.max_length = max_length
        self.data_type = data_type
        # self.register_modules(
        #     vae=vae,
        #     text_encoder=text_encoder,
        #     tokenizer=tokenizer,
        #     transformer=transformer,
        #     scheduler=scheduler,
        # )
        # self.vae_scale_factor = 2 ** len(self.vae.temperal_downsample) if getattr(self, "vae", None) else 8
        # # QwenImage latents are turned into 2x2 patches and packed. This means the latent width and height has to be divisible
        # # by the patch size. So the vae scale factor is multiplied by the patch size to account for this
        # self.image_processor = VaeImageProcessor(vae_scale_factor=self.vae_scale_factor * 2)
        # self.tokenizer_max_length = 1024
        # self.prompt_template_encode = "<|im_start|>system\nDescribe the image by detailing the color, shape, size, texture, quantity, text, spatial relationships of the objects and background:<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n"
        # self.prompt_template_encode_start_idx = 34
        # self.default_sample_size = 128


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
            import traceback
            print(f"错误：参数 target_txt 为空。ori_txt[:100]={ori_txt[:100]!r}, n={n}")
            traceback.print_stack(limit=3)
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
        text_position: Optional[List[Dict[str, Dict[int, List[int]]]]] = None,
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

        # if self.data_type=="obj_coco":
        #     style_prompt = "COCO style: "
        #     if isinstance(prompt, list):
        #         prompt = [style_prompt]+prompt
        #     else:
        #         prompt = style_prompt+prompt




        # def forward(self, caption, ref_images=None, text_position=None):
        text_list = prompt
        ref_images = [None] * len(text_list)
        embs = torch.zeros(
            len(text_list),
            max_sequence_length,
            self.text_encoder.config.hidden_size,
            dtype=torch.bfloat16,
            device=torch.cuda.current_device(),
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
            device=torch.cuda.current_device(),
        )
        input_ids_list = []
        attention_mask_list = []
        emb_list = []

        postion_lists = []
        for idx, (txt, imgs) in enumerate(zip(text_list, ref_images)):
            sub_text_position = text_position[idx]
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
                    matches = re.findall(pattern, text_each)
                    # 当且仅当正则恰好捕获到一段“非空”内容时，才视该段为位置字符；
                    # 其它情况（包括捕获到空串：常见于 OCR 文本含 "/' 等引号导致 _split_user_part 产出 “"”/“'” 等形态）
                    # 一律回退到使用 text_each 作为整体字符串，避免给 find_nth_occurrence 传空串。
                    if len(matches) == 1 and matches[0]:
                        single_txt = matches[0]
                    else:
                        single_txt = text_each
                    is_position_item = True
                else:
                    single_txt = text_each

                ## 找到当前分割字符 对应原来字符串的位置
                # 防御：若 single_txt 仍为空（理论上 text_each 不为空时不会发生，这里只是双保险），
                # 直接令 cur_txt_idx = -1，等价于 find_nth_occurrence 找不到的语义，
                # 下游 `if not found or cur_txt_idx == -1` 分支会把坐标置为 [0, 0]，
                # 这样既不会触发警告 print，也不影响 token 与坐标的长度对齐。
                if single_txt:
                    cur_txt_idx = self.find_nth_occurrence(txt, single_txt, find_time)
                else:
                    cur_txt_idx = -1
                if is_position_item:
                    if "obj" in self.data_type and sub_text_position is not None:
                        found = next((d for d in sub_text_position if single_txt in d), None)
                    else:
                        if sub_text_position is not None:
                            found = (single_txt in sub_text_position)
                        else:
                            found = False
                else:
                    found=False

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
                    
            new_txt_ids = torch.cat(token_list, dim=1).to("cuda")
            new_txt_ids = new_txt_ids.to(old_inputs_ids.device)

            idx1 = (old_inputs_ids == 151645).nonzero(as_tuple=True)[1][0]  # 第一个 im 结束符
            idx2 = (new_txt_ids == 151645).nonzero(as_tuple=True)[1][0]  #  第一个 im 结束符
            # 原先是为了以图片为分隔符151653，保留图片，现在没有图片了，以im_end为分隔符151645
            inputs.input_ids = torch.cat([old_inputs_ids[0, :idx1], new_txt_ids[0, idx2:]], dim=0).unsqueeze(0)
            postion_list = old_postion_list[:idx1] + new_postion_list[idx2:]
            inputs.attention_mask = (inputs.input_ids > 0).long()
            outputs = self.text_encoder(
                input_ids=inputs.input_ids.to("cuda"),
                attention_mask=inputs.attention_mask.to("cuda"),
                # pixel_values=inputs.pixel_values.to("cuda"),
                # image_grid_thw=inputs.image_grid_thw.to("cuda"),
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
                    device=torch.cuda.current_device(),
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
                    device=torch.cuda.current_device(),
                )

            #


        return embs, masks, postion_lists


    def align_text_positions_to_image_grid(
        self,
        text_embeds: Tensor, 
        text_positions: List[List[List[float]]], 
        img_ids: Tensor,
        device: torch.device, 
        dtype: torch.dtype
    ) -> Tensor:
        """
        根据【相对坐标】和【图像位置编码】，生成与图像对齐的文本位置编码。

        此函数执行以下关键步骤：
        1. 从 img_ids (bs, N, 3) 中推断出图像网格的尺寸 (grid_h, grid_w)。
        2. 将输入的文本相对坐标 [rel_x, rel_y] 乘以网格尺寸，转换为网格坐标。
        3. 创建一个形状为 (bs, seq_len, 3) 的张量，其中通道1和2填充Y和X的网格坐标。

        Args:
            text_embeds (Tensor): 文本嵌入张量 (bs, seq_len, hidden_size)。
            text_positions (List[List[List[float]]]): 文本token的【相对坐标】列表 [x, y]。
            img_ids (Tensor): 图像位置编码张量 (bs, N, 3)，用于推断坐标系范围。
            device: 目标张量所在的设备。
            dtype: 目标张量的数据类型。

        Returns:
            Tensor: 与图像网格对齐的文本位置编码张量 (bs, seq_len, 3)。
        """
        import math
        # 1. 从输入中获取 batch_size 和 文本序列长度
        bs, text_seq_len, _ = text_embeds.shape
        
        # --- 核心修改：从 img_ids 推断网格尺寸 ---
        _bs, num_patches, _ = img_ids.shape
        grid_size_flat = int(math.sqrt(num_patches))
        
        # 安全性检查，确保图像块总数 N 是一个完美的平方数
        assert grid_size_flat * grid_size_flat == num_patches, \
            f"图像块的总数 ({num_patches}) 必须是一个完美的平方数。"
        
        grid_h = grid_w = grid_size_flat

        # 2. 将输入的 Python 相对坐标列表转换为 PyTorch 张量
        ## NOTE 确保截断640之前
        text_positions = [sub_postion[:640] for sub_postion in text_positions]
        text_positions_relative_tensor = torch.tensor(text_positions, device=device, dtype=dtype)
        
        # 3. 将相对坐标转换为绝对网格坐标
        # 创建一个 [grid_w, grid_h] 的张量用于广播乘法
        grid_dimensions = torch.tensor([grid_w, grid_h], device=device, dtype=dtype)
        # 乘以 grid_dimensions: [rel_x, rel_y] * [grid_w, grid_h] -> [abs_grid_x, abs_grid_y]
        grid_positions = (text_positions_relative_tensor * grid_dimensions)

        # 4. 初始化一个全零的目标张量
        text_ids = torch.zeros(bs, text_seq_len, 3, device=device, dtype=dtype)
        
        # 5. 将计算出的【网格坐标】填充到 text_ids 的相应通道中
        # grid_positions 的形状是 (bs, seq_len, 2)，其中 [..., 0] 是 grid_x, [..., 1] 是 grid_y
        
        # 将 网格Y 坐标 填充到 text_ids 的第1个通道
        text_ids[..., 1] = grid_positions[..., 1]
        
        # 将 网格X 坐标 填充到 text_ids 的第2个通道
        text_ids[..., 2] = grid_positions[..., 0]
        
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
            negative_prompt (`str` or `List[str]`, *optional*):
                The prompt or prompts not to guide the image generation. If not defined, one has to pass
                `negative_prompt_embeds` instead. Ignored when not using guidance (i.e., ignored if `true_cfg_scale` is
                not greater than `1`).
            true_cfg_scale (`float`, *optional*, defaults to 1.0):
                Guidance scale as defined in [Classifier-Free Diffusion
                Guidance](https://huggingface.co/papers/2207.12598). `true_cfg_scale` is defined as `w` of equation 2.
                of [Imagen Paper](https://huggingface.co/papers/2205.11487). Classifier-free guidance is enabled by
                setting `true_cfg_scale > 1` and a provided `negative_prompt`. Higher guidance scale encourages to
                generate images that are closely linked to the text `prompt`, usually at the expense of lower image
                quality.
            height (`int`, *optional*, defaults to self.unet.config.sample_size * self.vae_scale_factor):
                The height in pixels of the generated image. This is set to 1024 by default for the best results.
            width (`int`, *optional*, defaults to self.unet.config.sample_size * self.vae_scale_factor):
                The width in pixels of the generated image. This is set to 1024 by default for the best results.
            num_inference_steps (`int`, *optional*, defaults to 50):
                The number of denoising steps. More denoising steps usually lead to a higher quality image at the
                expense of slower inference.
            sigmas (`List[float]`, *optional*):
                Custom sigmas to use for the denoising process with schedulers which support a `sigmas` argument in
                their `set_timesteps` method. If not defined, the default behavior when `num_inference_steps` is passed
                will be used.
            guidance_scale (`float`, *optional*, defaults to None):
                A guidance scale value for guidance distilled models. Unlike the traditional classifier-free guidance
                where the guidance scale is applied during inference through noise prediction rescaling, guidance
                distilled models take the guidance scale directly as an input parameter during forward pass. Guidance
                scale is enabled by setting `guidance_scale > 1`. Higher guidance scale encourages to generate images
                that are closely linked to the text `prompt`, usually at the expense of lower image quality. This
                parameter in the pipeline is there to support future guidance-distilled models when they come up. It is
                ignored when not using guidance distilled models. To enable traditional classifier-free guidance,
                please pass `true_cfg_scale > 1.0` and `negative_prompt` (even an empty negative prompt like " " should
                enable classifier-free guidance computations).
            num_images_per_prompt (`int`, *optional*, defaults to 1):
                The number of images to generate per prompt.
            generator (`torch.Generator` or `List[torch.Generator]`, *optional*):
                One or a list of [torch generator(s)](https://pytorch.org/docs/stable/generated/torch.Generator.html)
                to make generation deterministic.
            latents (`torch.Tensor`, *optional*):
                Pre-generated noisy latents, sampled from a Gaussian distribution, to be used as inputs for image
                generation. Can be used to tweak the same generation with different prompts. If not provided, a latents
                tensor will be generated by sampling using the supplied random `generator`.
            prompt_embeds (`torch.Tensor`, *optional*):
                Pre-generated text embeddings. Can be used to easily tweak text inputs, *e.g.* prompt weighting. If not
                provided, text embeddings will be generated from `prompt` input argument.
            negative_prompt_embeds (`torch.Tensor`, *optional*):
                Pre-generated negative text embeddings. Can be used to easily tweak text inputs, *e.g.* prompt
                weighting. If not provided, negative_prompt_embeds will be generated from `negative_prompt` input
                argument.
            output_type (`str`, *optional*, defaults to `"pil"`):
                The output format of the generate image. Choose between
                [PIL](https://pillow.readthedocs.io/en/stable/): `PIL.Image.Image` or `np.array`.
            return_dict (`bool`, *optional*, defaults to `True`):
                Whether or not to return a [`~pipelines.qwenimage.QwenImagePipelineOutput`] instead of a plain tuple.
            attention_kwargs (`dict`, *optional*):
                A kwargs dictionary that if specified is passed along to the `AttentionProcessor` as defined under
                `self.processor` in
                [diffusers.models.attention_processor](https://github.com/huggingface/diffusers/blob/main/src/diffusers/models/attention_processor.py).
            callback_on_step_end (`Callable`, *optional*):
                A function that calls at the end of each denoising steps during the inference. The function is called
                with the following arguments: `callback_on_step_end(self: DiffusionPipeline, step: int, timestep: int,
                callback_kwargs: Dict)`. `callback_kwargs` will include a list of all tensors as specified by
                `callback_on_step_end_tensor_inputs`.
            callback_on_step_end_tensor_inputs (`List`, *optional*):
                The list of tensor inputs for the `callback_on_step_end` function. The tensors specified in the list
                will be passed as `callback_kwargs` argument. You will only be able to include variables listed in the
                `._callback_tensor_inputs` attribute of your pipeline class.
            max_sequence_length (`int` defaults to 512): Maximum sequence length to use with the `prompt`.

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
            negative_prompt_embeds, negative_prompt_embeds_mask,_ = self.encode_prompt(
                prompt=negative_prompt,
                prompt_embeds=negative_prompt_embeds,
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


        txt_ids = self.align_text_positions_to_image_grid(prompt_embeds, position_list, None, latents.device, latents.dtype)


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
                        txt_ids=txt_ids,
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



    def encode_prompt_wrong(
        self,
        prompt: Union[str, List[str]],
        device: Optional[torch.device] = None,
        num_images_per_prompt: int = 1,
        prompt_embeds: Optional[torch.Tensor] = None,
        prompt_embeds_mask: Optional[torch.Tensor] = None,
        max_sequence_length: int = 1024,
        text_position: Optional[List[Dict[str, Dict[int, List[int]]]]] = None,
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
        # 统一成列表
        # 统一 prompt 到列表
        prompt = [prompt] if isinstance(prompt, str) else prompt
        batch_size_in = len(prompt) if prompt_embeds is None else prompt_embeds.shape[0]

        # 若已提供 embeddings，则不重编码；位置用全 0，占位并复制
        if prompt_embeds is not None:
            if prompt_embeds_mask is None:
                seq_len0 = prompt_embeds.shape[1]
                prompt_embeds_mask = torch.ones((batch_size_in, seq_len0), dtype=torch.long, device=prompt_embeds.device)
            seq_len0 = min(prompt_embeds.shape[1], max_sequence_length)
            prompt_embeds = prompt_embeds[:, :seq_len0]
            prompt_embeds_mask = prompt_embeds_mask[:, :seq_len0]

            _, seq_len0, _ = prompt_embeds.shape
            prompt_embeds = prompt_embeds.repeat(1, num_images_per_prompt, 1).view(batch_size_in * num_images_per_prompt, seq_len0, -1)
            prompt_embeds_mask = prompt_embeds_mask.repeat(1, num_images_per_prompt, 1).view(batch_size_in * num_images_per_prompt, seq_len0)

            zero_pos = [[0.0, 0.0] for _ in range(seq_len0)]
            postion_lists = [list(zero_pos) for _ in range(batch_size_in * num_images_per_prompt)]
            return prompt_embeds, prompt_embeds_mask, postion_lists

        # 与父类 _get_qwen_prompt_embeds 一致的编码路径
        dtype = self.text_encoder.dtype
        template = self.prompt_template_encode
        drop_idx = self.prompt_template_encode_start_idx
        txt_list = [template.format(e) for e in prompt]

        enc = self.tokenizer(
            txt_list,
            max_length=self.tokenizer_max_length + drop_idx,
            padding=True,
            truncation=True,
            return_tensors="pt",
        ).to(device)

        encoder_hidden_states = self.text_encoder(
            input_ids=enc.input_ids,
            attention_mask=enc.attention_mask,
            output_hidden_states=True,
        )
        hidden_states = encoder_hidden_states.hidden_states[-1]  # [B, L, H]

        # 提取有效 hidden，并丢弃模板前缀 drop_idx
        split_hidden_states = self._extract_masked_hidden(hidden_states, enc.attention_mask)
        split_hidden_states = [e[drop_idx:] for e in split_hidden_states]
        attn_mask_list = [torch.ones(e.size(0), dtype=torch.long, device=e.device) for e in split_hidden_states]

        # 批内对齐到最大长度
        max_seq_len = max([e.size(0) for e in split_hidden_states]) if len(split_hidden_states) > 0 else 0
        prompt_embeds = torch.stack(
            [torch.cat([u, u.new_zeros(max_seq_len - u.size(0), u.size(1))]) for u in split_hidden_states]
        ).to(dtype=dtype, device=device)
        encoder_attention_mask = torch.stack(
            [torch.cat([u, u.new_zeros(max_seq_len - u.size(0))]) for u in attn_mask_list]
        )

        # ---------- 位置对齐：仅消费引号区间内的单字符 ----------
        # 解析引号内容区间（支持 "..." 和 “...”），返回 [(start,end), ...]，基于原始 prompt
        def extract_quote_ranges(orig: str) -> List[Tuple[int, int]]:
            ranges = []
            pattern = re.compile(r'"([^"]*)"|“([^”]*)”')
            for m in pattern.finditer(orig):
                # group(1) 是 "..." 内容，group(2) 是 “...” 内容
                if m.group(1) is not None:
                    start_content = m.start(1)
                    end_content = m.end(1)
                else:
                    start_content = m.start(2)
                    end_content = m.end(2)
                ranges.append((start_content, end_content))
            return ranges

        # 基于引号区间，构建“字符 -> 原始 prompt 中的绝对起始下标队列”
        def build_char_queue(orig: str, ranges: List[Tuple[int, int]]) -> Dict[str, List[int]]:
            q: Dict[str, List[int]] = {}
            for (s, e) in ranges:
                for idx in range(s, e):
                    ch = orig[idx]
                    # 只按单字符消费；复杂组合（多 codepoint）不在此处理
                    if len(ch) == 1:
                        q.setdefault(ch, []).append(idx)
            return q

        # 判断某个原始 prompt 的字符下标是否在任一引号区间内
        def inside_quoted(orig_idx: int, ranges: List[Tuple[int, int]]) -> bool:
            for (s, e) in ranges:
                if s <= orig_idx < e:
                    return True
            return False

        postion_lists_per_batch = []
        for i in range(len(prompt)):
            orig_prompt = prompt[i]
            s_template = txt_list[i]
            sub_text_pos = text_position[i] if (text_position is not None and i < len(text_position)) else None
            txt_find_dict = {}
            if orig_prompt in txt_find_dict:
                find_time = txt_find_dict[orig_prompt] + 1
            else:
                txt_find_dict[orig_prompt] = 1
                find_time = 1

            # 原始 prompt 在模板中的起始位置
            prompt_char_start = s_template.find(orig_prompt)
            if prompt_char_start < 0:
                # 如果没有找到（极少见），回退为 0；这样 inside_quoted 会基本失效，只给 [0,0]
                prompt_char_start = 0
            prompt_char_end = prompt_char_start + len(orig_prompt)

            # 引号区间与字符队列（仅限原始 prompt 内）
            quote_ranges = extract_quote_ranges(orig_prompt)
            char_queue = build_char_queue(orig_prompt, quote_ranges)

            # 有效 token（attention=1），丢弃模板前缀
            attn_mask_i = enc.attention_mask[i]          # [L]
            input_ids_i = enc.input_ids[i]               # [L]
            valid_ids = input_ids_i[attn_mask_i.bool()]  # 只保留有效 token
            valid_ids = valid_ids[drop_idx:]             # 跳过模板前缀

            pos_list = []
            cursor_tmpl = prompt_char_start  # 在模板字符串上的游标，从 prompt 开始

            for tid in valid_ids.tolist():
                # 解码单个 token 到字符串；不做可能改变字符数量的清理
                try:
                    tok_text = self.tokenizer.decode([tid], skip_special_tokens=True)
                except Exception:
                    tok_text = ""

                if tok_text == "":
                    pos_list.append([0.0, 0.0])
                    continue

                # 在模板字符串中，从游标位置开始寻找该 token 的下一次出现
                start_idx = s_template.find(tok_text, cursor_tmpl)
                if start_idx == -1:
                    # 找不到则不前进游标，位置置零
                    pos_list.append([0.0, 0.0])
                    continue

                # 映射到原始 prompt 的相对下标
                orig_idx = start_idx - prompt_char_start

                # 仅在“位于原始 prompt 区间内且位于某个引号区间内”时才消费队列
                if (prompt_char_start <= start_idx < prompt_char_end) and inside_quoted(orig_idx, quote_ranges):
                    # 仅对单字符赋坐标
                    if len(tok_text) == 1 and tok_text in sub_text_pos and len(sub_text_pos[tok_text]) > 0:
                        idx_abs = self.find_nth_occurrence(orig_prompt, tok_text, find_time)
                        if (sub_text_pos is not None) and (tok_text in sub_text_pos) and (idx_abs in sub_text_pos[tok_text]):
                            pos_list.append(sub_text_pos[tok_text][idx_abs])
                        else:
                            pos_list.append([0.0, 0.0])
                    else:
                        pos_list.append([0.0, 0.0])
                else:
                    pos_list.append([0.0, 0.0])

                # 推进模板游标到该 token 之后，确保逐个顺序匹配
                cursor_tmpl = start_idx + len(tok_text)

            # 长度对齐到该样本的实际 embedding 长度（drop_idx 后）
            target_len = split_hidden_states[i].size(0)
            if len(pos_list) < target_len:
                pos_list += [[0.0, 0.0]] * (target_len - len(pos_list))
            elif len(pos_list) > target_len:
                pos_list = pos_list[:target_len]

            postion_lists_per_batch.append(pos_list)

        # pad 到批内最大长度
        padded_postion_lists = []
        for i in range(len(prompt)):
            cur = postion_lists_per_batch[i]
            if len(cur) < max_seq_len:
                cur = cur + [[0.0, 0.0]] * (max_seq_len - len(cur))
            elif len(cur) > max_seq_len:
                cur = cur[:max_seq_len]
            padded_postion_lists.append(cur)

        # 统一截断到 max_sequence_length
        seq_len = min(max_seq_len, max_sequence_length)
        prompt_embeds = prompt_embeds[:, :seq_len]
        encoder_attention_mask = encoder_attention_mask[:, :seq_len]
        truncated_postion_lists = [pos[:seq_len] for pos in padded_postion_lists]

        # 按 num_images_per_prompt 展开（embeds/mask/positions 同步复制）
        _, seq_len, _ = prompt_embeds.shape
        prompt_embeds = prompt_embeds.repeat(1, num_images_per_prompt, 1).view(len(prompt) * num_images_per_prompt, seq_len, -1)
        encoder_attention_mask = encoder_attention_mask.repeat(1, num_images_per_prompt, 1).view(len(prompt) * num_images_per_prompt, seq_len)

        postion_lists = []
        for i in range(len(prompt)):
            for _rep in range(num_images_per_prompt):
                postion_lists.append(list(truncated_postion_lists[i]))

        return prompt_embeds, encoder_attention_mask, postion_lists
