import contextlib
import logging
import os
import re
from types import MethodType
from typing import Any, Callable, Dict, List, Optional, Union

import accelerate
import diffusers.pipelines
import torch
from accelerate.state import AcceleratorState
from detectron2.utils.file_io import PathManager
from detectron2.utils.logger import log_first_n
from diffusers.models import ModelMixin, UNet2DConditionModel
from safetensors.torch import load_file as load_sft
from torch import nn

# from torch_linear_assignment import assignment_to_indices, batch_linear_assignment
from transformers import CLIPImageProcessor, PretrainedConfig
from transformers.utils import ContextManagers
from detectron2.utils.file_io import PathManager

torch_ver = [int(x) for x in torch.__version__.split(".")[:2]]

logger = logging.getLogger(__name__)

# local PathManager

def disable_grad(
    model: nn.Module,
    filter_func: Optional[Callable[[str], bool]] = None,
    to_eval_mode: bool = True,
) -> nn.Module:
    """
    禁止模型参数的梯度计算。

    Args:
        model: 需要禁止梯度计算的PyTorch模型。
        filter_func: 可选的函数，用于决定哪些参数的梯度计算应该被禁止。该函数接受参数名字符串，返回一个布尔值。
        to_eval_mode: 是否将模型设置为评估模式。默认为True。

    Returns:
        返回经过处理的模型，其中指定参数的梯度计算被禁止，并且根据需要将模型设置为评估模式。
    """
    assert isinstance(model, nn.Module)
    if filter_func is not None:
        for name, param in model.named_parameters():
            if filter_func(name):
                log_first_n(logging.INFO, f"Disable grad of parameter: {name}", n=10)
                param.requires_grad_(False)
    else:
        for name, param in model.named_parameters():
            log_first_n(logging.INFO, f"Disable grad of parameter: {name}", n=10)
            param.requires_grad_(False)

    if to_eval_mode:
        model.eval()

    return model


def build_text_encoder(
    model_name_or_path: str,
    subfolder="",
    revision: Optional[str] = None,
    torch_dtype=None,
):
    text_encoder_config = PretrainedConfig.from_pretrained(model_name_or_path, subfolder=subfolder, revision=revision)
    class_name = text_encoder_config.architectures[0]

    if class_name == "CLIPTextModel":
        from transformers import CLIPTextModel

        model_class = CLIPTextModel
    elif class_name == "CLIPTextModelWithProjection":
        from transformers import CLIPTextModelWithProjection

        model_class = CLIPTextModelWithProjection
    elif class_name == "Qwen2ForCausalLM":
        from transformers import Qwen2ForCausalLM

        model_class = Qwen2ForCausalLM
    elif class_name == "ChatGLMTokenizer":
        from diffusers import KolorsPipeline

        KolorsPipeline.from_pretrained

    else:
        raise ValueError(f"{class_name} is not supported.")

    model = model_class.from_pretrained(
        model_name_or_path,
        subfolder=subfolder,
        revision=revision,
        torch_dtype=torch_dtype,
    )

    return model


def is_frozon(model: nn.Module):
    if any([param.requires_grad for param in model.parameters()]):
        return False
    return True


def get_frozen_module_state_names(model: nn.Module):
    """
    获取冻结模块的状态名称列表。

    遍历给定的模型，收集所有冻结模块的状态名称。状态名称以字符串列表的形式返回，
    名称格式为模块路径加状态名称。

    Args:
        model (nn.Module): 被检查的PyTorch模型。

    Returns:
        list: 包含所有冻结模块状态名称的列表。
    """
    # 初始化用于存储状态名称的列表
    names = []

    def _f(x: nn.Module, prefix=""):
        if is_frozon(x):
            if prefix == "":
                state_names = list(x.state_dict().keys())
            else:
                state_names = [f"{prefix}.{name}" for name in x.state_dict().keys()]
            names.extend(state_names)
            return

        for name, child in x.named_children():
            _f(child, prefix + "." + name if prefix != "" else name)

    _f(model)
    return names


def enable_gradient_checkpointing(model: ModelMixin):
    """
    开启模型的梯度检查点功能。

    该功能用于在计算梯度时减少内存使用，通过分段计算梯度并存储中间结果，
    而不是一次性存储整个计算图的梯度。这对于处理大型模型或在资源有限的
    环境中训练模型特别有用。

    Args:
        model: ModelMixin类型的实例，表示要启用梯度检查点功能的模型。

    Returns:
        启用了梯度检查点功能的模型实例。
    """
    # 调用模型的enable_gradient_checkpointing方法来启用梯度检查点功能
    model.enable_gradient_checkpointing()
    return model


def enable_attention_slicing(pipe: diffusers.DiffusionPipeline):
    pipe.enable_attention_slicing()
    return pipe


def trainable_to(model: nn.Module, recursive: bool = False):
    """
    如果一个module的param全部都是require_grad为false，此时将其mode设置为train没有意义 (除非它是diffusers的ModelMixin且设置
        了gradient checkpointing)。
    因此我们将这些无异议的module仍保留为eval mode.
    """
    if not (isinstance(model, ModelMixin) and model.is_gradient_checkpointing) and all(
        [param.requires_grad is False for param in model.parameters()]
    ):
        return

    model.training = True
    for name, child in model.named_children():
        if not (isinstance(child, ModelMixin) and child.is_gradient_checkpointing) and all(
            [param.requires_grad is False for param in child.parameters()]
        ):
            child.eval()
            logger.debug("module: {} keep eval mode.".format(name))
        else:
            child.train()
            if recursive:
                trainable_to(child, recursive)


def deepspeed_zero_init_disabled_context_manager():
    """
    returns either a context list that includes one that will disable zero.Init or an empty context list
    """
    deepspeed_plugin = AcceleratorState().deepspeed_plugin if accelerate.state.is_initialized() else None
    if deepspeed_plugin is None:
        return []

    return [deepspeed_plugin.zero3_init_context_manager(enable=False)]


def disable_deepspeed(
    func,
    *args,
    **kwargs,
):
    with ContextManagers(deepspeed_zero_init_disabled_context_manager()):
        return func(*args, **kwargs)


def set_attr(obj: Any, **kwargs):
    for k, v in kwargs.items():
        setattr(obj, k, v)
    return obj


class CLipImageProcessorWrapper:
    """
    a simple wrapper that makes ClipImageProcessor looks like a transform.
    """

    def __init__(self, processor: CLIPImageProcessor):
        self.clip_image_processor = processor

    def __call__(self, image):
        return self.clip_image_processor(images=image, return_tensors="pt").pixel_values[0]


class ModuleHolder(nn.Module):
    def __init__(self, modules):
        super().__init__()
        self.modules = nn.ModuleList(modules)


def enable_cross_attention_grad(model: nn.Module, kv_only=False, enable_norm: bool = True):
    if kv_only:
        cross_attn_pattern = re.compile("transformer_blocks.*.attn2.to_[kv]")
    else:
        cross_attn_pattern = re.compile("transformer_blocks.*.attn2.")
    for name, m in model.named_modules():
        if cross_attn_pattern.search(name):
            logger.info("enable gradient of cross-attention: {}".format(name))
            m.requires_grad_(True)

    if enable_norm:
        norm_pattern = re.compile("transformer_blocks.*.norm2")
        for name, m in model.named_modules():
            if isinstance(m, nn.LayerNorm) and norm_pattern.search(name):
                logger.info("enable gradient of layer norm of cross-attention: {}".format(name))
                m.requires_grad_(True)

    return model


def enable_gradient(model: nn.Module, pattern: Union[str, List[str]] = None):
    if pattern is None:
        logger.info("Enable gradient of model: {}".format(model))
        for p in model.parameters():
            p.requires_grad_(True)
        return model

    if isinstance(pattern, str):
        patterns = [pattern]
    else:
        patterns = pattern

    cnt = 0
    patterns = [re.compile(p) for p in patterns]
    for name, m in model.named_modules():
        for p in patterns:
            if p.match(name):
                logger.info("enable gradient of {}".format(name))
                m.requires_grad_(True)
                cnt += 1
                break

    logger.info("enable gradient of {} modules.".format(cnt))

    return model


@contextlib.contextmanager
def ori_forward(model: nn.Module):
    """
    a context manager that allows us to temporarily use the original forward function of a model.
    """
    assert isinstance(model, nn.Module)
    wrapped_forward = forward = getattr(model, "forward")
    original_forward = model.__dict__.get("_original_forward", None)
    if original_forward is not None:
        while hasattr(forward, "__wrapped__"):
            forward = forward.__wrapped__
            if forward == original_forward:
                break
        model.forward = MethodType(forward, model)

    yield model
    model.forward = wrapped_forward


def load_state_dict_skip_shape_mismatch(model: nn.Module, state_dict: dict):
    m_dict = model.state_dict()
    assert set(state_dict.keys()) == set(m_dict.keys())

    for k in list(model.state_dict().keys()):
        if state_dict[k].shape != m_dict[k].shape:
            logger.info(
                "Shape of {} mismatches: {} vs {}, skip this state.".format(k, state_dict[k].shape, m_dict[k].shape)
            )

    model.load_state_dict(state_dict, strict=False)
    return model


def load_torch_ckpt(model: nn.Module, ckpt_path: str, strict=True, assign=False, remove_keys=None, key_map=None):
    logger.info("Loading torch checkpoint from {}.".format(ckpt_path))
    if ckpt_path.startswith("remote://"):
        with PathManager.open(ckpt_path, "rb") as f:
            weights = torch.load(f, map_location="cpu")
    else:
        weights = torch.load(ckpt_path, map_location="cpu")
    if remove_keys is not None:
        for k in list(weights.keys()):
            if k in remove_keys:
                logger.info(f"Remove {k} from checkpoint.")
                weights.pop(k)

    if key_map is not None:
        key_sources, key_targets = key_map
        weights = weight_map(weights, key_sources, key_targets)

    if torch_ver >= [2, 1]:
        missing_keys, unexpected_keys = model.load_state_dict(weights, strict=strict, assign=assign)
    else:
        logger.info("torch version is lower than 2.1, cannot pass parameter `assign` to nn.Module.load_state_dict.")
        missing_keys, unexpected_keys = model.load_state_dict(weights, strict=strict)
    logger.info(
        "When loading safetensors from: {}, get missing keys: {} and unexpected_keys: {}".format(
            ckpt_path, missing_keys, unexpected_keys
        )
    )
    return model


def load_state_dict(ckpt_path: str) -> Dict[str, Any]:
    assert ckpt_path.endswith(".safetensors") or ckpt_path.endswith(".pth")
    if ckpt_path.endswith(".pth"):
        if ckpt_path.startswith("remote://"):
            with PathManager.open(ckpt_path, "rb") as f:
                state_dict = torch.load(f, map_location="cpu")
        else:
            state_dict = torch.load(ckpt_path, map_location="cpu")
    else:
        if ckpt_path.startswith("remote://"):
            f: OSSFile = PathManager.open(ckpt_path, "rb")
            f.open()
            state_dict = load_sft(f.local_path, device="cpu")
            f.close()
        else:
            state_dict = load_sft(ckpt_path, device="cpu")

    return state_dict


def load_from_safetensors(
    model: nn.Module,
    sft_path: str,
    strict=True,
    assign=False,
    key_map=None,
):
    logger.info("Loading safetensors from: {}".format(sft_path))
    if sft_path.startswith("remote://"):
        f: OSSFile = PathManager.open(sft_path, "rb")
        f.open()
        state_dict = load_sft(f.local_path, device="cpu")
        f.close()
    else:
        state_dict = load_sft(sft_path, device="cpu")
    if key_map is not None:
        key_sources, key_targets = key_map
        state_dict = weight_map(state_dict, key_sources, key_targets)

    if strict:
        if torch_ver >= [2, 1]:
            model.load_state_dict(state_dict, strict=strict, assign=assign)
        else:
            logger.info("torch version is lower than 2.1, cannot pass parameter `assign` to nn.Module.load_state_dict.")
            model.load_state_dict(state_dict, strict=strict)
    else:
        if torch_ver >= [2, 1]:
            missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=strict, assign=assign)
        else:
            missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=strict)
        logger.info(
            "When loading safetensors from: {}, get missing keys: {} and unexpected_keys: {}".format(
                sft_path, missing_keys, unexpected_keys
            )
        )
    return model


def quant_to_fp8(model: nn.Module):
    from optimum.quanto import freeze, qfloat8, quantize

    quantize(model, weights=qfloat8)
    freeze(model)
    return model


def get_sub_model(model, name):
    return getattr(model, name)


def weight_map(state_dict, sources, targets):
    assert len(sources) == len(targets)
    new_sd = {}
    for k, v in state_dict.items():
        mapped = False
        for src, tgt in zip(sources, targets):
            if k.startswith(src):
                new_k = k.replace(src, tgt)
                logger.info("map {} to {}.".format(k, new_k))
                new_sd[new_k] = v
                mapped = True
                break

        if not mapped:
            new_sd[k] = v

    return new_sd


def filter_param_prefix(prefix=[], inverse=False):
    if isinstance(prefix, str):
        prefix = [prefix]

    if inverse:

        def _filter(p_name: str):
            return all([not p_name.startswith(p) for p in prefix])

    else:

        def _filter(p_name: str):
            return any([p_name.startswith(p) for p in prefix])

    return _filter


def load_ckpt(model, ckpt_path, *args, **kwargs):
    assert ckpt_path.endswith(".safetensors") or ckpt_path.endswith(
        ".pth"
    ), "suffix of ckpt file: {} should be a `pth` or `saftetensors`".format(ckpt_path)
    if ckpt_path.endswith(".safetensors"):
        return load_from_safetensors(model, ckpt_path, *args, **kwargs)
    else:
        return load_torch_ckpt(model, ckpt_path, *args, **kwargs)


def add_unet_first_conv_extra_channels(unet: UNet2DConditionModel, freeze_channels: int):
    from spag_dit.models.layers import ChannelFreezeConv

    unet.conv_in = ChannelFreezeConv.from_conv1(unet.conv_in, freeze_channels)
    return unet


def sinkhorn_optimal_transport(X, Y, epsilon=0.1, max_iter=100):
    """
    使用纯 PyTorch 实现 Sinkhorn-Knopp 算法计算最优传输（近似解）。

    参数:
    X: torch.Tensor, 形状为 (n, d)，表示 n 个 d 维向量
    Y: torch.Tensor, 形状为 (m, d)，表示 m 个 d 维向量
    epsilon: 正则化参数，控制近似精度
    max_iter: 最大迭代次数

    返回:
    transport_plan: 运输计划矩阵，形状为 (n, m)
    """
    # 计算成本矩阵
    cost_matrix = torch.cdist(X, Y, p=2)  # 使用 L2 距离作为成本
    K = torch.exp(-cost_matrix / epsilon)  # 计算核矩阵

    # 初始化运输计划
    n, m = K.shape
    a = torch.ones(n, dtype=torch.float32, device=K.device) / n
    b = torch.ones(m, dtype=torch.float32, device=K.device) / m

    u = torch.ones_like(a)
    v = torch.ones_like(b)

    # 迭代更新
    for _ in range(max_iter):
        u = a / (K @ v)
        v = b / (K.t() @ u)

    # 计算最终运输计划
    transport_plan = torch.diag(u) @ K @ torch.diag(v)
    return transport_plan


def compute_ot_pairings(latents, noise, epsilon=0.1, max_iter=100):
    """
    使用 Sinkhorn 最优传输计算潜在空间向量和噪声向量之间的匹配关系，
    并根据匹配结果重新排列噪声向量。

    参数:
    latents: torch.Tensor, 形状为 (n, d)，表示潜在空间中的向量
    noise: torch.Tensor, 形状为 (n, d)，表示噪声向量
    epsilon: 正则化参数，控制近似精度
    max_iter: 最大迭代次数

    返回:
    transport_plan: 运输计划矩阵，形状为 (n, n)
    reordered_noise: 重新排列后的噪声向量，形状为 (n, d)
    """
    # 展平输入张量为 (n, -1)
    latents_flat = latents.reshape(latents.size(0), -1).cuda()  # 潜在空间向量展平
    noise_flat = noise.reshape(noise.size(0), -1).cuda()  # 噪声向量展平

    # 调用 Sinkhorn 最优传输函数
    transport_plan = sinkhorn_optimal_transport(latents_flat, noise_flat, epsilon, max_iter)

    # 根据运输计划重新排列噪声向量
    _, indices = torch.max(transport_plan, dim=1)
    reordered_noise = noise[indices]

    return transport_plan, reordered_noise
