import logging
import os.path
import warnings
from typing import Dict, List, Optional, Tuple

import torch
from accelerate.utils.other import extract_model_from_parallel
from detectron2.utils.logger import log_first_n
from diffusers import ModelMixin
from torch import nn

from spag_dit.comm import is_main_process
from spag_dit.models.utils import is_frozon, trainable_to

logger = logging.getLogger(__name__)


def _all_modules_wo_distributed_wrapper(model: nn.Module) -> Dict[str, nn.Module]:
    """

    获取所有的named modules，并且去除这些module的distributed wrapper， 如DPP，使得每个module的name是正确的。
    否则这些wrapper会使得name中多套一层.model。
    """
    all_modules = {}

    def _iter(x: nn.Module, pre_fix: str = ""):
        for name, child in x.named_children():
            child = extract_model_from_parallel(child)
            full_child_name = f"{pre_fix}.{name}" if pre_fix else name
            all_modules[full_child_name] = child
            _iter(child, full_child_name)

    _iter(model)

    return all_modules


class BaseTrainingModel(nn.Module):
    def __init__(
        self,
        *,
        modules_dump_in_hf: Optional[List[str]] = None,
        modules_dump_in_torch: Optional[List[str]] = None,
        keep_trainable_params_fp32: bool = False,
        keep_fp32_modules: Optional[List[str]] = None,
    ):
        super().__init__()
        self.modules_dump_in_hf = set() if modules_dump_in_hf is None else set(modules_dump_in_hf)
        self.modules_dump_in_torch = set() if modules_dump_in_torch is None else set(modules_dump_in_torch)

        self.keep_trainable_params_fp32 = keep_trainable_params_fp32
        self.keep_fp32_modules = [] if keep_fp32_modules is None else keep_fp32_modules

    def train(self, mode: bool = True):
        """
        仅将trainable的子模块转成train mode。其余的保持原有mode（通常为eval）。
        """
        if mode is True:
            trainable_to(self)
        else:
            super().train(mode)

    def modules_to_prepare(self) -> List[Tuple[str, nn.Module]]:
        """
        挑选trainable的sub module拿去给accelerator prepare. trainable的判断标准是只要有一个parameter的requires_grad为True，就算
        这个module是trainable的。
        Returns:
            a list of tuple (module_name, sub-module).
        """
        logger.info("Select trainable module to the module list to prepare.")
        trainable_children = []
        for name, child in self.named_children():
            if not is_frozon(child):
                logger.debug(f"add trainable module {name} to the module list to prepare.")
                trainable_children.append((name, child))

        return trainable_children

    def set_prepared_modules(self, modules: List[Tuple[str, nn.Module]]):
        for name, module in modules:
            self.add_module(name, module)

    def dump_in_hf_format(self, dump_dir: str):
        if len(self.modules_dump_in_hf) > 0:
            os.makedirs(dump_dir, exist_ok=True)
            named_modules = _all_modules_wo_distributed_wrapper(self)
            for name, module in named_modules.items():

                if name in self.modules_dump_in_hf:
                    module = extract_model_from_parallel(module)
                    assert isinstance(
                        module, ModelMixin
                    ), f"Module {name} should be a ModelMixin to dump in HuggingFace format."
                    dump_path = os.path.join(dump_dir, name)
                    logger.info(f"Dump module: {name} in HuggingFace format to {dump_path}")
                    module.save_pretrained(dump_path, max_shard_size="100GB")

    def dump_in_torch_format(self, dump_dir: str):
        if len(self.modules_dump_in_torch) > 0:
            os.makedirs(dump_dir, exist_ok=True)
            named_modules = _all_modules_wo_distributed_wrapper(self)
            for name, module in named_modules.items():
                if name in self.modules_dump_in_torch:
                    module = extract_model_from_parallel(module)
                    dump_path = os.path.join(dump_dir, f"{name}.pth")
                    logger.info(f"Dump state dict of torch module: {name} to {dump_path}")
                    torch.save(module.state_dict(), dump_path)

    def to(self, *args, **kwargs):
        device, dtype, non_blocking, convert_to_format = torch._C._nn._parse_to(*args, **kwargs)
        if dtype is not None:
            if not (dtype.is_floating_point or dtype.is_complex):
                raise TypeError(
                    "nn.Module.to only accepts floating point or complex "
                    "dtypes, but got desired dtype={}".format(dtype)
                )
            if dtype.is_complex:
                warnings.warn(
                    "Complex modules are a new feature under active development whose design may change, "
                    "and some modules might not work as expected when using complex tensors as parameters or buffers. "
                    "Please file an issue at https://github.com/pytorch/pytorch/issues/new?template=bug-report.yml "
                    "if a complex module does not work as expected."
                )
        else:
            return super().to(*args, **kwargs)

        if self.keep_trainable_params_fp32:
            logger.info("Keep all trainable params in fp32.")

        def convert(t):
            _dtype = dtype if t.is_floating_point() or t.is_complex() else None
            if (
                self.keep_trainable_params_fp32
                and _dtype is not None
                and hasattr(t, "requires_grad")
                and t.requires_grad
            ):
                if is_main_process():
                    log_first_n(logging.INFO, "Keep trainable param fp32.", n=10, name=__name__)
                _dtype = torch.float32

            if convert_to_format is not None and t.dim() in (4, 5):
                return t.to(
                    device,
                    _dtype,
                    non_blocking,
                    memory_format=convert_to_format,
                )
            return t.to(
                device,
                _dtype,
                non_blocking,
            )

        def convert_device(t):
            if convert_to_format is not None and t.dim() in (4, 5):
                return t.to(
                    device,
                    None,
                    non_blocking,
                    memory_format=convert_to_format,
                )
            return t.to(
                device,
                None,
                non_blocking,
            )

        if len(self.keep_fp32_modules) > 0:
            for name, child in self.named_children():
                if name in self.keep_fp32_modules:
                    logger.info(f"User-specific module: {name} keep original dtype.")
                    child._apply(convert_device)
                elif hasattr(child, "dtype") and child.dtype == torch.bfloat16:
                    logger.info(f"Module: {name} keep bf16.")
                    child._apply(convert_device)
                else:
                    child._apply(convert)
        else:
            self._apply(convert)
        return self
