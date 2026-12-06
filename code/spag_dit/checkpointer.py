import logging
import os
from typing import IO, Optional, cast

import accelerate
import torch
from accelerate import Accelerator
from detectron2.utils.file_io import PathManager
from detectron2.checkpoint import DetectionCheckpointer

import spag_dit.comm as comm
from spag_dit.hooks import EMAHook
from spag_dit.misc import TimeoutError, timeout
from spag_dit.models.base_training_model import BaseTrainingModel
from spag_dit.models.utils import get_frozen_module_state_names

logger = logging.getLogger(__name__)


def remove_frozen_weights(models, weights, output_dir):
    for i, (model, weight) in enumerate(zip(models, weights)):
        frozen_params = get_frozen_module_state_names(model)
        frozen_params_to_remove = [p for p in frozen_params if p in weight]
        logger.info(
            "[Remove frozen weights]: {}-th model has {} states and {} frozen states and {} valid frozen states.".format(
                i,
                len(weight),
                len(frozen_params),
                len(frozen_params_to_remove),
            )
        )
        for p in frozen_params_to_remove:
            weight.pop(p)


@timeout
def _save_accelerator_state(accelerator: Accelerator, save_dir: str):
    try:
        accelerator.save_state(save_dir)
        return True
    except Exception as e:
        logger.info("Exception happen in saving accelerator state.")
        return False


class SpaGDiTCheckpointer(DetectionCheckpointer):
    """
    AIGC一般通过accelerator进行分布式训练。此时detectron2自带的comm会失效。需要使用spag_dit里的与accelerator兼容的comm。
    """

    def __init__(
        self,
        model,
        accelerator: Accelerator,
        save_dir="",
        not_save_frozen_state=False,
        ema_hook: Optional[EMAHook] = None,
        *,
        save_to_disk=None,
        save_hooks=None,
        load_hooks=None,
        skip_accelerator_save_state=False,
        max_to_keep=None,
        trusted_local_resume=False,
        **checkpointables,
    ):
        # assert isinstance(accelerator.unwrap_model(model), BaseTrainingModel)
        # assert isinstance(accelerator.unwrap_model(model), BaseTrainingModel)
        # is_main_process_or_deep_speed = comm.is_main_process() or accelerator.distributed_type == "DEEPSPEED"
        # 在高版本的accelerate里，如果save_state时只在主进程save则会有读取时报错。
        # 故此处改为各进程都save,但为避免各进程同时写模型文件导致的报错，此处会要求在非deepspeed的情况下下save_one_each_node为False
        if accelerator.distributed_type != "DEEPSPEED":
            logger.info("accelerator version={}".format(accelerate.__version__))
            logger.info("accelerator.project_configuration={}".format(accelerator.project_configuration))
            assert accelerator.project_configuration.save_on_each_node is False

        is_main_process_or_deep_speed = True
        self.ema_hook = ema_hook
        self.trusted_local_resume = trusted_local_resume

        super(DetectionCheckpointer, self).__init__(
            model,
            save_dir,
            save_to_disk=(is_main_process_or_deep_speed if save_to_disk is None else save_to_disk),
            **checkpointables,
        )
        if accelerator.distributed_type == "DEEPSPEED":
            logger.info("All processes will save checkpoint due to DeepSpeed training.")

        if not_save_frozen_state:
            if accelerator.distributed_type == "DEEPSPEED":
                logger.warning(
                    "[SpaGDiTCheckpointer]: `not_save_frozen_state` does not take effect due to DeepSpeed training."
                )
            else:
                logger.info("[SpaGDiTCheckpointer]: Frozen model states will not be saved.")
                # 在训SDXL时，经常会freeze一些 module，如训controlnet时会freeze unet。
                # 我们选择不保存这些frozen module的weight来节省存储。
                accelerator.register_save_state_pre_hook(remove_frozen_weights)

        self.accelerator = accelerator
        self.not_save_frozen_state = not_save_frozen_state
        # 是否跳过 accelerator.save_state（DeepSpeed 全量 state，体积非常大、写入易失败）。
        # 跳过后将只保存我们关心的轻量 torch_models/dit.pth 等。
        self.skip_accelerator_save_state = skip_accelerator_save_state
        # 保留最近多少个 checkpoint 目录（None 表示不清理）。
        self.max_to_keep = max_to_keep

        # for k, v in checkpointables.items():
        #     logger.info("Register {} to accelerator.".format(k))
        #     self.accelerator.register_for_checkpointing(v)

        self.save_hooks = save_hooks
        self.load_hooks = load_hooks

        self.save_hooks = save_hooks
        self.load_hooks = load_hooks

        self.path_manager = PathManager
        self._parsed_url_during_load = None

    def save(self, name: str, **kwargs) -> None:
        """
        在训SDXL时，经常会freeze一些 module，如训controlnet时会freeze unet。
        因而我们选择不保存这些frozen module的weight来节省存储空间。

        此处重载基类的save方法, 增加一条逻辑：在保存的state dict里去除来自frozen module的state。
        Args:
            name (str): name of the file.
            kwargs (dict): extra arbitrary data to save.
        """
        if not self.save_dir or not self.save_to_disk:
            return
        basename = name
        save_file = os.path.join(self.save_dir, basename)
        save_dir = os.path.join(self.save_dir, basename)
        assert os.path.basename(save_file) == basename, basename

        if comm.is_main_process():
            # 高版本的accelerate会在各进程save的时候都去mkdir。但在多机的MDL训练时，这样可能会报错（估计是OSS缓存的锅）。
            # 为此，我们这里在主进程里提前mkdir好，以免报错。
            os.makedirs(save_dir, exist_ok=True)
        self.accelerator.wait_for_everyone()

        if self.skip_accelerator_save_state:
            # 注意：跳过后无法 resume DeepSpeed 训练状态，仅保留可推理的 dit.pth。
            logger.info(
                "Skip accelerator.save_state to {} due to skip_accelerator_save_state=True.".format(save_file)
            )
        else:
            logger.info("Saving accelerator state to {}".format(save_file))
            for i in range(2):
                try:
                    self.accelerator.save_state(save_dir)
                    break
                except TimeoutError:
                    logger.info("TimeoutError happen in saving accelerator state.")
                    if i == 1:
                        logger.info("Skip the saving.")
                    continue

            logger.info("Accelerator state saving done.")
        if comm.is_main_process():
            self.tag_last_checkpoint(basename)
            model = self.accelerator.unwrap_model(self.model)
            if self.ema_hook is not None:
                ema_model_path = os.path.join(self.save_dir, f"{basename}_ema_models")
                os.makedirs(ema_model_path, exist_ok=True)
                logger.info("Dump EMA models to: {}".format(ema_model_path))
                self.ema_hook.dump_to(ema_model_path)

            if isinstance(self.model, BaseTrainingModel):
                assert isinstance(model, BaseTrainingModel)

                hf_model_dir = os.path.join(self.save_dir, f"{basename}_hf_models")
                model.dump_in_hf_format(hf_model_dir)

                torch_model_dir = os.path.join(self.save_dir, f"{basename}_torch_models")
                model.dump_in_torch_format(torch_model_dir)
            else:
                torch_save_path = os.path.join(self.save_dir, f"{basename}.pth")
                logger.info(f"Saving non-aigc model to {torch_save_path}")
                torch.save(model.state_dict(), torch_save_path)

        self.accelerator.wait_for_everyone()
        for save_hook in self.save_hooks:
            save_hook(save_dir, self.accelerator.unwrap_model(self.model))

        # 跳过 accelerator.save_state 时，配套的 other_checkpointables 单独保存也无意义
        # （resume 时既然不能恢复 deepspeed state，trainer/lr_scheduler 等也只能重新初始化）。
        if len(self.checkpointables) > 0 and not self.skip_accelerator_save_state:
            data = {}
            for key, obj in self.checkpointables.items():
                logger.info(f"Add {key} to checkpointable dict.")
                data[key] = obj.state_dict()
            data.update(kwargs)
            rank = comm.get_rank()
            save_file = os.path.join(save_dir, f"other_checkpointables_rank{rank}.pth")
            logger.info(f"Saving other checkpointables to {save_file}")
            with PathManager.open(save_file, "wb") as f:
                torch.save(data, cast(IO[bytes], f))

        self.accelerator.wait_for_everyone()

    def load(self, path, *args, **kwargs) -> None:
        if not path:
            # no checkpoint provided
            logger.info("No checkpoint found.")
            return
        logger.info("[SpaGDiTCheckpointer] Loading from {} ...".format(path))

        load_kwargs = None
        if self.trusted_local_resume:
            output_root = os.path.realpath(self.save_dir)
            checkpoint_path = os.path.realpath(path)
            if os.path.commonpath([output_root, checkpoint_path]) != output_root:
                raise ValueError("Trusted full-state resume must stay within this run's output directory")
            # Only for explicitly trusted, locally produced optimizer/scheduler state.
            load_kwargs = {"weights_only": False}
        state_load_options = {"load_kwargs": load_kwargs} if load_kwargs is not None else {}
        if self.accelerator.distributed_type == "DEEPSPEED":
            self.accelerator.load_state(path, **state_load_options)
        else:
            self.accelerator.load_state(path, strict=not self.not_save_frozen_state, **state_load_options)

        if len(self.checkpointables) > 0:
            rank = comm.get_rank()
            checkpointables = torch.load(os.path.join(path, f"other_checkpointables_rank{rank}.pth"))
            for key in self.checkpointables:
                if key in checkpointables:
                    self.logger.info("Loading {} from {} ...".format(key, path))
                    obj = self.checkpointables[key]
                    obj.load_state_dict(checkpointables.pop(key))
                    ## NOTE resume 恢复指定学习率
                    obj.optimizer.param_groups[0]['lr'] = obj.optimizer.param_groups[0]['initial_lr']
        model = self.accelerator.unwrap_model(self.model)
        for load_hook in self.load_hooks:
            load_hook(path, model)
