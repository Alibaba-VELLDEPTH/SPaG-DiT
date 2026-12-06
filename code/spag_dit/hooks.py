import logging
import os.path
import shutil
from typing import Any, Optional

import torch
from accelerate import Accelerator
from detectron2.engine.hooks import EvalHook as _EvalHook
from detectron2.engine.hooks import HookBase, PeriodicCheckpointer
from diffusers import ModelMixin
from diffusers.training_utils import EMAModel

from spag_dit.models.base_training_model import BaseTrainingModel

logger = logging.getLogger(__name__)


class AcceleratorPeriodicCheckpointer(PeriodicCheckpointer):
    """
    基于detectron2的PeriodicCheckpointer，在save checkpoint的前后增加了accelerator的wait_for_everyone.
    """

    def __init__(
        self,
        checkpointer,
        period: int,
        accelerator: Accelerator,
        max_iter: Optional[int] = None,
        max_to_keep: Optional[int] = None,
        file_prefix: str = "checkpoint",
    ) -> None:
        super().__init__(checkpointer, period, max_iter, max_to_keep, file_prefix)
        self.accelerator = accelerator

    def step(self, iteration: int, **kwargs: Any) -> None:
        """
        重载了基类的step方法，新增了两条逻辑：
        （1）在首尾加入了accelerate.wait_for_everyone。
        （2）当设置了max_to_keep时，将删除ckpt文件改为删除ckpt dir。
        Perform the appropriate action at the given iteration.

        Args:
            iteration (int): the current iteration, ranged in [0, max_iter-1].
            kwargs (Any): extra data to save, same as in
                :meth:`Checkpointer.save`.
        """

        iteration = int(iteration)
        additional_state = {"iteration": iteration}
        additional_state.update(kwargs)

        if (iteration + 1) % self.period == 0:
            self.accelerator.wait_for_everyone()
            self.checkpointer.save("{}_{:07d}".format(self.file_prefix, iteration), **additional_state)

            if self.max_to_keep is not None:
                self.recent_checkpoints.append(self.checkpointer.get_checkpoint_file())
                if len(self.recent_checkpoints) > self.max_to_keep:
                    ckpt_to_delete = self.recent_checkpoints.pop(0)
                    # 仅在主进程删除旧 checkpoint，避免多 rank 并发删除导致的竞态
                    if self.accelerator.is_main_process and not ckpt_to_delete.endswith(
                        f"{self.file_prefix}_final"
                    ):
                        # SpaGDiTCheckpointer 实际落盘时会产生多个同级目录：
                        #   checkpoint_xxxxxxx               ← accelerator state / other_checkpointables
                        #   checkpoint_xxxxxxx_torch_models  ← dit.pth（推理用）
                        #   checkpoint_xxxxxxx_hf_models     ← HF 格式权重
                        #   checkpoint_xxxxxxx_ema_models    ← EMA（可选）
                        # 这里需要把这些兄弟目录一并清理，避免只删空壳、真权重无限堆积。
                        paths_to_delete = [
                            ckpt_to_delete,
                            f"{ckpt_to_delete}_torch_models",
                            f"{ckpt_to_delete}_hf_models",
                            f"{ckpt_to_delete}_ema_models",
                        ]
                        for path in paths_to_delete:
                            # OSS 等网络文件系统上 exists/isdir 之间可能出现不一致，
                            # 这里不用 assert 做强校验，统一用 try/except 兜底。
                            if not os.path.isdir(path):
                                # 不存在是正常的（如未启用 EMA 时不会有 _ema_models），
                                # 只在它出现在主队列时打 warning。
                                if path == ckpt_to_delete:
                                    logger.warning(
                                        "Skip removing ckpt (not a directory or already gone): {}".format(
                                            path
                                        )
                                    )
                                continue
                            logger.info("Removing ckpt: {}".format(path))
                            try:
                                shutil.rmtree(path, ignore_errors=False)
                            except (OSError, FileNotFoundError) as e:
                                logger.warning(
                                    "Error happened while removing checkpoint {}: {}".format(
                                        path, e
                                    )
                                )
                    # 等待主进程完成删除，其他 rank 再继续
                    self.accelerator.wait_for_everyone()

        if self.max_iter is not None:
            if iteration >= self.max_iter - 1:
                self.accelerator.wait_for_everyone()
                self.checkpointer.save(f"{self.file_prefix}_final", **additional_state)


class EMAHook(HookBase):
    def __init__(self, accelerator: Accelerator, model: BaseTrainingModel, in_cpu=False, decay=0.999, **kwargs):
        self.accelerator = accelerator
        self.ema_models = {}
        self.raw_modules = {}
        self.ema_param_names = {}
        logger.info("Apply EMA to modules that will be prepared by Accelerator.")
        for name, m in model.modules_to_prepare():
            if isinstance(m, ModelMixin):
                logger.info("Apply EMA to Diffusers model {}.".format(name))
                ema_model = EMAModel(
                    m.parameters(),
                    model_cls=type(m),
                    model_config=m.config,
                    decay=decay,
                    **kwargs,
                )
            else:
                logger.info("Apply EMA to Non-Diffusers model: {}".format(name))
                names = []
                params = []
                for n, p in m.named_parameters():
                    if p.requires_grad:
                        names.append(n)
                        params.append(p)

                ema_model = EMAModel(
                    params,
                    decay=decay,
                    **kwargs,
                )
                self.ema_param_names[name] = names

            self.raw_modules[name] = m
            if not in_cpu:
                ema_model.to(accelerator.device)
            self.ema_models[name] = ema_model

    def after_step(self):
        if self.accelerator.sync_gradients:
            for name in self.ema_models:
                if isinstance(self.raw_modules[name], ModelMixin):
                    self.ema_models[name].step(self.raw_modules[name].parameters())
                else:
                    self.ema_models[name].step([p for p in self.raw_modules[name].parameters() if p.requires_grad])

    def dump_to(self, save_dir):
        for name, m in self.ema_models.items():
            if isinstance(self.raw_modules[name], ModelMixin):
                save_path = os.path.join(save_dir, name)
                logger.info("Dump ema model in Diffusers format {} to {}.".format(name, save_path))
                m.save_pretrained(os.path.join(save_dir, name))
            else:
                save_path = os.path.join(save_dir, f"ema_model_{name}.pth")
                logger.info("Dump ema model in torch format to {}.".format(save_path))
                params = m.state_dict()["shadow_params"]
                assert len(self.ema_param_names[name]) == len(params)
                state_dict = {n: p for n, p in zip(self.ema_param_names[name], params)}
                torch.save(state_dict, save_path)

    def state_dict(self):
        state_dict = {}
        for m_name, m in self.ema_models.items():
            for p_name, p in m.state_dict().items():
                if isinstance(p, torch.Tensor):
                    p = p.detach().cpu()
                state_dict[f"{m_name}.{p_name}"] = p

        return state_dict

    def load_state_dict(self, state_dict):
        for m_name, m in self.ema_models.items():
            m_state_dict = m.state_dict()
            for p_name in m_state_dict:
                v = state_dict[f"{m_name}.{p_name}"]
                m_state_dict[p_name] = v

            m.load_state_dict(m_state_dict)


class EvalHook(_EvalHook):
    """
    Run an evaluation function periodically, and at the end of training.

    It is executed every ``eval_period`` iterations and after the last iteration.
    """

    def __init__(self, eval_period, eval_function, eval_after_train=True, eval_iters=None):
        """
        Args:
            eval_period (int): the period to run `eval_function`. Set to 0 to
                not evaluate periodically (but still evaluate after the last iteration
                if `eval_after_train` is True).
            eval_function (callable): a function which takes no arguments, and
                returns a nested dict of evaluation metrics.
            eval_after_train (bool): whether to evaluate after the last iteration

        Note:
            This hook must be enabled in all or none workers.
            If you would like only certain workers to perform evaluation,
            give other workers a no-op function (`eval_function=lambda: None`).
        """
        self._period = eval_period
        self._func = eval_function
        self._eval_after_train = eval_after_train
        self._eval_iters = eval_iters

    def after_step(self):
        next_iter = self.trainer.iter + 1
        if self._period > 0 and next_iter % self._period == 0:
            # do the last eval in after_train
            if next_iter != self.trainer.max_iter:
                self._do_eval()
        elif self._eval_iters is not None and next_iter in self._eval_iters:
            logger.info(f"Do test at user-specific iteration: {next_iter}")
            self._do_eval()

    def after_train(self):
        # This condition is to prevent the eval from running after a failed training
        if self._eval_after_train and self.trainer.iter + 1 >= self.trainer.max_iter:
            self._do_eval()
        # func is likely a closure that holds reference to the trainer
        # therefore we clean it to avoid circular reference in the end
        del self._func
