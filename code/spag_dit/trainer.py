import logging
import time

import torch
from accelerate import Accelerator
from accelerate.data_loader import BatchSamplerShard
from detectron2.engine import SimpleTrainer

from spag_dit.data.sampler import SizeRandomBatchSampler
from spag_dit.models.base_training_model import BaseTrainingModel

logger = logging.getLogger(__name__)


class AcceleratorTrainer(SimpleTrainer):
    def __init__(
        self,
        model: BaseTrainingModel,
        data_loader,
        optimizer,
        accelerator: Accelerator,
        gather_metric_period=1,
        zero_grad_before_forward=False,
        async_write_metrics=False,
        clip_gradient_max_norm=None,
    ):
        # assert isinstance(model, BaseTrainingModel)
        super().__init__(
            model,
            data_loader,
            optimizer,
            gather_metric_period,
            zero_grad_before_forward,
            async_write_metrics,
        )
        self.modules_to_prepare = model.modules_to_prepare() if isinstance(model, BaseTrainingModel) else model
        self.accelerator = accelerator
        self.clip_gradient_max_norm = clip_gradient_max_norm

    def after_train(self):
        super().after_train()
        self.accelerator.end_training()

    def state_dict(self):
        """
        基类SimpleTrainer将optimizer的state添加到trainer的state里，在AcceleratorTrainer里我们已经通过accelerate来保存
        optimizer的state了，因而这里我们直接call SimplerTrainer的基类的state_dict方法来跳过这个添加的逻辑。
        """
        return super(SimpleTrainer, self).state_dict()

    def load_state_dict(self, state_dict):
        """
        基类SimpleTrainer将optimizer的state添加到trainer的state里，在AcceleratorTrainer里我们已经通过accelerate来保存
        optimizer的state了，因而这里我们直接call SimplerTrainer的基类的state_dict方法来跳过这个添加的逻辑。
        """
        super(SimpleTrainer, self).load_state_dict(state_dict)

    def run_step(self):
        with self.accelerator.accumulate(self.modules_to_prepare):
            """
            Implement the standard training logic described above.
            """
            assert self.model.training, "[SimpleTrainer] model was changed to eval mode!"
            start = time.perf_counter()
            """
            If you want to do something with the data, you can wrap the dataloader.
            """
            try:
                data = next(self._data_loader_iter)
            except (StopIteration, EOFError):
                logger.info("One epoch done. sampler={}".format(self.data_loader.batch_sampler))
                batch_sampler = self.data_loader.batch_sampler
                if batch_sampler is not None:
                    if isinstance(batch_sampler, BatchSamplerShard):
                        batch_sampler = batch_sampler.batch_sampler

                    if isinstance(batch_sampler, SizeRandomBatchSampler):
                        logger.info("Call SizeRandomBatchSampler's divide")
                        batch_sampler._divide()

                self._data_loader_iter_obj = iter(self.data_loader)
                data = next(self._data_loader_iter)

            data_time = time.perf_counter() - start
            """
            If you want to do something with the losses, you can wrap the model.
            """
            loss_dict = self.model(data)
            if isinstance(loss_dict, torch.Tensor):
                losses = loss_dict
                loss_dict = {"total_loss": loss_dict}
            else:
                losses = sum(loss_dict.values())

            if not self.zero_grad_before_forward:
                """
                If you need to accumulate gradients or do something similar, you can
                wrap the optimizer with your custom `zero_grad()` method.
                """
                self.optimizer.zero_grad()
            ## NOTE 手动修改学习率
            self.optimizer.param_groups[0]['lr'] = self.optimizer.param_groups[0]['initial_lr']
            self.accelerator.backward(losses)
            if self.accelerator.sync_gradients:
                trainable_params = [param for param in self.model.parameters() if param.requires_grad]
                self.accelerator.clip_grad_norm_(trainable_params, self.clip_gradient_max_norm)

            self.after_backward()
            # start_t = time.perf_counter()
            loss_dict = {k: v.detach().cpu() for k, v in loss_dict.items()}
            # end_t = time.perf_counter()
            # logger.info("moving loss dict time={}".format(end_t - start_t))

            start_t = time.perf_counter()
            if self.async_write_metrics:
                # write metrics asynchronically
                self.concurrent_executor.submit(self._write_metrics, loss_dict, data_time, iter=self.iter)
            else:
                self._write_metrics(loss_dict, data_time)

            end_t = time.perf_counter()
            # logger.info("write costs {:.2f}".format(end_t - start_t))
            """
            If you need gradient clipping/scaling or other processing, you can
            wrap the optimizer with your custom `step()` method. But it is
            suboptimal as explained in https://arxiv.org/abs/2006.15704 Sec 3.2.4
            """

            self.optimizer.step()
