import logging
from typing import Callable

import torch
from detectron2.utils.logger import log_first_n

logger = logging.getLogger(__name__)


def get_trainable_params(model: torch.nn.Module, lr: float):
    params = [
        {
            "params": list(filter(lambda p: p.requires_grad, model.parameters())),
            "lr": lr,
        }
    ]

    cnt = 0
    for name, param in model.named_parameters():
        if param.requires_grad:
            log_first_n(logging.INFO, "trainable param: {}".format(name), n=10)
            cnt += 1

    logger.info("{} Trainable parameters found.".format(cnt))

    return params


def get_trainable_params_with_customized_lr(model: torch.nn.Module, lr_gen: Callable[[str], float]):
    unique_lr_group = {}
    num_trainable = 0
    for name, p in model.named_parameters():
        if p.requires_grad:
            num_trainable += 1
            lr = lr_gen(name)
            if lr not in unique_lr_group:
                unique_lr_group[lr] = []
                logger.info(f"Set lr of {name} to {lr}.")

            # logger.info(f"set lr of param {name} to {lr}")
            unique_lr_group[lr].append(p)

    params = [{"params": unique_lr_group[lr], "lr": lr} for lr in unique_lr_group]

    logger.info("{} Trainable parameters found.".format(num_trainable))
    return params
