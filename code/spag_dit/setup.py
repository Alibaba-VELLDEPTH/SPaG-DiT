# -*- coding: utf-8 -*-
# Copyright (c) Facebook, Inc. and its affiliates.

"""
This file contains components with some default boilerplate logic user may need
in training / testing. They will not work for everyone, but many users may find them useful.

The behavior of functions/classes in this file is subject to change,
since they are meant to represent the "common default behavior" people need in their projects.
"""

import logging
import os
from datetime import datetime

import torch
from accelerate.utils import set_seed
from detectron2.config import CfgNode, LazyConfig
from detectron2.utils.collect_env import collect_env_info
from detectron2.utils.file_io import PathManager
from detectron2.utils.logger import setup_logger
from omegaconf import OmegaConf

import spag_dit.comm as comm

__all__ = [
    "setup",
]


def try_get_key(cfg, *keys, default=None):
    """
    Try select keys from cfg until the first key that exists. Otherwise return default.
    """
    if isinstance(cfg, CfgNode):
        cfg = OmegaConf.create(cfg.dump())
    for k in keys:
        none = object()
        p = OmegaConf.select(cfg, k, default=none)
        if p is not none:
            return p
    return default


def _highlight(code, filename):
    try:
        import pygments
    except ImportError:
        return code

    from pygments.formatters import Terminal256Formatter
    from pygments.lexers import Python3Lexer, YamlLexer

    lexer = Python3Lexer() if filename.endswith(".py") else YamlLexer()
    code = pygments.highlight(code, lexer, Terminal256Formatter(style="monokai"))
    return code


def seed_rng(seed=None):
    """
    Set the random seed for the RNG in torch, numpy and python.

    Args:
        seed (int): if None, will use a strong random seed.
    """
    if seed is None:
        seed = os.getpid() + int(datetime.now().strftime("%S%f")) + int.from_bytes(os.urandom(2), "big")
        logger = logging.getLogger(__name__)
        logger.info("Using a generated random seed {}".format(seed))

    set_seed(seed, device_specific=True)


def setup(cfg, args):
    """
    Perform some basic common setups at the beginning of a job, including:

    1. Set up the detectron2 logger
    2. Log basic information about environment, cmdline arguments, and config
    3. Backup the config to the output directory

    Args:
        cfg (CfgNode or omegaconf.DictConfig): the full config to be used
        args (argparse.NameSpace): the command line arguments to be logged
    """

    output_dir = try_get_key(cfg, "OUTPUT_DIR", "output_dir", "train.output_dir")
    if comm.is_main_process() and output_dir:
        PathManager.mkdirs(output_dir)

    rank = comm.get_rank()
    # setup fvcore logger.
    setup_logger(output_dir, distributed_rank=rank, name="fvcore")
    setup_logger(output_dir, distributed_rank=rank, name="accelerate")
    setup_logger(output_dir, distributed_rank=rank, name="spag_dit")
    # setup d2 logger.
    setup_logger(output_dir, distributed_rank=rank)
    # setup spag_dit logger.
    logger = setup_logger(output_dir, distributed_rank=rank, name="spag_dit")

    logger.info("Set environment param `NCCL_DEBUG` to `WARN`.")
    os.environ["NCCL_DEBUG"] = "WARN"

    logger.info("Rank of current process: {}. World size: {}".format(rank, comm.get_world_size()))
    logger.info("Environment info:\n" + collect_env_info())

    logger.info("Command line arguments: " + str(args))
    if hasattr(args, "config_file") and args.config_file != "":
        logger.info(
            "Contents of args.config_file={}:\n{}".format(
                args.config_file,
                _highlight(PathManager.open(args.config_file, "r").read(), args.config_file),
            )
        )

    if comm.is_main_process() and output_dir:
        # Note: some of our scripts may expect the existence of
        # config.yaml in output directory
        path = os.path.join(output_dir, "config.yaml")
        if isinstance(cfg, CfgNode):
            logger.info("Running with full config:\n{}".format(_highlight(cfg.dump(), ".yaml")))
            with PathManager.open(path, "w") as f:
                f.write(cfg.dump())
        else:
            LazyConfig.save(cfg, path)
        logger.info("Full config saved to {}".format(path))

    # cudnn benchmark has large overhead. It shouldn't be used considering the small size of
    # typical validation set.
    if not (hasattr(args, "eval_only") and args.eval_only):
        torch.backends.cudnn.benchmark = try_get_key(cfg, "CUDNN_BENCHMARK", "train.cudnn_benchmark", default=False)


def scale_iterations(cfg):
    logger = logging.getLogger(__name__)

    num_processes = comm.get_world_size()
    if comm.get_world_size() > 1:
        scaled_iters = cfg.train.max_iter // num_processes
        logger.info(
            "Scale the number of training iterations from {} to {} due to multi-gpu training({} gpus)".format(
                cfg.train.max_iter,
                scaled_iters,
                num_processes,
            )
        )
        cfg.train.max_iter = scaled_iters

        scaled_saving_period = cfg.train.checkpointer.period // num_processes
        logger.info(
            "Scale the checkpointer's saving period from {} to {}.".format(
                cfg.train.checkpointer.period,
                scaled_saving_period,
            )
        )
        cfg.train.checkpointer.period = scaled_saving_period

        scaled_eval_period = cfg.train.eval_period // num_processes
        logger.info(
            "Scale the evaluation period from {} to {}.".format(
                cfg.train.eval_period,
                scaled_eval_period,
            )
        )
        cfg.train.eval_period = scaled_eval_period


def setup2(output_dir: str, args):
    """
    Perform some basic common setups at the beginning of a job, including:

    1. Set up the detectron2 logger
    2. Log basic information about environment, cmdline arguments, and config
    3. Backup the config to the output directory

    Args:
        cfg (CfgNode or omegaconf.DictConfig): the full config to be used
        args (argparse.NameSpace): the command line arguments to be logged
    """
    if comm.is_main_process() and output_dir:
        PathManager.mkdirs(output_dir)

    rank = comm.get_rank()
    # setup fvcore logger.
    setup_logger(output_dir, distributed_rank=rank, name="fvcore")
    setup_logger(output_dir, distributed_rank=rank, name="accelerate")
    # setup d2 logger.
    setup_logger(output_dir, distributed_rank=rank)
    # setup spag_dit logger.
    logger = setup_logger(output_dir, distributed_rank=rank, name="spag_dit")

    logger.info("Set environment param `NCCL_DEBUG` to `WARN`.")
    os.environ["NCCL_DEBUG"] = "WARN"

    logger.info("Rank of current process: {}. World size: {}".format(rank, comm.get_world_size()))
    logger.info("Environment info:\n" + collect_env_info())

    logger.info("Command line arguments: " + str(args))
    if hasattr(args, "config_file") and args.config_file != "":
        logger.info(
            "Contents of args.config_file={}:\n{}".format(
                args.config_file,
                _highlight(PathManager.open(args.config_file, "r").read(), args.config_file),
            )
        )
