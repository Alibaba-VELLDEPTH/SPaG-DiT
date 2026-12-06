import logging
from typing import List, Tuple

import accelerate
import torch
from accelerate import Accelerator, DistributedDataParallelKwargs
from accelerate.state import AcceleratorState
from detectron2.config import LazyConfig, instantiate
from detectron2.engine import default_argument_parser, hooks
from detectron2.evaluation import DatasetEvaluator, inference_on_dataset
from detectron2.utils import comm
from torch import nn
from torch.utils.data import IterableDataset
from spag_dit.checkpointer import SpaGDiTCheckpointer
from spag_dit.event_writer import default_writers
from spag_dit.hooks import AcceleratorPeriodicCheckpointer, EMAHook, EvalHook
from spag_dit.models.predictor import BasePredictor
from spag_dit.models.base_training_model import BaseTrainingModel
from spag_dit.setup import scale_iterations, seed_rng, setup, try_get_key
from spag_dit.state import init_total_step
from spag_dit.trainer import AcceleratorTrainer

logger = logging.getLogger("spag_dit")


def do_test(
    cfg, accelerator, test_loader, evaluator, model=None, predictor=None, memory_efficient=True
):
    test_loader = accelerator.prepare_data_loader(test_loader)
    evaluator.reset()

    if model is not None:
        model = accelerator.unwrap_model(model)
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            import hashlib

            md5 = hashlib.md5(p.data.detach().cpu().numpy().tobytes()).hexdigest()

        if memory_efficient:
            logger.info("temporarily move training model cpu to avoid OOM.")
            model.to("cpu")

    if predictor is None:
        predictor = instantiate(cfg.predictor)
    # assert isinstance(predictor, BasePredictor)

    def _test():
        logger.info("Move predictor to {}".format(accelerator.device))
        predictor.to(accelerator.device)
        return inference_on_dataset(
            predictor,
            test_loader,
            evaluator,
        )

    if model is not None:
        with predictor.from_training_model(model):
            ret = _test()
    else:
        ret = _test()

    predictor.to("cpu")
    del predictor

    if model is not None and memory_efficient:
        logger.info("Move training model back to {}.".format(accelerator.device))
        model.to(accelerator.device)
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            import hashlib

            md5 = hashlib.md5(p.data.detach().cpu().numpy().tobytes()).hexdigest()

    return ret

# def do_test(
#     cfg, accelerator, test_loader, evaluator: DatasetEvaluator, model=None, predictor=None, memory_efficient=True
# ):
#     return None
    
dtypes = {"fp16": torch.float16, "bf16": torch.bfloat16, "no": torch.float32}


def do_train(args, cfg):
    assert cfg.train.accelerator.mix_precision in dtypes
    dtype = dtypes[cfg.train.accelerator.mix_precision]

    ddpkwargs = DistributedDataParallelKwargs(
        find_unused_parameters=cfg.train.accelerator.find_unused_parameters,  # default to False.
    )

    accelerator = Accelerator(
        gradient_accumulation_steps=cfg.train.accelerator.gradient_accumulation_steps,
        mixed_precision=cfg.train.accelerator.mix_precision,
        kwargs_handlers=[ddpkwargs],
        # even_batches=False,
    )

    # ========================================================================
    # 强制 SDPA 走 flash / mem_efficient kernel，关闭 math kernel。
    # 这样 attention 的显存占用从 O(N^2) 降到 O(N)，对长文本 + 大图非常关键。
    # 仅当 CUDA 可用时设置；torch>=2.0 即支持。
    # ========================================================================
    if torch.cuda.is_available():
        torch.backends.cuda.enable_flash_sdp(True)
        torch.backends.cuda.enable_mem_efficient_sdp(True)
        torch.backends.cuda.enable_math_sdp(False)
        logger.info(
            "[SDPA] flash=%s, mem_efficient=%s, math=%s",
            torch.backends.cuda.flash_sdp_enabled(),
            torch.backends.cuda.mem_efficient_sdp_enabled(),
            torch.backends.cuda.math_sdp_enabled(),
        )
    # make sure each worker has a different, yet deterministic seed if specified
    seed = try_get_key(cfg, "SEED", "train.seed", default=None)
    seed_rng(seed)

    scale_iterations(cfg)
    init_total_step(cfg.train.max_iter)

    if accelerator.is_main_process:
        # TODO: add exp_name
        exp_name = cfg.train.output_dir
        accelerator.init_trackers(exp_name)

    train_loader = instantiate(cfg.dataloader.train)

    model = instantiate(cfg.model)
    assert isinstance(model, BaseTrainingModel)
    if cfg.train.ema.enable and comm.is_main_process():
        ema_hook = EMAHook(accelerator, model, in_cpu=cfg.train.ema.in_cpu, decay=cfg.train.ema.decay)
    else:
        ema_hook = None

    # logger.info("Model:\n{}".format(model))
    # logger.info(f"======accelerate state ========")
    logger.info(accelerator.state)

    cfg.optimizer.params.model = model
    optim = instantiate(cfg.optimizer)

    test_loader = instantiate(cfg.dataloader.test)
    evaluator = instantiate(cfg.dataloader.evaluator)
    model.to(accelerator.device, dtype=dtype)

    cfg.lr_scheduler.optimizer = optim
    scheduler = instantiate(cfg.lr_scheduler)

    modules_to_prepare = model.modules_to_prepare()
    modules = [m for _, m in modules_to_prepare]
    module_names = [name for name, _ in modules_to_prepare]
    if accelerator.distributed_type == accelerate.utils.DistributedType.DEEPSPEED:
        ds_plugin = AcceleratorState().deepspeed_plugin
        batch_size = None
        if train_loader.batch_size is not None:
            batch_size = train_loader.batch_size
        elif train_loader.batch_sampler is not None:
            batch_size = train_loader.batch_sampler.batch_size
        else:
            logger.warning("Cannot infer batch size from train dataloader.")

        if batch_size is not None:
            logger.info("Set `train_micro_batch_size_per_gpu` to "+str(batch_size))
            ds_plugin.deepspeed_config["train_micro_batch_size_per_gpu"] = batch_size

    if isinstance(train_loader.dataset, IterableDataset):
        logger.info("Skip accelerator.prepare for train_loader since training dataset is iterable.")
        optim, scheduler, test_loader, *prepared_modules = accelerator.prepare(optim, scheduler, test_loader, *modules)
    else:
        optim, scheduler, train_loader, test_loader, *prepared_modules = accelerator.prepare(
            optim, scheduler, train_loader, test_loader, *modules
        )

    prepared_modules = list(zip(module_names, prepared_modules))
    model.set_prepared_modules(prepared_modules)

    trainer = AcceleratorTrainer(
        model,
        train_loader,
        optim,
        accelerator,
        clip_gradient_max_norm=cfg.train.accelerator.clip_grad_max_norm,
        async_write_metrics=False,
    )

    # 注：skip_accelerator_save_state 是 SpaGDiTCheckpointer 专属参数，
    # 不能透传给 AcceleratorPeriodicCheckpointer（它不接受此参数），
    # 因此这里从 cfg.train.checkpointer 中弹出后单独传给 SpaGDiTCheckpointer。
    skip_accelerator_save_state = cfg.train.checkpointer.pop("skip_accelerator_save_state", False)

    checkpointer = SpaGDiTCheckpointer(
        model,
        accelerator,
        cfg.train.output_dir,
        ema_hook=ema_hook,
        not_save_frozen_state=True,
        save_hooks=cfg.train.save_hooks,
        load_hooks=cfg.train.load_hooks,
        skip_accelerator_save_state=skip_accelerator_save_state,
        trusted_local_resume=cfg.train.get("trusted_local_resume", False),
        trainer=trainer,
    )

    if args.pre_test:
        logger.info("Perform pre-test before the training.")
        do_test(cfg, accelerator, test_loader, evaluator, model=model, memory_efficient=cfg.train.eval_memory_efficient)

    trainer.register_hooks(
        [
            hooks.IterationTimer(),
            ema_hook,
            hooks.LRScheduler(scheduler=scheduler),


            AcceleratorPeriodicCheckpointer(checkpointer, accelerator=accelerator, **cfg.train.checkpointer),
            EvalHook(
                cfg.train.eval_period,
                lambda: do_test(
                    cfg,
                    accelerator,
                    test_loader,
                    evaluator,
                    model=model,
                    memory_efficient=cfg.train.eval_memory_efficient,
                ),
                eval_iters=cfg.train.eval_iters,
                eval_after_train=cfg.train.get("eval_after_train", True),
            ),
            (
                hooks.PeriodicWriter(
                    writers=default_writers(cfg.train.output_dir, cfg.train.max_iter),
                    period=cfg.train.log_period,
                )
                if comm.is_main_process()
                else None
            ),
        ]
    )

    checkpointer.resume_or_load(cfg.train.init_checkpoint, resume=args.resume)
    if args.resume and checkpointer.has_checkpoint():
        # The checkpoint stores the training iteration that just finished, thus we start
        # at the next iteration
        start_iter = trainer.iter + 1
    else:
        start_iter = 0

    trainer.train(start_iter, cfg.train.max_iter)


def main(args):
    # print)
    cfg = LazyConfig.load(args.config_file, keys="CONFIG")
    cfg = LazyConfig.apply_overrides(cfg, args.opts)
    setup(cfg, args)

    if args.eval_only:
        accelerator = Accelerator(
            mixed_precision=cfg.train.accelerator.mix_precision,
            # even_batches=False,
        )
        test_loader = instantiate(cfg.dataloader.test)
        evaluator = instantiate(cfg.dataloader.evaluator)
        # TODO
        # # SpaGDiTCheckpointer(model).load(cfg.train.init_checkpoint)
        do_test(cfg, accelerator, test_loader, evaluator)
    else:
        do_train(args, cfg)


if __name__ == "__main__":
    parser = default_argument_parser()
    parser.add_argument("--pre-test", action="store_true", help="whether do testing once before the training.")
    args = parser.parse_args()
    main(args)
