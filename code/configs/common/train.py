train = dict(
    output_dir="./outputs/training",
    init_checkpoint="",
    max_iter=90000,
    amp=dict(enabled=False),
    ddp=dict(
        broadcast_buffers=False,
        find_unused_parameters=False,
        fp16_compression=False,
    ),
    checkpointer=dict(period=5000, max_to_keep=5),
    eval_period=5000,
    log_period=20,
    device="cuda",
    accelerator=dict(
        mix_precision="bf16",
        gradient_accumulation_steps=1,
    ),
)
