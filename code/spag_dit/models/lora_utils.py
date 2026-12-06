import logging

from diffusers import QwenImageTransformer2DModel
from peft import LoraConfig

logger = logging.getLogger(__name__)


def add_qwen_image_diffusers_lora(
    dit: QwenImageTransformer2DModel,
    rank: int,
    mlp_lora=False,
    target_modules=None,
):
    if target_modules is None:
        target_modules = [
            "to_k",
            "to_q",
            "to_v",
            "to_out.0",
            "add_k_proj",
            "add_q_proj",
            "add_v_proj",
        ]

        if mlp_lora:
            target_modules.extend(
                [
                    "img_mlp.net.2",
                    "img_mod.1",
                    "txt_mlp.net.2",
                    "txt_mod.1",
                ]
            )

    logger.info("Add lora to dit of diffusers backend. with rank: {}, mlp_lora: {}".format(rank, mlp_lora))
    logger.info("Target modules: {}".format(target_modules))

    transformer_lora_config = LoraConfig(
        r=rank,
        lora_alpha=rank,
        init_lora_weights="gaussian",
        target_modules=target_modules,
    )
    dit.add_adapter(transformer_lora_config)
    return dit
