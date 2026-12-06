import logging
import math
from typing import Callable, Dict, List, Optional, Union

import torch
import torch.nn.functional as F
import torch.utils.checkpoint as torch_checkpoint
from diffusers import AutoencoderKL
from diffusers.models.transformers.transformer_qwenimage import QwenImageTransformer2DModel
from diffusers.models.autoencoders.autoencoder_kl_qwenimage import AutoencoderKLQwenImage
from diffusers import (
    FlowMatchEulerDiscreteScheduler,
    QwenImagePipeline,
)
from spag_dit.models.conditioner import SpaGDiTConditionerPipeline

from einops import rearrange, repeat
from torch import Tensor
from torchvision import transforms
from detectron2.utils.logger import log_first_n
import copy
from spag_dit.models.base_training_model import BaseTrainingModel
from spag_dit.structures import TrainingSample
from diffusers.utils.torch_utils import is_compiled_module
from diffusers.training_utils import (
    compute_density_for_timestep_sampling,
    compute_loss_weighting_for_sd3,
)

logger = logging.getLogger(__name__)

__all__ = [
    "QwenImageBaseTrainingModel",
    "SpaGDiTBaseTrainingModel",
    "SpaGDiTBaseTrainingModelV2",
    "SpaGDiTTrainingModel",
    "SpaGDiTTrainingModel_VG",
    
]

def calculate_dimensions(target_area, ratio):
    """Calculates width and height for a given area and aspect ratio, rounded to a multiple of 32."""
    width = math.sqrt(target_area * ratio)
    height = width / ratio
    width = round(width / 32) * 32
    height = round(height / 32) * 32
    return width, height, None

def unwrap_model(model):
        model = accelerator.unwrap_model(model)
        model = model._orig_mod if is_compiled_module(model) else model
        return model

    # create custom saving & loading hooks so that `accelerator.save_state(...)` serializes in a nice format
def save_model_hook(models, weights, output_dir):
    if accelerator.is_main_process:
        transformer_lora_layers_to_save = None
        modules_to_save = {}

        for model in models:
            if isinstance(unwrap_model(model), type(unwrap_model(transformer))):
                model = unwrap_model(model)
                transformer_lora_layers_to_save = get_peft_model_state_dict(model)
                modules_to_save["transformer"] = model
            else:
                raise ValueError(f"unexpected save model: {model.__class__}")

            # make sure to pop weight so that corresponding model is not saved again
            if weights:
                weights.pop()

        QwenImagePipeline.save_lora_weights(
            output_dir,
            transformer_lora_layers=transformer_lora_layers_to_save,
            **_collate_lora_metadata(modules_to_save),
        )


def load_model_hook(models, input_dir):
    transformer_ = None

    if not accelerator.distributed_type == DistributedType.DEEPSPEED:
        while len(models) > 0:
            model = models.pop()

            if isinstance(unwrap_model(model), type(unwrap_model(transformer))):
                model = unwrap_model(model)
                transformer_ = model
            else:
                raise ValueError(f"unexpected save model: {model.__class__}")
    else:
        transformer_ = QwenImageTransformer2DModel.from_pretrained(
            args.pretrained_model_name_or_path, subfolder="transformer"
        )
        transformer_.add_adapter(transformer_lora_config)

    lora_state_dict = QwenImagePipeline.lora_state_dict(input_dir)

    transformer_state_dict = {
        f"{k.replace('transformer.', '')}": v for k, v in lora_state_dict.items() if k.startswith("transformer.")
    }
    transformer_state_dict = convert_unet_state_dict_to_peft(transformer_state_dict)
    incompatible_keys = set_peft_model_state_dict(transformer_, transformer_state_dict, adapter_name="default")
    if incompatible_keys is not None:
        # check only for unexpected keys
        unexpected_keys = getattr(incompatible_keys, "unexpected_keys", None)
        if unexpected_keys:
            logger.warning(
                f"Loading adapter weights from state_dict led to unexpected keys not found in the model: "
                f" {unexpected_keys}. "
            )

    # Make sure the trainable params are in float32. This is again needed since the base models
    # are in `weight_dtype`. More details:
    # https://github.com/huggingface/diffusers/pull/6514#discussion_r1449796804
    if args.mixed_precision == "fp16":
        models = [transformer_]
        # only upcast trainable parameters (LoRA) into fp32
        cast_training_params(models)



class QwenImageBaseTrainingModel(BaseTrainingModel):
    def __init__(
        self,
        pretrained_model_path,tokenizer,
        dit: Union[None, QwenImageTransformer2DModel],
        vae: Union[None, AutoencoderKLQwenImage],
        
        mllm, # text encoder Qwen2_5_VLForConditionalGeneration

        # text_embed_gen: Optional[Callable] = None, 
        siglip_embed_gen=None,
        # redux_encoder: ReduxImageEncoder = None,
        timestep_sampler=None,
        uniform_sampler: bool = False,
        guidance=4.0,
        device="cuda",
        keep_fp32_modules: Optional[List[str]] = None,
        modules_dump_in_hf: Optional[List[str]] = None,
        modules_dump_in_torch: Optional[List[str]] = None,
        preprocess: Optional[Callable] = None,
        noise_scheduler: Optional[FlowMatchEulerDiscreteScheduler]=None,
        max_sequence_length: Optional[int] = 512,
        skip_text_encoding_pipeline: bool = False,
        text_encoder_cpu_offload: bool = False,
        drop_text_encoder_visual: bool = False,
    ):
        super().__init__(
            modules_dump_in_hf=modules_dump_in_hf,
            modules_dump_in_torch=modules_dump_in_torch,
            keep_trainable_params_fp32=True,
            keep_fp32_modules=keep_fp32_modules,
        )

        # 控制 text encoder 是否常驻 CPU、按需上 GPU 编码完再回 CPU。
        # 开启可节省 ~14-17GB 显存（Qwen2.5-VL-7B），代价是每个 step 多 ~1-3s。
        self.text_encoder_cpu_offload = text_encoder_cpu_offload
        self._text_encoder_offload_hook = None

        # 控制是否砍掉 Qwen2.5-VL 的视觉塔（visual tower）。
        # 训练只走纯文本路径（encode_prompt(prompt=...)），visual 永远不会被调用，
        # 但默认仍会加载到 GPU 占用 ~1.5-3GB（含 buffer/优化器引用）。
        # 开启此开关会用 nn.Identity 替换 visual，彻底释放显存，速度无影响。
        self.drop_text_encoder_visual = drop_text_encoder_visual

        self.dit = dit
        self.dit_backend = "diffusers"
        self.vae = vae
        self.vae_backend = "diffusers"
        self.text_encoder = mllm 
        # self.text_embed_gen = text_embed_gen
        # self.siglip_embed_gen = siglip_embed_gen
        # self.timestep_sampler = timestep_sampler
        # self.uniform_sampler = uniform_sampler
        self.preprocess = preprocess
        # self.guidance = guidance
        self.vae_scale_factor = 2 ** len(self.vae.temperal_downsample)
        self.tokenizer  = tokenizer
        
        self.device = device
        self.latents_mean = (torch.tensor(vae.config.latents_mean).view(1, vae.config.z_dim, 1, 1, 1)).to(device)
        self.latents_std = 1.0 / torch.tensor(vae.config.latents_std).view(1, vae.config.z_dim, 1, 1, 1).to(device)


        # self.noise_scheduler  = noise_scheduler 
        self.noise_scheduler_copy = copy.deepcopy(noise_scheduler)

        self.max_sequence_length = max_sequence_length

        if not skip_text_encoding_pipeline:
            self.text_encoding_pipeline = self._build_text_encoding_pipeline(
                QwenImagePipeline,
                text_encoder=self.text_encoder,
                tokenizer=tokenizer,
            )
        else:
            self.text_encoding_pipeline = None

        # 砍掉 Qwen2.5-VL 的视觉塔，节省 ~1.5-3GB 显存。
        # 训练流程纯文本输入（encode_prompt(prompt=...) 不传 image），visual 永远不会被调用。
        # 必须在 cpu_offload 之前执行，避免无谓地把 visual 的权重也来回搬运。
        if self.drop_text_encoder_visual:
            self._drop_visual_tower()

        # 若启用 text encoder cpu offload，立即把权重移回 CPU，
        # 真正的 GPU 上下载/卸载交给 _ensure_text_encoder_on_device 在 forward 时按需触发。
        # 这里不直接用 accelerate.cpu_offload_with_hook，因为 hook 只能在 __call__ 路径生效，
        # 而我们走的是 self.text_encoding_pipeline.encode_prompt(...)（pipeline 方法），
        # 不会触发 text_encoder.__call__ 的 forward pre-hook，必须手动管理上下设备。
        if self.text_encoder_cpu_offload:
            logger.info("[TextEncoder Offload] enabled: keep text_encoder on CPU, move to GPU on-demand.")
            self.text_encoder.to("cpu")
            torch.cuda.empty_cache()

        # FlowMatchEulerDiscreteScheduler.from_pretrained(
        # args.pretrained_model_name_or_path, subfolder="scheduler", revision=args.revision, shift=3.0)

    def _ensure_text_encoder_on_device(self):
        """若启用 cpu offload，则在调用前把 text_encoder 搬到 GPU；返回上下文管理器，退出时搬回 CPU。"""
        from contextlib import contextmanager

        @contextmanager
        def _noop():
            yield

        @contextmanager
        def _swap():
            self.text_encoder.to(self.device, non_blocking=True)
            try:
                yield
            finally:
                self.text_encoder.to("cpu", non_blocking=True)
                torch.cuda.empty_cache()

        return _swap() if self.text_encoder_cpu_offload else _noop()

    def _drop_visual_tower(self):
        """
        砍掉 Qwen2.5-VL 的视觉塔（visual tower），节省 ~1.5-3GB 显存。

        Qwen2_5_VLForConditionalGeneration 的视觉塔位于 self.text_encoder.visual。
        训练流程纯文本输入（encode_prompt(prompt=...) 不传 image），visual 永远不会被调用。
        用 nn.Identity 替换是最稳妥的方案：
        - 释放原 visual 模块的所有参数（~675M params, bf16 ≈ 1.3GB，加 buffer/grad ref ~2-3GB）。
        - 保留 attribute 路径（self.text_encoder.visual 仍可访问），避免少数残留代码访问时 AttributeError。
        - nn.Identity 几乎零开销。
        """
        import torch.nn as nn

        # 兼容两种常见的 HF 路径：text_encoder.visual 或 text_encoder.model.visual
        for attr_path in ["visual", "model.visual"]:
            obj = self.text_encoder
            attrs = attr_path.split(".")
            try:
                for a in attrs[:-1]:
                    obj = getattr(obj, a)
                last = attrs[-1]
                if hasattr(obj, last) and not isinstance(getattr(obj, last), nn.Identity):
                    old = getattr(obj, last)
                    n_params = sum(p.numel() for p in old.parameters())
                    setattr(obj, last, nn.Identity())
                    del old
                    torch.cuda.empty_cache()
                    logger.info(
                        f"[DropVisual] Replaced text_encoder.{attr_path} with nn.Identity, "
                        f"freed {n_params/1e6:.1f}M params (~{n_params*2/1e9:.2f}GB in bf16)."
                    )
                    return
            except AttributeError:
                continue
        logger.warning("[DropVisual] No visual tower found at text_encoder.visual or text_encoder.model.visual; skip.")

    def _build_text_encoding_pipeline(self, PipelineClass, text_encoder, tokenizer, **extra):
        """
        直接构造一个仅用作 prompt encoding 的轻量 pipeline，避免使用
        `PipelineClass.from_pretrained(...)`。
        因为后者会按 `model_index.json` 触碰磁盘加载所有未被 override 的子模块，
        即便我们传入了 vae/transformer/scheduler=None，也会产生临时的显存/内存峰值，
        导致显存爆炸。

        这里直接调用 `PipelineClass(...)`，让 diffusers 的 `QwenImagePipeline.__init__`
        通过 `register_modules` 注册我们已有的 `text_encoder` / `tokenizer`，
        其余子模块传 None。`prompt_template_encode` / `tokenizer_max_length` /
        `prompt_template_encode_start_idx` 等属性会由 diffusers 父类 __init__
        自动设置，无需我们手动硬编码。
        """
        return PipelineClass(
            scheduler=None,
            vae=None,
            text_encoder=text_encoder,
            tokenizer=tokenizer,
            transformer=None,
            **extra,
        )

    # def init_text_encoder(self,PipelineClass,*args,**kwargs):
    #     return PipelineClass.from_pretrained(
    #         *args,**kwargs
    #     )
    
    def _run_dit(self, **dit_kwargs):
        """
        统一的 DiT 调用入口。
        训练态时用 torch.utils.checkpoint 包一层，把 DiT 的中间激活在反向时重算，
        从而把 DiT 反向的显存峰值显著压低。
        use_reentrant=False 是与 LoRA / 多次反向 / DDP 兼容的安全选项。

        注意：dit_kwargs 中的 img_shapes / txt_seq_lens 等是 list 类型（非 Tensor），
        torch.utils.checkpoint 默认对非 Tensor 参数也支持，但需要把所有参数都
        以 kwargs 形式传给被包装函数。这里通过闭包捕获，保证签名兼容。
        """
        def _forward():
            return self.dit(**dit_kwargs, return_dict=False)[0]

        if self.training:
            return torch_checkpoint.checkpoint(_forward, use_reentrant=False)
        return _forward()

    def get_sigmas(self,timesteps, n_dim=4, dtype=torch.float32):
        sigmas = self.noise_scheduler_copy.sigmas.to(device=self.device, dtype=dtype)
        schedule_timesteps = self.noise_scheduler_copy.timesteps.to(self.device)
        timesteps = timesteps.to(self.device)
        step_indices = [(schedule_timesteps == t).nonzero().item() for t in timesteps]

        sigma = sigmas[step_indices].flatten()
        while len(sigma.shape) < n_dim:
            sigma = sigma.unsqueeze(-1)
        return sigma

    def _prepare_latents(self, latents: Tensor, start_h=0, start_w=0):
        bs, c, t,h, w = latents.shape

        noisy_model_input = latents.permute(0, 2, 1, 3, 4)

        packed_noisy_model_input = QwenImagePipeline._pack_latents(
                noisy_model_input,
                batch_size=latents.shape[0],
                num_channels_latents=latents.shape[1],
                height=latents.shape[3],
                width=latents.shape[4],
            )
        

        img_ids = torch.zeros((h // 2, w // 2, 3), device=latents.device)
        img_ids[..., 1] = img_ids[..., 1] + torch.arange(start_h, start_h + h // 2, device=latents.device)[:, None]
        img_ids[..., 2] = img_ids[..., 2] + torch.arange(start_w, start_w + w // 2, device=latents.device)[None, :]
        img_ids = repeat(img_ids, "h w c -> b (h w) c", b=bs)
        return packed_noisy_model_input, img_ids

    def _encode_image(self, images: Tensor) -> Tensor:
        if "vae" in self.keep_fp32_modules:
            images = images.float()

        if self.vae_backend == "diffusers":
            latents = self.vae.encode(images).latent_dist.sample()
        else:
            raise TypeError(f"vae backend be `xlabs` or `diffusers`, but got {self.vae_backend}")
        
        latents = (latents - self.latents_mean) * self.latents_std

        return latents.float()
    
    def _train( 
        self,
        images: Tensor,
        mllm_embeddings=None,
        mllm_embeddings_mask=None,
        text_embeds=None,
        pooled_text_embeds=None,
        masks=None,
        cond_images=None,
        txt_postion_lists=None
    ) -> Dict[str, Tensor]:

        dtype = images.dtype

        with torch.no_grad():
            if len(images.shape) == 4:
                latents = self._encode_image(images.unsqueeze(2))

        # Sample noise that we'll add to the latents
        noise = torch.randn_like(latents)
        bsz = latents.shape[0]

        u = compute_density_for_timestep_sampling(
                weighting_scheme=None,
                batch_size=bsz,
                logit_mean=0.0,
                logit_std=1.0,
                mode_scale=1.29,
            )
        indices = (u * self.noise_scheduler_copy.config.num_train_timesteps).long()
        timesteps = self.noise_scheduler_copy.timesteps[indices].to(device=latents.device)

        sigmas = self.get_sigmas(timesteps, n_dim=latents.ndim, dtype=latents.dtype)
        noisy_model_input = (1.0 - sigmas) * latents + sigmas * noise


        bs, c, t,h, w = latents.shape
        # if len(noisy_model_input.shape)<5:
        #     noisy_model_input = noisy_model_input.unsqueeze(1)


        # noisy_model_input = noisy_model_input.permute(0, 2, 1, 3, 4)

        noisy_model_input_unpacked = QwenImagePipeline._pack_latents(
                noisy_model_input,
                batch_size=noisy_model_input.shape[0],
                num_channels_latents=noisy_model_input.shape[1],
                height=noisy_model_input.shape[3],
                width=noisy_model_input.shape[4],
            )


        
        image_size =  images.shape[2::]
        height, width = image_size
        
        img_shapes = [[(1, height // self.vae_scale_factor // 2, width // self.vae_scale_factor // 2)]] * bsz
        noisy_model_input_unpacked = noisy_model_input_unpacked.to(mllm_embeddings.dtype)

        model_pred = self._run_dit(
            hidden_states=noisy_model_input_unpacked,
            encoder_hidden_states=mllm_embeddings,
            encoder_hidden_states_mask=mllm_embeddings_mask,
            timestep=timesteps / 1000,
            img_shapes=img_shapes,
            txt_seq_lens=mllm_embeddings_mask.sum(dim=1).tolist(),
        )
        model_pred = QwenImagePipeline._unpack_latents(
            model_pred, height, width, self.vae_scale_factor
        )
       
        weighting = compute_loss_weighting_for_sd3(weighting_scheme=None, sigmas=sigmas)

        target = noise - latents
        
        # if len(model_pred.shape)!=4:
        #     model_pred = model_pred.unsqueeze(2)
        # loss = torch.mean(
        #             (weighting.float() * (model_pred.float() - target.float()) ** 2).reshape(target.shape[0], -1),
        #             1,
        #         )
        diff = model_pred - target            # 同 dtype（bf16）
        loss = diff.pow(2).flatten(1).mean(dim=1).mean()
        # loss = loss.mean()

        losses = {"loss_flow_match": loss}

        return losses

    def forward(self, samples: List[TrainingSample]) -> Dict[str, torch.Tensor]:
        """
        Args:
            samples: a list of TrainingSample.

        Returns:
            the loss dict, a Dict[str, Tensor].
        """
        assert self.training
        if self.preprocess is not None:
            samples = self.preprocess(samples)

        dtype = torch.bfloat16
        # TODO：这里暂时假设各sample的图像尺寸是一样的，后面再加pad_and_batch.
        try:
            images = torch.stack([x.image.to(dtype=dtype, device=self.device) for x in samples])
            prompts = [x.prompt for x in samples]
        except Exception as e:
            print(e)
            print([x.image_url for x in samples])
            images = torch.stack([samples[0].image.to(dtype=dtype, device=self.device) for _ in range(len(samples))])
            prompts = [samples[0].prompt for _ in range(len(samples))]
        # cond_images = torch.stack([x.cond_image.to(dtype=dtype, device=self.device) for x in samples]) 

        

        # if self.mllm is None:
        #     self.mllm = self.text_embed_gen

        with torch.no_grad(), self._ensure_text_encoder_on_device():
            # pil_images = [transforms.functional.to_tensor(sample.image_pil) for sample in samples]
            # if pil_images[0] is not None:
            #     mllm_embeddings, mllm_embeddings_mask = self.text_encoding_pipeline(
            #         prompt=prompts, pil_images,max_sequence_length=self.max_sequence_length
            #     )
            # else:
            mllm_embeddings, mllm_embeddings_mask = self.text_encoding_pipeline.encode_prompt(
                    prompt=prompts,max_sequence_length=self.max_sequence_length
                )

            mllm_embeddings = mllm_embeddings.to(device=images.device)
            mllm_embeddings_mask = mllm_embeddings_mask.to(device=images.device)

        # inpainting/outpainting data.
        if samples[0].mask is not None:
            masks = torch.stack([x.mask.to(device=self.device, dtype=dtype) for x in samples])
        else:
            masks = None

        loss_dict = self._train(
            images,
            mllm_embeddings=mllm_embeddings,
            mllm_embeddings_mask=mllm_embeddings_mask,
            masks=masks,
        )

        return loss_dict



class SpaGDiTBaseTrainingModel(QwenImageBaseTrainingModel):
    """
    显式构造 img_ids + txt_ids；
    DiT 有额外的 position_loss
    """
    def __init__(self,pretrained_model_path,tokenizer,*args, **kwargs):
        """
        初始化函数。通过 super() 调用父类的构造函数，并增加新的参数。
        注意：必须在 super().__init__ 之前设置 skip_text_encoding_pipeline=True，
        否则父类会先用 QwenImagePipeline 构造一次 pipeline，然后被这里再覆盖一次，
        造成无谓的开销。
        """
        kwargs["skip_text_encoding_pipeline"] = True
        super().__init__(pretrained_model_path,tokenizer,*args, **kwargs)

        self.text_encoding_pipeline = self._build_text_encoding_pipeline(
            SpaGDiTConditionerPipeline,
            text_encoder=self.text_encoder,
            tokenizer=tokenizer,
        )

    def align_text_positions_to_image_grid_sqr(
        self,
        text_embeds: Tensor, 
        text_positions: List[List[List[float]]], 
        img_ids: Tensor,
        device: torch.device, 
        dtype: torch.dtype
    ) -> Tensor:
        """
        根据【相对坐标】和【图像位置编码】，生成与图像对齐的文本位置编码。

        此函数执行以下关键步骤：
        1. 从 img_ids (bs, N, 3) 中推断出图像网格的尺寸 (grid_h, grid_w)。
        2. 将输入的文本相对坐标 [rel_x, rel_y] 乘以网格尺寸，转换为网格坐标。
        3. 创建一个形状为 (bs, seq_len, 3) 的张量，其中通道1和2填充Y和X的网格坐标。

        Args:
            text_embeds (Tensor): 文本嵌入张量 (bs, seq_len, hidden_size)。
            text_positions (List[List[List[float]]]): 文本token的【相对坐标】列表 [x, y]。
            img_ids (Tensor): 图像位置编码张量 (bs, N, 3)，用于推断坐标系范围。
            device: 目标张量所在的设备。
            dtype: 目标张量的数据类型。

        Returns:
            Tensor: 与图像网格对齐的文本位置编码张量 (bs, seq_len, 3)。
        """
        import math
        # 1. 从输入中获取 batch_size 和 文本序列长度
        bs, text_seq_len, _ = text_embeds.shape
        
        # --- 核心修改：从 img_ids 推断网格尺寸 ---
        _bs, num_patches, _ = img_ids.shape
        grid_size_flat = int(math.sqrt(num_patches))
        
        # 安全性检查，确保图像块总数 N 是一个完美的平方数
        assert grid_size_flat * grid_size_flat == num_patches, \
            f"图像块的总数 ({num_patches}) 必须是一个完美的平方数。"
        
        grid_h = grid_w = grid_size_flat

        # 2. 将输入的 Python 相对坐标列表转换为 PyTorch 张量
        ## NOTE 确保截断640之前
        text_positions = [sub_postion[:640] for sub_postion in text_positions]
        text_positions_relative_tensor = torch.tensor(text_positions, device=device, dtype=dtype)
        
        # 3. 将相对坐标转换为绝对网格坐标
        # 创建一个 [grid_w, grid_h] 的张量用于广播乘法
        grid_dimensions = torch.tensor([grid_w, grid_h], device=device, dtype=dtype)
        # 乘以 grid_dimensions: [rel_x, rel_y] * [grid_w, grid_h] -> [abs_grid_x, abs_grid_y]
        grid_positions = (text_positions_relative_tensor * grid_dimensions)

        # 4. 初始化一个全零的目标张量
        text_ids = torch.zeros(bs, text_seq_len, 3, device=device, dtype=dtype)
        
        # 5. 将计算出的【网格坐标】填充到 text_ids 的相应通道中
        # grid_positions 的形状是 (bs, seq_len, 2)，其中 [..., 0] 是 grid_x, [..., 1] 是 grid_y
        
        # 将 网格Y 坐标 填充到 text_ids 的第1个通道
        text_ids[..., 1] = grid_positions[..., 1]
        
        # 将 网格X 坐标 填充到 text_ids 的第2个通道
        text_ids[..., 2] = grid_positions[..., 0]
        
        return text_ids
    

    def align_text_positions_to_image_grid(
        self,
        text_embeds: torch.Tensor,
        text_positions: List[List[List[float]]],
        img_ids: torch.Tensor,  # ← 保留这个参数
        device: torch.device,
        dtype: torch.dtype,
        clamp: bool = True,
    ) -> torch.Tensor:
        """
        改进版本：结合两种方法的优点
        
        Args:
            text_embeds: (bs, seq_len, hidden_size)
            text_positions: 相对坐标 [x, y]，范围 [0, 1]
            img_ids: (bs, num_patches, 3)，从模型实际使用的网格生成
            clamp: 是否限制坐标范围
        
        Returns:
            text_ids: (bs, seq_len, 3)
        """
        bs, text_seq_len, _ = text_embeds.shape
        
        # ========== 方法1：从 img_ids 推断（更安全）==========
        img_ids_first = img_ids[0]  # (num_patches, 3)
        
        # 推断网格尺寸
        max_y = img_ids_first[:, 1].max().item()
        max_x = img_ids_first[:, 2].max().item()
        min_y = img_ids_first[:, 1].min().item()
        min_x = img_ids_first[:, 2].min().item()
        
        grid_h = int(max_y - min_y + 1)
        grid_w = int(max_x - min_x + 1)
        
        # 验证网格的完整性
        expected_patches = grid_h * grid_w
        actual_patches = img_ids.shape[1]
        
        if expected_patches != actual_patches:
            print(f"[WARNING] 网格可能不完整: 推断{grid_h}x{grid_w}={expected_patches}, 实际{actual_patches}")
        
        # ========== 转换文本位置 ==========
        # 截断到最大序列长度
        max_len = min(text_seq_len, 640)
        text_positions_truncated = [pos[:max_len] for pos in text_positions]
        
        # 转换为张量 (bs, max_len, 2)
        text_positions_tensor = torch.tensor(
            text_positions_truncated,
            device=device,
            dtype=dtype
        )
        
        # 相对坐标 [0, 1] → 绝对坐标 [min, max]
        # 注意：使用连续坐标，不要离散化
        grid_y = min_y + text_positions_tensor[..., 1] * (max_y - min_y)
        grid_x = min_x + text_positions_tensor[..., 0] * (max_x - min_x)
        
        # ========== 边界处理 ==========
        if clamp:
            grid_y = torch.clamp(grid_y, min_y, max_y)
            grid_x = torch.clamp(grid_x, min_x, max_x)
        
        # ========== 构建输出 ==========
        text_ids = torch.zeros(bs, text_seq_len, 3, device=device, dtype=dtype)
        
        # 填充实际有位置的部分
        text_ids[:, :max_len, 0] = 0  # 时间维度（单帧为0）
        text_ids[:, :max_len, 1] = grid_y
        text_ids[:, :max_len, 2] = grid_x
        
        # 剩余部分保持为0（padding）
        
        return text_ids

    def _train( 
        self,
        images: Tensor,
        mllm_embeddings=None,
        mllm_embeddings_mask=None,
        text_embeds=None,
        pooled_text_embeds=None,
        masks=None,
        cond_images=None,
        txt_postion_lists=None
    ) -> Dict[str, Tensor]:

        dtype = images.dtype

        with torch.no_grad():
            if len(images.shape) == 4:
                latents = self._encode_image(images.unsqueeze(2))

        # Sample noise that we'll add to the latents
        noise = torch.randn_like(latents)
        bsz = latents.shape[0]

        u = compute_density_for_timestep_sampling(
                weighting_scheme=None,
                batch_size=bsz,
                logit_mean=0.0,
                logit_std=1.0,
                mode_scale=1.29,
            )
        indices = (u * self.noise_scheduler_copy.config.num_train_timesteps).long()
        timesteps = self.noise_scheduler_copy.timesteps[indices].to(device=latents.device)

        sigmas = self.get_sigmas(timesteps, n_dim=latents.ndim, dtype=latents.dtype)
        noisy_model_input = (1.0 - sigmas) * latents + sigmas * noise


        bs, c, t,h, w = latents.shape
        # if len(noisy_model_input.shape)<5:
        #     noisy_model_input = noisy_model_input.unsqueeze(1)


        # noisy_model_input = noisy_model_input.permute(0, 2, 1, 3, 4)

        noisy_model_input_unpacked = QwenImagePipeline._pack_latents(
                noisy_model_input, # bs,16, 1, h/8, w/8
                batch_size=noisy_model_input.shape[0],
                num_channels_latents=noisy_model_input.shape[1],
                height=noisy_model_input.shape[3],
                width=noisy_model_input.shape[4],
            )  # bs,(h/8* w/8)//4,16*4


        
        image_size =  images.shape[2::]
        height, width = image_size
        
        img_shapes = [[(1, height // self.vae_scale_factor // 2, width // self.vae_scale_factor // 2)]] * bsz
        noisy_model_input_unpacked = noisy_model_input_unpacked.to(mllm_embeddings.dtype)






        ## prepare index text
        start_h = start_w = 0
        img_ids = torch.zeros((h // 2, w // 2, 3), device=latents.device)
        img_ids[..., 1] = img_ids[..., 1] + torch.arange(start_h, start_h + h // 2, device=latents.device)[:, None]
        img_ids[..., 2] = img_ids[..., 2] + torch.arange(start_w, start_w + w // 2, device=latents.device)[None, :]
        img_ids = repeat(img_ids, "h w c -> b (h w) c", b=bs)
        txt_ids = self.align_text_positions_to_image_grid(mllm_embeddings, 
                                                          txt_postion_lists, 
                                                          img_ids,
                                                            latents.device, 
                                                            dtype,
                                                            # img_id_shape=[bs,h // 2,w // 2]
                                                            )
        # txt_ids = self.align_text_positions_to_image_grid(txt_position_lists=txt_postion_lists,
        # img_height=h//2,
        # img_width=w//2,)

        model_pred = self._run_dit(
            hidden_states=noisy_model_input_unpacked,
            encoder_hidden_states=mllm_embeddings,
            encoder_hidden_states_mask=mllm_embeddings_mask,
            timestep=timesteps / 1000,
            img_shapes=img_shapes,
            txt_seq_lens=mllm_embeddings_mask.sum(dim=1).tolist(),
            txt_ids=txt_ids.to(dtype),
            img_ids=img_ids.to(dtype),
        )
        model_pred = QwenImagePipeline._unpack_latents(
            model_pred, height, width, self.vae_scale_factor
        )
       
        weighting = compute_loss_weighting_for_sd3(weighting_scheme=None, sigmas=sigmas)

        target = noise - latents
        
        # if len(model_pred.shape)!=4:
        #     model_pred = model_pred.unsqueeze(2)
        # loss = torch.mean(
        #             (weighting.float() * (model_pred.float() - target.float()) ** 2).reshape(target.shape[0], -1),
        #             1,
        #         )
        diff = model_pred - target            # 同 dtype（bf16）
        loss = diff.pow(2).flatten(1).mean(dim=1).mean()
        # loss = loss.mean()


        position_weight = self.get_position_weight(txt_postion_lists, 
                                                   image_height=h, image_width=w,window_size=h//5,
                                                   device=model_pred.device)
        position_weight = position_weight.repeat(1, model_pred.shape[1], 1, 1).unsqueeze(2)
        position_loss = torch.mean(
                    (position_weight.float() * (model_pred.float() - target.float()) ** 2).reshape(target.shape[0], -1),
                    1,
                )
        position_loss=position_loss.mean()
        losses = {"loss_flow_match": loss,"position_loss":position_loss}

        return losses

    def get_position_weight(self, txt_position_lists, 
                            image_height=512, image_width=512, window_size=20,
                            device=None):
        """
        根据文本位置信息生成位置权重mask
        
        Args:
            txt_position_lists: defaultdict包含字符和其对应的相对位置
            image_height: 图像高度
            image_width: 图像宽度
            window_size: 以位置为中心的方块大小 (default: 20x20)
        
        Returns:
            mask: [batch_size, 1, height, width] 的tensor，有位置编码的位置中心20x20设为1，其余为0
        """
        # 初始化mask，假设batch_size为1，可根据实际调整

        mask = torch.zeros(len(txt_position_lists), 1, image_height, image_width,device=device)
        
        half_window = window_size // 2
        
        # 遍历所有字符和位置信息
        for id,txt_position_list in enumerate(txt_position_lists):
            for rel_position in txt_position_list:
                    # rel_position是[x_rel, y_rel]，范围在[0, 1]
                    x_rel, y_rel = rel_position
                    
                    # 转换为像素坐标
                    x_pixel = int(x_rel * image_width)
                    y_pixel = int(y_rel * image_height)
                    
                    # 计算窗口边界
                    x_start = max(0, x_pixel - half_window)
                    x_end = min(image_width, x_pixel + half_window)
                    y_start = max(0, y_pixel - half_window)
                    y_end = min(image_height, y_pixel + half_window)
                    
                    # 在mask上设置对应区域为1
                    mask[id, 0, y_start:y_end, x_start:x_end] = 1
        
        return mask
    def forward(self, samples: List[TrainingSample]) -> Dict[str, torch.Tensor]:
        """
        Args:
            samples: a list of TrainingSample.

        Returns:
            the loss dict, a Dict[str, Tensor].
        """
        assert self.training
        if self.preprocess is not None:
            samples = self.preprocess(samples)

        dtype = torch.bfloat16
        # TODO：这里暂时假设各sample的图像尺寸是一样的，后面再加pad_and_batch.
        try:
            images = torch.stack([x.image.to(dtype=dtype, device=self.device) for x in samples])
            text_position = [x.text_position for x in samples]
        # cond_images = torch.stack([x.cond_image.to(dtype=dtype, device=self.device) for x in samples]) 
            prompts = [x.prompt for x in samples]

        except Exception as e:
            print(e)
            print([x.image_url for x in samples])
            images = torch.stack([samples[0].image.to(dtype=dtype, device=self.device) for _ in range(len(samples))])
            text_position = [samples[0].text_position for _ in range(len(samples))]
            prompts = [samples[0].prompt for _ in range(len(samples))]
        # cond_images = torch.stack([x.cond_image.to(dtype=dtype, device=self.device) for x in samples]) 



        # if self.mllm is None:
        #     self.mllm = self.text_embed_gen

        with torch.no_grad(), self._ensure_text_encoder_on_device():
            # pil_images = [transforms.functional.to_tensor(sample.image_pil) for sample in samples]
            # if pil_images[0] is not None:
            #     mllm_embeddings, mllm_embeddings_mask = self.text_encoding_pipeline(
            #         prompt=prompts, pil_images,max_sequence_length=self.max_sequence_length
            #     )
            # else:
            mllm_embeddings, mllm_embeddings_mask, txt_postion_lists = self.text_encoding_pipeline.encode_prompt(
                    prompt=prompts,max_sequence_length=640,text_position=text_position
                )

            mllm_embeddings = mllm_embeddings.to(device=images.device)
            mllm_embeddings_mask = mllm_embeddings_mask.to(device=images.device)

        # inpainting/outpainting data.
        if samples[0].mask is not None:
            masks = torch.stack([x.mask.to(device=self.device, dtype=dtype) for x in samples])
        else:
            masks = None

        loss_dict = self._train(
            images,
            mllm_embeddings=mllm_embeddings,
            mllm_embeddings_mask=mllm_embeddings_mask,
            masks=masks,
            txt_postion_lists=txt_postion_lists,
        )

        return loss_dict


class SpaGDiTTrainingModel(SpaGDiTBaseTrainingModel):
    """
    相比V2
    text encoding pipeline 的内部行为由data_type 控制, 包括text,obj,obj_COCO等
    """
    def __init__(self,pretrained_model_path,tokenizer,data_type="text",*args, **kwargs):
        """
        初始化函数。通过 super() 调用父类的构造函数，并增加新的参数。
        注意：必须在 super().__init__ 之前设置 skip_text_encoding_pipeline=True，
        让最顶层的 QwenImageBaseTrainingModel 不要先构造一次再被这里覆盖。
        """
        kwargs["skip_text_encoding_pipeline"] = True
        super().__init__(pretrained_model_path,tokenizer,*args, **kwargs)

        # 重新用支持 data_type 参数的方式构造
        self.text_encoding_pipeline = self._build_text_encoding_pipeline(
            SpaGDiTConditionerPipeline,
            text_encoder=self.text_encoder,
            tokenizer=tokenizer,
            data_type=data_type,
        )
    def _train( 
        self,
        images: Tensor,
        mllm_embeddings=None,
        mllm_embeddings_mask=None,
        text_embeds=None,
        pooled_text_embeds=None,
        masks=None,
        cond_images=None,
        txt_postion_lists=None
    ) -> Dict[str, Tensor]:

        dtype = images.dtype

        with torch.no_grad():
            if len(images.shape) == 4:
                latents = self._encode_image(images.unsqueeze(2))

        # Sample noise that we'll add to the latents
        noise = torch.randn_like(latents)
        bsz = latents.shape[0]

        u = compute_density_for_timestep_sampling(
                weighting_scheme=None,
                batch_size=bsz,
                logit_mean=0.0,
                logit_std=1.0,
                mode_scale=1.29,
            )
        indices = (u * self.noise_scheduler_copy.config.num_train_timesteps).long()
        timesteps = self.noise_scheduler_copy.timesteps[indices].to(device=latents.device)

        sigmas = self.get_sigmas(timesteps, n_dim=latents.ndim, dtype=latents.dtype)
        noisy_model_input = (1.0 - sigmas) * latents + sigmas * noise


        bs, c, t,h, w = latents.shape
        # if len(noisy_model_input.shape)<5:
        #     noisy_model_input = noisy_model_input.unsqueeze(1)


        # noisy_model_input = noisy_model_input.permute(0, 2, 1, 3, 4)

        noisy_model_input_unpacked = QwenImagePipeline._pack_latents(
                noisy_model_input, # bs,16, 1, h/8, w/8
                batch_size=noisy_model_input.shape[0],
                num_channels_latents=noisy_model_input.shape[1],
                height=noisy_model_input.shape[3],
                width=noisy_model_input.shape[4],
            )  # bs,(h/8* w/8)//4,16*4


        
        image_size =  images.shape[2::]
        height, width = image_size
        
        img_shapes = [[(1, height // self.vae_scale_factor // 2, width // self.vae_scale_factor // 2)]] * bsz
        noisy_model_input_unpacked = noisy_model_input_unpacked.to(mllm_embeddings.dtype)


        model_pred = self.dit(
                    hidden_states=noisy_model_input_unpacked,
                    encoder_hidden_states=mllm_embeddings,
                    encoder_hidden_states_mask=mllm_embeddings_mask,
                    timestep=timesteps / 1000,
                    img_shapes=img_shapes,
                    txt_seq_lens=mllm_embeddings_mask.sum(dim=1).tolist(),
                    return_dict=False,
                    txt_ids=txt_postion_lists,
                )[0]
        model_pred = QwenImagePipeline._unpack_latents(
            model_pred, height, width, self.vae_scale_factor
        )
       
        weighting = compute_loss_weighting_for_sd3(weighting_scheme=None, sigmas=sigmas)

        target = noise - latents
        
        # if len(model_pred.shape)!=4:
        #     model_pred = model_pred.unsqueeze(2)
        # loss = torch.mean(
        #             (weighting.float() * (model_pred.float() - target.float()) ** 2).reshape(target.shape[0], -1),
        #             1,
        #         )
        # loss = loss.mean()
        diff = model_pred - target            # 同 dtype（bf16）
        loss = diff.pow(2).flatten(1).mean(dim=1).mean()
        losses = {"loss_flow_match": loss}

        return losses

