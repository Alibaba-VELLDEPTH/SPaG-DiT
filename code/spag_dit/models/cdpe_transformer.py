
import functools
import math
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from spag_dit.models.qwen_transformer import QwenImageTransformer2DModel, QwenEmbedRope
from diffusers.configuration_utils import ConfigMixin, register_to_config
import matplotlib.pyplot as plt

def visualize_txt_freqs(txt_freqs, name="txt_freqs", save_path="txt_freqs.png"):
    """
    专门可视化文本位置编码频率
    
    Args:
        txt_freqs: torch.Tensor, shape [seq_len, embedding_dim]
        name: str, 变量名称
        save_path: str, 保存路径
    """
    if len(txt_freqs.shape[0]) > 2:
        txt_freqs = txt_freqs[0]

    if isinstance(txt_freqs, torch.Tensor):
        txt_freqs_np = txt_freqs.detach().cpu()
        # 处理复数类型 - 取模（幅度）
        if torch.is_complex(txt_freqs_np):
            txt_freqs_np = torch.abs(txt_freqs_np)
        txt_freqs_np = txt_freqs_np.numpy()
    else:
        txt_freqs_np = txt_freqs
        # 处理 numpy 复数
        if txt_freqs_np.dtype in [complex, 'complex64', 'complex128']:
            txt_freqs_np = np.abs(txt_freqs_np)
    
    seq_len, emb_dim = txt_freqs_np.shape
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(f'{name} | Shape: {txt_freqs_np.shape}', fontsize=14, fontweight='bold')
    
    # 1. 完整热力图
    ax = axes[0, 0]
    im = ax.imshow(txt_freqs_np, aspect='auto', cmap='viridis')
    ax.set_title('Complete RoPE Frequencies (Magnitude)')
    ax.set_xlabel('Embedding Dimension')
    ax.set_ylabel('Sequence Position')
    plt.colorbar(im, ax=ax)
    
    # 2. 频率强度分布（按维度）
    ax = axes[0, 1]
    ax.plot(txt_freqs_np.mean(axis=0), label='Mean', linewidth=2)
    ax.plot(txt_freqs_np.max(axis=0), label='Max', linewidth=2, alpha=0.7)
    ax.plot(txt_freqs_np.min(axis=0), label='Min', linewidth=2, alpha=0.7)
    ax.set_title('Frequency Magnitude by Dimension')
    ax.set_xlabel('Dimension')
    ax.set_ylabel('Value')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 3. 不同位置的编码向量
    ax = axes[1, 0]
    positions = [0, seq_len//4, seq_len//2, seq_len-1]
    for pos in positions:
        ax.plot(txt_freqs_np[pos, :], label=f'Pos {pos}', alpha=0.7, linewidth=1.5)
    ax.set_title('Encoding Vectors at Different Positions')
    ax.set_xlabel('Dimension')
    ax.set_ylabel('Value')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 4. 统计信息
    ax = axes[1, 1]
    ax.axis('off')
    stats_text = f"""
    Sequence Length: {seq_len}
    Embedding Dim: {emb_dim}
    Data Type: {txt_freqs_np.dtype}
    
    Value Statistics:
    • Mean: {txt_freqs_np.mean():.4f}
    • Std: {txt_freqs_np.std():.4f}
    • Min: {txt_freqs_np.min():.4f}
    • Max: {txt_freqs_np.max():.4f}
    
    Per-Position Mean:
    • Min: {txt_freqs_np.mean(axis=1).min():.4f}
    • Max: {txt_freqs_np.mean(axis=1).max():.4f}
    
    Per-Dimension Mean:
    • Min: {txt_freqs_np.mean(axis=0).min():.4f}
    • Max: {txt_freqs_np.mean(axis=0).max():.4f}
    """
    ax.text(0.1, 0.5, stats_text, fontfamily='monospace', fontsize=10,
            verticalalignment='center', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"✓ Saved txt_freqs visualization to {save_path}")


class CDPERoPEEmbedder(QwenEmbedRope):
    def __init__(self, theta: int, axes_dim: List[int], scale_rope=False,position_weight=10.0):
        super().__init__(theta,axes_dim, scale_rope)
        self.position_weight = position_weight
 
    def forward(self, video_fhw, txt_seq_lens, txt_ids=None, img_ids=None, device=None):
        """
        Args:
            video_fhw: [frame, height, width] 视频形状
            txt_seq_lens: [bs] 文本长度列表
            txt_ids: List[List[[x, y]]] 文本位置先验，shape: [bs, seq_len, 2]
                     其中 [0, 0] 表示无位置先验
            img_ids: 图像ID（保留参数）
            device: 设备
        """
        if self.pos_freqs.device != device:
            self.pos_freqs = self.pos_freqs.to(device)
            self.neg_freqs = self.neg_freqs.to(device)

        if isinstance(video_fhw, list):
            video_fhw = video_fhw[0]
        if not isinstance(video_fhw, list):
            video_fhw = [video_fhw]

        # 计算视频频率编码（保持不变）
        vid_freqs = []
        max_vid_index = 0
        for idx, fhw in enumerate(video_fhw):
            frame, height, width = fhw
            rope_key = f"{idx}_{height}_{width}"

            if not torch.compiler.is_compiling():
                if rope_key not in self.rope_cache:
                    self.rope_cache[rope_key] = self._compute_video_freqs(frame, height, width, idx)
                video_freq = self.rope_cache[rope_key]
            else:
                video_freq = self._compute_video_freqs(frame, height, width, idx)
            video_freq = video_freq.to(device)
            vid_freqs.append(video_freq)

            if self.scale_rope:
                max_vid_index = max(height // 2, width // 2, max_vid_index)
            else:
                max_vid_index = max(height, width, max_vid_index)

        vid_freqs = torch.cat(vid_freqs, dim=0)

        # 计算文本频率编码（加权融合位置先验）
        if txt_ids is not None:
            txt_freqs = self._compute_text_freqs_weighted(
                txt_ids, txt_seq_lens, video_fhw, max_vid_index, device
            )
        else:
            # 回退到原始编码
            max_len = max(txt_seq_lens)
            txt_freqs = self.pos_freqs[max_vid_index : max_vid_index + max_len, ...]

        return vid_freqs, txt_freqs

    def _compute_text_freqs_weighted(self, txt_ids, txt_seq_lens, video_fhw, max_vid_index, device):
        """
        使用加权方式融合位置先验和对角编码
        保持序列顺序的同时，注入空间位置信息
        
        Args:
            txt_ids: List[List[[x, y]]] 或 Tensor [bs, max_seq_len, 2]
            txt_seq_lens: List[int] 每个样本的实际文本长度
            video_fhw: List[[frame, height, width]]
            max_vid_index: 视频索引偏移
            device: 设备
        """
        # 获取视频尺寸
        frame, height, width = video_fhw[0]
        
        # 转换txt_ids为tensor
        if isinstance(txt_ids, list):
            max_len = max(txt_seq_lens)
            bs = len(txt_ids)
            txt_ids_tensor = torch.zeros(bs, max_len, 2, device=device)
            for i, ids in enumerate(txt_ids):
                for j, pos in enumerate(ids[:txt_seq_lens[i]]):
                    txt_ids_tensor[i, j] = torch.tensor(pos, device=device)
        else:
            txt_ids_tensor = txt_ids.to(device)
            bs, max_len = txt_ids_tensor.shape[:2]
        
        # 分割频率到三个轴
        axes_split = [x // 2 for x in self.axes_dim]
        
        txt_freqs_list = []
        
        for b in range(bs):
            batch_freqs = []
            for t in range(txt_seq_lens[b]):
                # 基础对角编码索引（保持序列顺序）
                base_idx = max_vid_index + t
                
                x_ratio, y_ratio = txt_ids_tensor[b, t]
                
                # 判断是否有位置先验
                if x_ratio == 0 and y_ratio == 0:
                    # 无先验：直接使用对角编码
                    freq = self.pos_freqs[base_idx]
                else:
                    # 有先验：加权融合
                    freq = self._weighted_position_encoding(
                        base_idx, x_ratio, y_ratio, 
                        frame, height, width, axes_split
                    )
                
                batch_freqs.append(freq)
            
            # 转换为tensor
            batch_freqs_tensor = torch.stack(batch_freqs, dim=0)  # [seq_len, freq_dim]
            
            # 填充到max_len（使用标准对角编码填充）
            if txt_seq_lens[b] < max_len:
                padding = self.pos_freqs[
                    max_vid_index + txt_seq_lens[b] : max_vid_index + max_len
                ]
                batch_freqs_tensor = torch.cat([batch_freqs_tensor, padding], dim=0)
            
            txt_freqs_list.append(batch_freqs_tensor)
        
        txt_freqs = torch.stack(txt_freqs_list, dim=0) if bs > 1 else txt_freqs_list[0].unsqueeze(0)
        
        # 如果batch size为1，squeeze掉batch维度
        if bs == 1:
            txt_freqs = txt_freqs.squeeze(0)
        
        return txt_freqs

    # def _weighted_position_encoding(self, base_idx, x_ratio, y_ratio, 
    #                                 frame, height, width, axes_split):
    #     """
    #     加权位置编码：在保持对角编码的基础上，注入空间位置信息
        
    #     编码方案：
    #     - 第一个轴（frame）：保持base_idx（维持序列顺序）
    #     - 第二个轴（height）：base_idx + y_position_offset
    #     - 第三个轴（width）：base_idx + x_position_offset
        
    #     Args:
    #         base_idx: 基础对角索引
    #         x_ratio, y_ratio: 归一化位置 [0, 1]
    #         frame, height, width: 视频尺寸
    #         axes_split: 各轴的频率维度分割
    #     """
    #     # 计算位置偏移量
    #     y_offset = int(y_ratio * self.position_weight)
    #     x_offset = int(x_ratio * self.position_weight)
        
    #     # 获取各轴的频率
    #     # 第一轴：保持序列顺序
    #     idx_frame = base_idx
    #     freq_frame = self.rope_params(
    #         torch.tensor([idx_frame]),
    #         self.axes_dim[0],
    #         self.theta
    #     )
        
    #     # 第二轴：加入Y位置信息
    #     idx_height = base_idx + y_offset
    #     # 限制索引范围，避免越界
    #     idx_height = min(idx_height, self.pos_freqs.shape[0] - 1)
    #     freq_height = self.rope_params(
    #         torch.tensor([idx_height]),
    #         self.axes_dim[1],
    #         self.theta
    #     )
        
    #     # 第三轴：加入X位置信息
    #     idx_width = base_idx + x_offset
    #     idx_width = min(idx_width, self.pos_freqs.shape[0] - 1)
    #     freq_width = self.rope_params(
    #         torch.tensor([idx_width]),
    #         self.axes_dim[2],
    #         self.theta
    #     )
        
    #     # 拼接三个轴的频率
    #     freq = torch.cat([freq_frame, freq_height, freq_width], dim=-1).squeeze(0)
        
    #     return freq

    def _weighted_position_encoding(self, base_idx, x_ratio, y_ratio, 
                                       frame, height, width, axes_split):
        """
        加权位置编码的另一种实现：直接从预计算的频率中选择并组合
        这个版本计算效率更高
        
        Args:
            base_idx: 基础对角索引
            x_ratio, y_ratio: 归一化位置 [0, 1]
            frame, height, width: 视频尺寸
            axes_split: 各轴的频率维度分割
        """
        # 分割pos_freqs到三个轴
        freqs_split = self.pos_freqs.split(axes_split, dim=1)
        
        # 计算加权索引
        y_offset = int(y_ratio * self.position_weight)
        x_offset = int(x_ratio * self.position_weight)
        
        # 获取各轴频率（带边界检查）
        idx_frame = min(base_idx, self.pos_freqs.shape[0] - 1)
        idx_height = min(base_idx + y_offset, self.pos_freqs.shape[0] - 1)
        idx_width = min(base_idx + x_offset, self.pos_freqs.shape[0] - 1)
        
        freq_frame = freqs_split[0][idx_frame]
        freq_height = freqs_split[1][idx_height]
        freq_width = freqs_split[2][idx_width]
        
        # 拼接
        freq = torch.cat([freq_frame, freq_height, freq_width], dim=-1)
        
        return freq

class SpaGDiTTransformer2DModel(
    QwenImageTransformer2DModel
):
    """
    The Transformer model introduced in Qwen.

    Args:
        patch_size (`int`, defaults to `2`):
            Patch size to turn the input data into small patches.
        in_channels (`int`, defaults to `64`):
            The number of channels in the input.
        out_channels (`int`, *optional*, defaults to `None`):
            The number of channels in the output. If not specified, it defaults to `in_channels`.
        num_layers (`int`, defaults to `60`):
            The number of layers of dual stream DiT blocks to use.
        attention_head_dim (`int`, defaults to `128`):
            The number of dimensions to use for each attention head.
        num_attention_heads (`int`, defaults to `24`):
            The number of attention heads to use.
        joint_attention_dim (`int`, defaults to `3584`):
            The number of dimensions to use for the joint attention (embedding/channel dimension of
            `encoder_hidden_states`).
        guidance_embeds (`bool`, defaults to `False`):
            Whether to use guidance embeddings for guidance-distilled variant of the model.
        axes_dims_rope (`Tuple[int]`, defaults to `(16, 56, 56)`):
            The dimensions to use for the rotary positional embeddings.
    """

    _supports_gradient_checkpointing = True
    _no_split_modules = ["QwenImageTransformerBlock"]
    _skip_layerwise_casting_patterns = ["pos_embed", "norm"]
    _repeated_blocks = ["QwenImageTransformerBlock"]

    @register_to_config
    def __init__(
        self,
        patch_size: int = 2,
        in_channels: int = 64,
        out_channels: Optional[int] = 16,
        num_layers: int = 60,
        attention_head_dim: int = 128,
        num_attention_heads: int = 24,
        joint_attention_dim: int = 3584,
        guidance_embeds: bool = False,  # TODO: this should probably be removed
        axes_dims_rope: Tuple[int, int, int] = (16, 56, 56),
    ):
        super().__init__(       
            patch_size,
            in_channels,
            out_channels,
            num_layers,
            attention_head_dim,
            num_attention_heads,
            joint_attention_dim,
            guidance_embeds,  # TODO: this should probably be removed
            axes_dims_rope,
        )


        self.pos_embed = CDPERoPEEmbedder(theta=10000, axes_dim=list(axes_dims_rope), scale_rope=True)
