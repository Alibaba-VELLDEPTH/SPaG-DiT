import random
from typing import List

import numpy as np
import torch


class IntervalSampler:
    def __init__(self, intervals: List[int], weights: List[float], internal_sampler: str = "uniform"):
        assert len(intervals) >= 2
        assert len(intervals) == len(weights) + 1
        assert sum(weights) == 1.0
        self.intervals = intervals
        self.sample_weights = weights

        assert internal_sampler in ["uniform", "norm"]
        self.internal_sampler = internal_sampler

    def __call__(self):
        idx = np.random.choice(list(range(len(self.intervals) - 1)), p=self.sample_weights)
        idx = int(idx)
        if self.internal_sampler == "uniform":
            l = self.intervals[idx]
            r = self.intervals[idx + 1]
            t = l + (r - l) * np.random.rand()
        else:
            raise ValueError

        return t


def create_distribution(num_points, curvature=7.65, peak_height=2.0, center=0.5, device=None):
    """
    创建一个自定义的概率分布。

    参数:
    num_points: int，表示分布中的点数
    curvature: float，控制抛物线的曲率（默认值为 7.65）
    peak_height: float，控制抛物线的峰值高度（默认值为 2.0）
    center: float，分布的中心点（默认值为 0.5）
    device: torch.device，指定设备（如 'cuda' 或 'cpu'）

    返回:
    x: 时间步候选值，形状为 (num_points,)
    probabilities: 对应的概率密度，形状为 (num_points,)
    """
    # 定义概率分布的横轴范围 [0, 1]
    x = torch.linspace(0, 1, num_points, device=device)

    # 自定义概率密度函数（倒置抛物线）
    # 增大 curvature：抛物线变得更窄，峰值更高，概率密度集中在中心点附近。
    # 减小 curvature：抛物线变得更宽，峰值更低，概率密度分布更均匀。
    probabilities = -curvature * ((x - center) ** 2) + peak_height  # 抛物线公式，中心点为 0.5

    # 确保概率密度非负，并归一化为概率分布
    probabilities = probabilities.clamp(min=0)  # 将负值截断为 0
    probabilities /= probabilities.sum()  # 归一化，使总和为 1

    return x, probabilities


def sample_from_distribution(x, probabilities, num_samples, device=None):
    """
    从给定的概率分布中采样时间步。

    参数:
    x: 时间步候选值，形状为 (num_points,)
    probabilities: 对应的概率密度，形状为 (num_points,)
    num_samples: int，表示要采样的时间步数量
    device: torch.device，指定设备（如 'cuda' 或 'cpu'）

    返回:
    sampled_values: 采样的时间步，形状为 (num_samples,)
    """
    # Step 1: 计算累积分布函数（CDF）
    cdf = torch.cumsum(probabilities, dim=0)  # 累积求和，得到 CDF

    # Step 2: 生成均匀分布的随机数
    uniform_samples = torch.rand(num_samples, device=device)  # 生成 [0, 1) 区间的均匀随机数

    # Step 3: 使用 CDF 映射均匀随机数到时间步
    indices = torch.searchsorted(cdf, uniform_samples, right=True)  # 找到每个随机数对应的索引

    # Step 4: 获取对应的时间步值
    sampled_values = x[indices]  # 根据索引提取对应的时间步

    return sampled_values


class WXSampler:
    def __init__(
        self,
        num_points,
        curvature=7.65,
        peak_height=2.0,
        center=0.5,
    ):
        self.num_points = num_points
        self.curvature = curvature
        self.peak_height = peak_height
        self.center = center

    def __call__(self, num_samples: int, device=None) -> torch.Tensor:
        if device is None:
            device = torch.device("cpu")
        x, probabilities = create_distribution(
            self.num_points, curvature=self.curvature, peak_height=self.peak_height, center=self.center, device=device
        )
        timesteps = sample_from_distribution(x, probabilities, num_samples, device=device)
        return timesteps
