import os
import time
import json
import torch
from torch.utils.data import Dataset
from pathlib import Path
from PIL import Image, ImageDraw, ImageChops, ImageStat, ImageFont, ImageOps
import traceback
from torchvision import transforms
from torchvision.transforms import functional as F
import numpy as np
import random
import cv2
import requests
from io import BytesIO
from torch.utils.data import BatchSampler
import re
import math
from typing import List, Union
import itertools




def resize_image_with_padding(img, target_width, target_height, padding_color=(255, 255, 255)):
    """
    通过缩放和填充将图像调整到目标分辨率，同时保持原始宽高比。

    参数:
        img (PIL.Image.Image): 输入图像。
        target_width (int): 输出图像的目标宽度。
        target_height (int): 输出图像的目标高度。
        padding_color (tuple, optional): 用于填充的 RGB 颜色元组。
                                         默认为黑色 (0, 0, 0)。

    返回:
        PIL.Image.Image: 调整大小并填充后的图像对象。
                         如果发生错误则返回 None。
    """
    
    original_width, original_height = img.size
    target_ratio = target_width / target_height
    original_ratio = original_width / original_height

    if original_ratio > target_ratio:
        # 原始图像比目标宽高比更宽，按宽度缩放
        new_width = target_width
        new_height = int(new_width / original_ratio)
    else:
        # 原始图像比目标宽高比更高或相等，按高度缩放
        new_height = target_height
        new_width = int(new_height * original_ratio)

    # 缩放图像
    # Image.Resampling.LANCZOS 是一个高质量的下采样滤波器
    try:
        resized_img = img.resize((new_width, new_height), Image.Resampling.LANCZOS)
    except Exception as e:
        print(f"调整图像大小时出错: {e}")
        return None

    # 创建一个具有目标尺寸和填充色的新图像
    padded_img = Image.new("RGB", (target_width, target_height), padding_color)

    # 计算粘贴位置（居中）
    paste_x = (target_width - new_width) // 2
    paste_y = (target_height - new_height) // 2

    # 将缩放后的图像粘贴到新图像的中心
    padded_img.paste(resized_img, (paste_x, paste_y))

    return padded_img


def concat_images_resize_padding(image1: Image.Image, 
                                 image2: Image.Image, 
                                 target_width: int, 
                                 target_height: int, 
                                 padding_color=(255, 255, 255)) -> Image.Image:
    """
    将两个输入图像进行左右拼接，通过调整大小和填充，
    使得拼接后的图像具有指定的分辨率，同时尽可能不拉伸变形原始图像。

    Args:
        image1 (PIL.Image.Image): 第一个输入图像 (PIL Image 对象)。
        image2 (PIL.Image.Image): 第二个输入图像 (PIL Image 对象)。
        target_width (int): 目标输出图像的宽度。
        target_height (int): 目标输出图像的高度。
        padding_color (tuple): 用于填充的颜色，默认为透明黑色 (R, G, B, A) 或 (R,G,B)。
                               如果提供3个值，则假定为RGB；4个值则为RGBA。

    Returns:
        PIL.Image.Image: 处理后的拼接图像。
    """

    # 确定输出图像的模式 (RGB or RGBA)
    if len(padding_color) == 4:
        output_mode = 'RGBA'
    elif any(img.mode == 'RGBA' for img in [image1, image2]):
        output_mode = 'RGBA'
        if len(padding_color) == 3: # 如果是RGB颜色，补充Alpha通道
            padding_color = (*padding_color, 255)
    else:
        output_mode = 'RGB'
        if len(padding_color) == 4: # 如果是RGBA颜色但图像非RGBA，取RGB部分
             padding_color = padding_color[:3]


    # 转换图像到统一模式，以便处理透明度等
    img1 = image1.convert(output_mode)
    img2 = image2.convert(output_mode)

    # 1. 初始调整：使两个图像的高度都等于 target_height，并保持宽高比
    img1_aspect_ratio = img1.width / img1.height
    img2_aspect_ratio = img2.width / img2.height

    h1_resized = target_height
    w1_resized = int(img1_aspect_ratio * h1_resized)
    
    h2_resized = target_height
    w2_resized = int(img2_aspect_ratio * h2_resized)

    img1_resized = img1.resize((w1_resized, h1_resized), Image.Resampling.LANCZOS)
    img2_resized = img2.resize((w2_resized, h2_resized), Image.Resampling.LANCZOS)

    # 2. 计算当前拼接后的总宽度和高度
    current_combined_width = img1_resized.width + img2_resized.width
    current_height = target_height # 此时高度已经调整为 target_height

    # 3. 如果拼接后的总宽度超过目标宽度，则按比例缩小两个图像
    final_img1 = img1_resized
    final_img2 = img2_resized
    final_content_height = current_height

    if current_combined_width > target_width:
        scale_factor = target_width / current_combined_width
        
        final_w1 = int(img1_resized.width * scale_factor)
        final_h1 = int(img1_resized.height * scale_factor) # 高度也会相应缩小
        
        final_w2 = int(img2_resized.width * scale_factor)
        final_h2 = int(img2_resized.height * scale_factor) # 高度也会相应缩小

        final_img1 = img1_resized.resize((final_w1, final_h1), Image.Resampling.LANCZOS)
        final_img2 = img2_resized.resize((final_w2, final_h2), Image.Resampling.LANCZOS)
        
        # 更新拼接后内容的高度
        final_content_height = final_h1 # final_h1 和 final_h2 应该相等
        current_combined_width = final_img1.width + final_img2.width # 更新总宽度

    # 4. 创建目标分辨率的背景图
    output_image = Image.new(output_mode, (target_width, target_height), padding_color)

    # 5. 计算粘贴位置 (使拼接后的内容在画布上居中)
    # 水平方向上，内容块在画布上居中
    paste_x_offset = (target_width - current_combined_width) // 2
    # 垂直方向上，内容块在画布上居中
    paste_y_offset = (target_height - final_content_height) // 2
    
    # 6. 粘贴调整后的图像
    output_image.paste(final_img1, (paste_x_offset, paste_y_offset))
    output_image.paste(final_img2, (paste_x_offset + final_img1.width, paste_y_offset))
    
    return output_image


def read_image(url):
    headers = {
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Encoding": "br, gzip, deflate",
        "Accept-Language": "zh-cn",
        "Connection": "keep-alive",
        "Cache-Control": "max-age=0",
        "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/48.0.2564.116 Safari/537.36",
    }

    try:
        # url = urllib.parse.quote(url, safe=":/_")
        response = requests.get(url, timeout=2000, headers=headers)
        img = Image.open(BytesIO(response.content)) # .convert("RGB")
        return img
    except:
        head = ""
        url = head + url.replace(
            "", ""
        )
        pass
        return Image.open(url) # .convert("RGB")


def get_size_1024(origin_width, origin_height):
    PREFERRED_KONTEXT_RESOLUTIONS = [
        (672, 1568),
        (688, 1504),
        (720, 1456),
        (752, 1392),
        (800, 1328),
        (832, 1248),
        (880, 1184),
        (944, 1104),
        (1024, 1024),
        (1104, 944),
        (1184, 880),
        (1248, 832),
        (1328, 800),
        (1392, 752),
        (1456, 720),
        (1504, 688),
        (1568, 672),
    ]
    # 调整分辨率适配kontext预定义宽高比
    aspect_ratio = origin_width / origin_height
    _, image_width, image_height = min(
        (abs(aspect_ratio - w / h), w, h) for w, h in PREFERRED_KONTEXT_RESOLUTIONS
    )
    multiple_of = 32
    new_w = image_width // multiple_of * multiple_of
    new_h = image_height // multiple_of * multiple_of

    return (new_w, new_h)

def get_size_768(origin_width, origin_height):
    PREFERRED_KONTEXT_RESOLUTIONS_768 = [
    (503, 1173),    # 原始 (672, 1568) 的转换，面积 ≈ 590,019
    (519, 1136),    # 原始 (688, 1504) 的转换，面积 ≈ 589,584
    (540, 1092),    # 原始 (720, 1456) 的转换，面积 ≈ 589,680
    (564, 1045),    # 原始 (752, 1392) 的转换，面积 ≈ 589,380
    (596, 990),     # 原始 (800, 1328) 的转换，面积 ≈ 590,040
    (627, 940),     # 原始 (832, 1248) 的转换，面积 ≈ 589,380
    (662, 891),     # 原始 (880, 1184) 的转换，面积 ≈ 589,842
    (710, 830),     # 原始 (944, 1104) 的转换，面积 ≈ 589,300
    (768, 768),     # 原始 (1024, 1024) 的转换，面积 = 589,824
    (830, 710),     # 原始 (1104, 944) 的转换，面积 ≈ 589,300
    (891, 662),     # 原始 (1184, 880) 的转换，面积 ≈ 589,842
    (940, 627),     # 原始 (1248, 832) 的转换，面积 ≈ 589,380
    (990, 596),     # 原始 (1328, 800) 的转换，面积 ≈ 590,040
    (1045, 564),    # 原始 (1392, 752) 的转换，面积 ≈ 589,380
    (1092, 540),    # 原始 (1456, 720) 的转换，面积 ≈ 589,680
    (1136, 519),    # 原始 (1504, 688) 的转换，面积 ≈ 589,584
    (1173, 503),    # 原始 (1568, 672) 的转换，面积 ≈ 590,019
    ]

    # 调整分辨率适配kontext预定义宽高比
    aspect_ratio = origin_width / origin_height
    _, image_width, image_height = min(
        (abs(aspect_ratio - w / h), w, h) for w, h in PREFERRED_KONTEXT_RESOLUTIONS_768
    )
    multiple_of = 16
    new_w = image_width // multiple_of * multiple_of
    new_h = image_height // multiple_of * multiple_of

    return (new_w, new_h)


def get_size_512(origin_width, origin_height):
    PREFERRED_KONTEXT_RESOLUTIONS_512 = [
        (336, 784),     # 原始 (672, 1568) 的转换，面积 ≈ 263,424
        (344, 752),     # 原始 (688, 1504) 的转换，面积 ≈ 258,688
        (360, 728),     # 原始 (720, 1456) 的转换，面积 ≈ 262,080
        (376, 696),     # 原始 (752, 1392) 的转换，面积 ≈ 261,696
        (400, 664),     # 原始 (800, 1328) 的转换，面积 ≈ 265,600
        (416, 624),     # 原始 (832, 1248) 的转换，面积 ≈ 259,584
        (440, 592),     # 原始 (880, 1184) 的转换，面积 ≈ 260,480
        (472, 552),     # 原始 (944, 1104) 的转换，面积 ≈ 260,544
        (512, 512),     # 原始 (1024, 1024) 的转换，面积 = 262,144
        (552, 472),     # 原始 (1104, 944) 的转换，面积 ≈ 260,544
        (592, 440),     # 原始 (1184, 880) 的转换，面积 ≈ 260,480
        (624, 416),     # 原始 (1248, 832) 的转换，面积 ≈ 259,584
        (664, 400),     # 原始 (1328, 800) 的转换，面积 ≈ 265,600
        (696, 376),     # 原始 (1392, 752) 的转换，面积 ≈ 261,696
        (728, 360),     # 原始 (1456, 720) 的转换，面积 ≈ 262,080
        (752, 344),     # 原始 (1504, 688) 的转换，面积 ≈ 258,688
        (784, 336),     # 原始 (1568, 672) 的转换，面积 ≈ 263,424
    ]

    # 调整分辨率适配kontext预定义宽高比
    aspect_ratio = origin_width / origin_height
    _, image_width, image_height = min(
        (abs(aspect_ratio - w / h), w, h) for w, h in PREFERRED_KONTEXT_RESOLUTIONS_512
    )
    multiple_of = 16
    new_w = image_width // multiple_of * multiple_of
    new_h = image_height // multiple_of * multiple_of

    return (new_w, new_h)


class SizeBatchSampler(BatchSampler):
    def __init__(
        self,
        dataset,  # 修改：直接接收dataset对象而不是文件路径
        batch_size,
        drop_last,
        resolution=1024,
        shuffle=True
    ):
        super().__init__(sampler=None, batch_size=batch_size, drop_last=drop_last)
        
        self.shuffle = shuffle
        self.resolution = resolution
        self.dataset = dataset
        print(f"[SizeBatchSampler] Resolution: {self.resolution}")

        self.buckets = {}
        
        # 从dataset获取分箱信息
        print(f"[SizeBatchSampler] Building buckets from {len(dataset)} samples...")
        
        for index in range(len(dataset)):
            try:
                # 获取数据项和其bucket信息
                datum = dataset.get_raw_datum(index)
                bucket_key = dataset.sample_builder.get_bucket_key(datum)
                
                size_key, bucket_type = bucket_key
                task_type = datum.get("task_type", "TextToImage")
                
                if bucket_key not in self.buckets:
                    self.buckets[bucket_key] = {}
                if task_type not in self.buckets[bucket_key]:
                    self.buckets[bucket_key][task_type] = []
                
                self.buckets[bucket_key][task_type].append(index)
                
            except Exception as e:
                print(f"[Warning] Failed to process index {index}: {e}")
                continue
        
        print(f"Found {len(self.buckets)} unique buckets.")
        for bucket_key, task_dict in sorted(self.buckets.items(), key=lambda item: str(item[0])):
            size_info, bucket_type_info = bucket_key
            num_tasks, total_images = len(task_dict), sum(len(v) for v in task_dict.values())
            task_counts = {k: len(v) for k, v in task_dict.items()}
            print(
                f"  - Bucket (Size: {size_info}, Type: '{bucket_type_info}'): "
                f"{total_images} images, {num_tasks} task types. "
                f"Counts: {task_counts}"
            )
            if bucket_type_info == 'MixedTasks' and self.batch_size < num_tasks:
                print(
                    f"    [WARNING] Batch size ({self.batch_size}) is smaller than the number of task types ({num_tasks}) "
                    f"in this 'MixedTasks' bucket. Each batch will not contain all task types."
                )

        self.bucket_keys = list(self.buckets.keys())

    def _shuffle_buckets(self):
        if not self.shuffle: 
            return
        for bucket_key in self.bucket_keys:
            for task_type in self.buckets[bucket_key]:
                random.shuffle(self.buckets[bucket_key][task_type])

    def __iter__(self):
        self._shuffle_buckets()
        all_batches = []
        
        bucket_keys_shuffled = self.bucket_keys.copy()
        if self.shuffle:
            random.shuffle(bucket_keys_shuffled)

        for bucket_key in bucket_keys_shuffled:
            task_dict = self.buckets[bucket_key]
            indices_pool = {task: indices.copy() for task, indices in task_dict.items()}
            
            available_tasks = list(indices_pool.keys())
            
            if self.shuffle:
                random.shuffle(available_tasks)

            task_cycler = itertools.cycle(available_tasks)
            
            total_remaining = sum(len(indices) for indices in indices_pool.values())
            while total_remaining > 0:
                batch = []
                while len(batch) < self.batch_size and total_remaining > 0:
                    current_task = next(task_cycler)
                    if indices_pool[current_task]:
                        index = indices_pool[current_task].pop()
                        batch.append(index)
                        total_remaining -= 1
                    
                    if all(not indices for indices in indices_pool.values()):
                        break

                if batch:
                    if len(batch) == self.batch_size or not self.drop_last:
                        all_batches.append(batch)
        
        if self.shuffle:
            random.shuffle(all_batches)
        
        yield from all_batches

    def __len__(self):
        total_batches = 0
        for task_dict in self.buckets.values():
            total_images_in_bucket = sum(len(indices) for indices in task_dict.values())
            if self.drop_last:
                total_batches += total_images_in_bucket // self.batch_size
            else:
                total_batches += (total_images_in_bucket + self.batch_size - 1) // self.batch_size
        return total_batches