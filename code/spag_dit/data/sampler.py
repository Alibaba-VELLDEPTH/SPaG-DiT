import logging
import random

import numpy as np
import torch
from detectron2.utils.comm import shared_random_seed
from torch.utils.data import BatchSampler
from tqdm import tqdm

from .dataset import BaseDataset

logger = logging.getLogger(__name__)


def resize_shape(w, h, target_long_side=None, max_long_side=None):
    H = float(h)
    W = float(w)
    assert target_long_side is None or max_long_side is None
    if target_long_side is not None:
        k = float(target_long_side) / max(H, W)
        H *= k
        W *= k
    elif max_long_side is not None and max(H, W) > max_long_side:
        k = float(max_long_side) / max(H, W)
        H *= k
        W *= k

    H = int(np.round(H / 64.0)) * 64
    W = int(np.round(W / 64.0)) * 64

    return (W, H)


def resize_shape_random(
    w, h, min_short_side=512, max_short_side=768, max_long_side=768, random_generator: torch.Generator = None
):
    H = float(h)
    W = float(w)
    # 如果长边超过最大尺寸限制，则缩放到不超过限制
    if max(H, W) > max_long_side:
        k = float(max_long_side) / max(H, W)
        H *= k
        W *= k

    # short side在指定尺寸（默认为512到768）之间随机一个选取

    # 不允许小图放大成大图，所以限制max_short_side不超过图像short side.
    max_short_side = min(float(max_short_side), min(H, W))
    # 如果图像短边过小，小于min_short_side, 将min_short_side设为原图短边
    min_short_side = min(float(min_short_side), min(H, W))

    s = min_short_side
    size_candidates = []
    while s <= max_short_side:
        size_candidates.append(s)
        s += 64

    idx = torch.randint(0, len(size_candidates), (1,), generator=random_generator)[0].item()
    target_short_side = size_candidates[idx]
    k = float(target_short_side) / min(H, W)
    H *= k
    W *= k

    # 将宽高都round为64的倍数
    H = int(np.round(H / 64.0)) * 64
    W = int(np.round(W / 64.0)) * 64

    return W, H


class SizeBatchSampler(BatchSampler):
    def __init__(
        self,
        dataset: BaseDataset,
        shuffle,
        batch_size,
        drop_last,
        target_long_side=None,
        max_long_side=None,
        seed=None,
        pad_bucket_to_bs=False,
    ):
        self.dataset = dataset
        self.shuffle = shuffle
        self.batch_size = batch_size
        self.drop_last = drop_last
        self.target_long_side = target_long_side
        self.max_long_side = max_long_side
        self.size_to_indices = {}
        self.pad_bucket_to_bs = pad_bucket_to_bs
        self._divide()
        if seed is None:
            seed = shared_random_seed()
        self._generator = torch.Generator().manual_seed(seed)

    def _divide(self):

        for index, datum in tqdm(enumerate(self.dataset.annotation.data_list)):
            original_width, original_height = datum["width"], datum["height"]

            # reso, resized_size, ar_error = select_bucket(original_width, original_height)
            reso = resize_shape(original_width, original_height, self.target_long_side, self.max_long_side)

            if reso in self.size_to_indices:
                self.size_to_indices[reso].append(index)
            else:
                self.size_to_indices[reso] = [index]

        if self.pad_bucket_to_bs:
            for reso in list(self.size_to_indices.keys()):
                bucket_size = len(self.size_to_indices[reso])
                if bucket_size < self.batch_size:
                    padded_bucket_size = (bucket_size + self.batch_size - 1) // self.batch_size * self.batch_size
                    logger.info(f"Pad bucket of resolution {reso} from {bucket_size} to {padded_bucket_size}")
                    self.size_to_indices[reso] = (
                        self.size_to_indices[reso] + self.size_to_indices[reso][: (padded_bucket_size - bucket_size)]
                    )
        else:
            for reso in list(self.size_to_indices.keys()):
                if len(self.size_to_indices[reso]) < self.batch_size:
                    logger.warning(
                        f"Bucket size of resolution {reso} is {len(self.size_to_indices[reso])}, smaller than batch size {self.batch_size}, drop this bucket."
                    )
                    self.size_to_indices.pop(reso)

        for reso in self.size_to_indices:
            logger.info("bucket of resolution {} contains {} images.".format(reso, len(self.size_to_indices[reso])))

        self.keys = list(self.size_to_indices.keys())
        self.batches = []

        logger.info(f"Found {len(self.size_to_indices)} unique image sizes")
        logger.info(f"Keys: {self.keys}")

        min_size = min([len(v) for v in self.size_to_indices.values()])
        logger.info("minimum bucket size: {}".format(min_size))

    def sampler(self):
        # 这里应该返回一个 sampler 对象，但您真正需要的可能只是一个能够通过 `accelerate` 检查的简单属性
        # 比如，如果 SizeBatchSampler 已经确保了数据索引的正确处理，可以简单地返回自身
        return self

    def __iter__(self):
        self.batches = []
        for size in self.keys:
            indices = self.size_to_indices[size]
            if self.shuffle:
                indices = [indices[i] for i in torch.randperm(len(indices), generator=self._generator).tolist()]

            batch = []
            for idx in indices:
                batch.append(idx)
                if len(batch) == self.batch_size:
                    self.batches.append(batch)
                    batch = []
            if not self.drop_last and len(batch) > 0:
                self.batches.append(batch)

        if self.shuffle:
            self.batches = [
                self.batches[i] for i in torch.randperm(len(self.batches), generator=self._generator).tolist()
            ]

        for batch in self.batches:
            yield batch

    def __len__(self):
        if self.drop_last:
            return sum(len(indices) // self.batch_size for indices in self.size_to_indices.values())
        else:
            return sum(
                (len(indices) + self.batch_size - 1) // self.batch_size for indices in self.size_to_indices.values()
            )


class SizeRandomBatchSampler(BatchSampler):
    def __init__(
        self,
        dataset: BaseDataset,
        shuffle,
        batch_size,
        drop_last,
        min_short_side,
        max_short_side,
        max_long_side,
        seed=None,
    ):
        self.dataset = dataset
        self.shuffle = shuffle
        self.batch_size = batch_size
        self.drop_last = drop_last
        self.min_short_side = min_short_side
        self.max_short_side = max_short_side
        self.max_long_side = max_long_side

        self.size_to_indices = {}
        if seed is None:
            seed = shared_random_seed()
        self._generator = torch.Generator()
        self._generator.manual_seed(seed)
        self._divide()

    def _divide(self):

        # for idx, item in tqdm(enumerate(self.dataset)):
        #     size = item["pixel_values"].shape
        #     if size not in self.size_to_indices:
        #         self.size_to_indices[size] = []
        #     self.size_to_indices[size].append(idx)
        self.size_to_indices.clear()

        for index, datum in tqdm(enumerate(self.dataset.annotation.data_list)):
            try:
                original_width, original_height = datum["width"], datum["height"]
            except:
                original_width, original_height = datum["ocr_result"]["info"]["width"], datum["ocr_result"]["info"]["height"]

            # reso, resized_size, ar_error = select_bucket(original_width, original_height)
            reso = resize_shape_random(
                original_width,
                original_height,
                self.min_short_side,
                self.max_short_side,
                self.max_long_side,
                self._generator,
            )
            self.dataset.annotation.data_list[index]["target_resolution"] = reso

            if reso in self.size_to_indices:
                self.size_to_indices[reso].append(index)
            else:
                self.size_to_indices[reso] = [index]

        for reso in list(self.size_to_indices.keys()):
            logger.info("Bucket of Resolution {} has {} images".format(reso, len(self.size_to_indices[reso])))
            if len(self.size_to_indices[reso]) < self.batch_size:
                logger.warning(
                    f"Bucket size of resolution {reso} is {len(self.size_to_indices[reso])}, smaller than batch size {self.batch_size}, drop this bucket."
                )
                self.size_to_indices.pop(reso)

        self.keys = list(self.size_to_indices.keys())
        self.batches = []

        logger.info(f"Found {len(self.size_to_indices)} unique image sizes")
        logger.info(f"Keys: {self.keys}")

        min_size = min([len(v) for v in self.size_to_indices.values()])
        logger.info("minimum bucket size: {}".format(min_size))

    def sampler(self):
        # 这里应该返回一个 sampler 对象，但您真正需要的可能只是一个能够通过 `accelerate` 检查的简单属性
        # 比如，如果 SizeBatchSampler 已经确保了数据索引的正确处理，可以简单地返回自身
        return self

    def __iter__(self):
        self.batches = []
        for size in self.keys:
            indices = self.size_to_indices[size]
            if self.shuffle:
                indices = [indices[i] for i in torch.randperm(len(indices), generator=self._generator).tolist()]

            batch = []
            for idx in indices:
                batch.append(idx)
                if len(batch) == self.batch_size:
                    self.batches.append(batch)
                    batch = []

            if not self.drop_last and len(batch) > 0:
                self.batches.append(batch)

        if self.shuffle:
            self.batches = [
                self.batches[i] for i in torch.randperm(len(self.batches), generator=self._generator).tolist()
            ]

        for batch in self.batches:
            yield batch

    def __len__(self):
        if self.drop_last:
            return sum(len(indices) // self.batch_size for indices in self.size_to_indices.values())
        else:
            return sum(
                (len(indices) + self.batch_size - 1) // self.batch_size for indices in self.size_to_indices.values()
            )
