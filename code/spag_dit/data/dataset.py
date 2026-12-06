import logging
import math
from typing import Any, Callable, List, Union

import numpy as np
from detectron2.data import ToIterableDataset
from detectron2.data.samplers import TrainingSampler
from torch.utils.data import Dataset, IterableDataset
import json
from spag_dit.data.anno import Annotation
from torchvision import transforms
from torchvision.transforms import functional as F
import random
__all__ = [
    "BaseDataset",
    "BatchMergeDataset",
    "MergeDataset",
]

logger = logging.getLogger(__name__)


# TODO: 这个class非常需，考虑去除。
class BaseDataset(Dataset):
    def __init__(self, dataset_anno: Annotation, sample_builder: Callable[[dict], Any]):
        self.annotation = dataset_anno
        self.sample_builder = sample_builder

    def __len__(self):
        return len(self.annotation.data_list)

    def get_all_sample_weights(self):
        """
        直接从已加载的元数据列表中提取所有样本权重。
        这个过程完全不涉及文件IO或复杂的builder，因此速度极快。
        """
        print("正在从元数据中高速提取所有样本权重...")
        # 这是一个简单的列表推导，几乎是瞬间完成
        return [item['average_char_frequency'] for item in self.annotation.data_list]
    def get_raw_datum(self, index: int) -> dict:
        """
        获取原始数据项（未经sample_builder处理）
        用于分箱操作等需要访问原始元数据的场景
        
        Args:
            index: 数据索引
            
        Returns:
            dict: 原始数据字典
        """
        return self.annotation.data_list[index]
    def __getitem__(self, idx) -> dict:
        datum = self.annotation.data_list[idx]
        datum = self.sample_builder(datum)
        return datum

def to_iterable(dataset: Dataset, batch_size):
    assert not isinstance(dataset, IterableDataset)
    sampler = TrainingSampler(len(dataset))
    dataset = ToIterableDataset(dataset, sampler, shard_chunk_size=batch_size)
    return dataset


class MergeDataset(IterableDataset):
    def __init__(self, datasets: List[Union[BaseDataset, IterableDataset]], probs: List[float], batch_size=None):
        logger.info("Merge {} datasets.".format(len(datasets)))
        assert len(probs) == len(datasets)
        assert abs(sum(probs) - 1.0) < 1e-5
        for i in range(len(datasets)):
            if not isinstance(datasets[i], IterableDataset):
                # assert isinstance(datasets[i], BaseDataset)
                assert batch_size is not None
                # logger.info(
                #     f"Convert map-style dataset with metadata: {datasets[i].annotation.dataset_meta} to iterable dataset."
                # )
                datasets[i] = to_iterable(datasets[i], batch_size)

        self.datasets = datasets
        self.iters = [iter(d) for d in datasets]
        self.probs = probs
        self.idxes = list(range(len(datasets)))

    def __len__(self):
        return sum([math.ceil(len(d) * p) for p, d in zip(self.probs, self.datasets)])

    def __iter__(self):
        while True:
            idx = np.random.choice(self.idxes, p=self.probs)
            try:
                datum = next(self.iters[idx])
            except (StopIteration, EOFError):
                self.iters[idx] = iter(self.datasets[idx])
                datum = next(self.iters[idx])

            yield datum


class BatchMergeDataset(IterableDataset):
    """
    这个类类似于`MergeDataset`，按照概率从多个dataset进行采样。
    但区别在于采样的不是单个data sample，而是一整个batch，这样在尺寸分桶训练时可以保证一个batch里的data sample的尺寸一样。
    使用这个dataset的时候，要求dataloader的`batch_size`参数为None。
    """

    def __init__(self, datasets: List[Union[BaseDataset, IterableDataset]], probs: List[float], batch_size=None):
        logger.info("Merge {} datasets.".format(len(datasets)))
        assert len(probs) == len(datasets)
        assert abs(sum(probs) - 1.0) < 1e-5
        for i in range(len(datasets)):
            if not isinstance(datasets[i], IterableDataset):
                # assert isinstance(datasets[i], BaseDataset)
                assert batch_size is not None
                # logger.info(
                #     f"Convert map-style dataset with metadata: {datasets[i].annotation.dataset_meta} to iterable dataset."
                # )
                datasets[i] = to_iterable(datasets[i], batch_size)

        self.batch_size = batch_size
        self.datasets = datasets
        self.iters = [iter(d) for d in datasets]
        self.probs = probs
        self.idxes = list(range(len(datasets)))

    def __len__(self):
        return sum([math.ceil(len(d) * p) for p, d in zip(self.probs, self.datasets)])

    def __iter__(self):
        while True:
            idx = np.random.choice(self.idxes, p=self.probs)
            batch = []
            for i in range(self.batch_size):
                try:
                    datum = next(self.iters[idx])
                except (StopIteration, EOFError):
                    self.iters[idx] = iter(self.datasets[idx])
                    datum = next(self.iters[idx])

                batch.append(datum)

            yield batch
