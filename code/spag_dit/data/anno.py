from typing import List


class Annotation:
    """
    This class holds annotation of data class.
    这个类不允许写成dataclass，因为在lazy cfg里会对dataclass做deepcopy，对数hold了大量数据的annotation类而言会很耗时。
    写成一个普通的类则不会。
    """

    def __init__(self, dataset_meta: dict, data_list: List[dict]):
        self.dataset_meta = dataset_meta
        self.data_list = data_list

    def __len__(self):
        return len(self.data_list)

    def to_dict(self) -> dict:
        return dict(dataset_meta=self.dataset_meta, data_list=self.data_list)

    @classmethod
    def from_dict(cls, d):
        return cls(dataset_meta=d["dataset_meta"], data_list=d["data_list"])

    def __str__(self):
        return f"Annotation of dataset with {len(self.data_list)} images and metadata: {self.dataset_meta})"
