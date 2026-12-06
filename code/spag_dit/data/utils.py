import logging
from pathlib import Path
from typing import Callable, List

from PIL import Image

from .anno import Annotation

logger = logging.getLogger(__name__)


def load_image_local(image_path: str) -> Image.Image:
    return Image.open(image_path).convert("RGB")


def load_image_with_fallbacks(image_path: str, **kwargs) -> Image.Image:
    return Image.open(image_path).convert("RGB")


def merge_annos(annos: List[Annotation]) -> Annotation:
    merged = []
    metas = []
    for group in annos:
        if isinstance(group, Annotation):
            merged.extend(group.data_list)
            metas.append(group.dataset_meta)
        else:
            merged.extend(group)
    return Annotation(dataset_meta={"sources": metas}, data_list=merged)


def joint_filter(filters: List[Callable[[dict], bool]]) -> Callable[[dict], bool]:
    def _fn(item: dict) -> bool:
        return all(flt(item) for flt in filters)
    return _fn


def keep_first_k(k: int) -> Callable[[dict], bool]:
    state = {"count": 0}
    def _fn(item: dict) -> bool:
        if state["count"] < k:
            state["count"] += 1
            return True
        return False
    return _fn


def filter_short_side(min_side: int = 256) -> Callable[[dict], bool]:
    def _fn(item: dict) -> bool:
        info = item.get("ocr_result", {}).get("info", {})
        h, w = info.get("height", min_side), info.get("width", min_side)
        return min(h, w) >= min_side
    return _fn
