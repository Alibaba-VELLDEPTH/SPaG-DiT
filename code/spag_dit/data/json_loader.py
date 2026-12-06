import json
import logging
from pathlib import Path
from typing import Callable, Optional

from .anno import Annotation

logger = logging.getLogger(__name__)


def load_json_anno(
    anno_path: str,
    filter_func: Optional[Callable[[dict], bool]] = None,
    **kwargs,
) -> Annotation:
    path = Path(anno_path)
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict) and "data_list" in data:
        items = data["data_list"]
        meta = data.get("dataset_meta", {"anno_path": str(anno_path)})
    else:
        items = data
        meta = {"anno_path": str(anno_path)}
    if filter_func is not None:
        items = [item for item in items if filter_func(item)]
    logger.info(f"Loaded {len(items)} annotations from {anno_path}")
    return Annotation(dataset_meta=meta, data_list=items)
