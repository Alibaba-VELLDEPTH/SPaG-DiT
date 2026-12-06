"""
有些时候我们某些行为随训练迭代次数改变而改变。例如训练controlnet的一个trick：在训练早期用商品canny，在后期用全图canny。
为了支持这些行为，这里提供几个函数，告知目前训练进行到多少个iter了，一共还要训练多少个iter。
"""

from detectron2.utils.events import get_event_storage, has_event_storage

TOTAL_STEP = None


def cur_step() -> int:
    if not has_event_storage():
        raise RuntimeError("No event storage is currently available.")

    storage = get_event_storage()
    return storage.iter


def total_step():
    if TOTAL_STEP is None:
        raise RuntimeError("No event storage is currently available.")
    return TOTAL_STEP


def init_total_step(step: int):
    assert isinstance(step, int)

    global TOTAL_STEP
    assert TOTAL_STEP is None
    TOTAL_STEP = step
