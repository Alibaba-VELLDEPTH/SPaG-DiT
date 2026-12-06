import torch
from accelerate import PartialState


def get_local_rank():
    state = PartialState()
    return state.local_process_index


def get_rank():
    state = PartialState()
    return state.process_index


def is_main_process():
    state = PartialState()
    return state.is_main_process


def get_world_size():
    state = PartialState()
    return state.num_processes


def gather(data, dst=0):
    """
    Run gather on arbitrary picklable data (not necessarily tensors).

    Args:
        data: any picklable object
        dst (int): destination rank
        group: a torch process group. By default, will use a group which
            contains all ranks on gloo backend.

    Returns:
        list[data]: on dst, a list of data gathered from each rank. Otherwise,
            an empty list.
    """
    if get_world_size() == 1:
        return [data]
    world_size = get_world_size()
    if world_size == 1:
        return [data]
    rank = get_rank()

    if rank == dst:
        output = [None for _ in range(world_size)]
        torch.distributed.gather_object(data, output, dst=dst)
        return output
    else:
        torch.distributed.gather_object(data, None, dst=dst)
        return []
