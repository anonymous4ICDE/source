import os
import sys
import random
import logging
import torch
import torch.nn.functional as F
import torch.distributed as dist
import numpy as np
from typing import List



def to_cuda(data: List):
    res = []
    for item in data:
        if isinstance(item, torch.Tensor):
            res.append(item.cuda(non_blocking=True))
        elif isinstance(item, list):
            res.append(to_cuda(item))
        else:
            res.append(item)
    return res


def set_seed(seed):
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def init_logging(log_root, models_root=None):
    log_root.setLevel(logging.INFO)
    formatter = logging.Formatter("%(asctime)s %(message)s")
    if models_root is not None:
        handler_file = logging.FileHandler(os.path.join(models_root, "training.log"))
        handler_file.setFormatter(formatter)
        log_root.addHandler(handler_file)
    handler_stream = logging.StreamHandler(sys.stdout)
    handler_stream.setFormatter(formatter)
    log_root.addHandler(handler_stream)
    np.set_printoptions(precision=4)


def log(msg, rank=None):
    if rank is None or rank == 0:
        logging.info(msg)


def format_float_list(tensor_list):
    return [float(f"{x:.4f}") for x in tensor_list]


def distributed_init(args):
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        args.rank = int(os.environ["RANK"])
        args.world_size = int(os.environ["WORLD_SIZE"])
        args.gpu = int(os.environ["LOCAL_RANK"])
        args.distributed = True
        args.lr = args.blr * args.batch_size * args.world_size / 256
        dist_url = "tcp://{}:{}".format(
            os.environ["MASTER_ADDR"], os.environ["MASTER_PORT"]
        )
        torch.cuda.set_device(args.gpu)
        logging.info(
            "Distributed init (rank {}): {}, gpu {}".format(
                args.rank, dist_url, args.gpu
            )
        )
        dist.init_process_group(
            backend="nccl",
            init_method=dist_url,
            world_size=args.world_size,
            rank=args.rank,
        )
        # dist.barrier()
    else:
        args.rank = 0
        args.world_size = 1
        args.distributed = False
        args.lr = args.blr * args.batch_size / 256
