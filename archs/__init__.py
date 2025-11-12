import torch
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.nn.parallel import DistributedDataParallel as DDP
from ptflops import get_model_complexity_info

from .DarkIR import DarkIR

def create_model(opt, rank, adapter=False):
    """
    Creates the model.
    opt: a dictionary from the yaml config key network
    rank: int index (0,1,...) or device-like (not required to be used for single-process)
    adapter: whether to use find_unused_parameters when wrapping DDP
    """
    name = opt['name']

    # build model
    model = DarkIR(
        img_channel=opt['img_channels'],
        width=opt['width'],
        middle_blk_num_enc=opt['middle_blk_num_enc'],
        middle_blk_num_dec=opt['middle_blk_num_dec'],
        enc_blk_nums=opt['enc_blk_nums'],
        dec_blk_nums=opt['dec_blk_nums'],
        dilations=opt['dilations'],
        extra_depth_wise=opt['extra_depth_wise']
    )

    # print some stats on the master process only
    if isinstance(rank, int) and rank == 0:
        print(f'Using {name} network')
        input_size = (3, 256, 256)
        macs, params = get_model_complexity_info(model, input_size, print_per_layer_stat=False)
        print(f'Computational complexity at {input_size}: {macs}')
        print('Number of parameters: ', params)
    else:
        macs, params = None, None

    # decide device: prefer CUDA when available, otherwise CPU
    if torch.cuda.is_available() and isinstance(rank, int):
        device = torch.device(f'cuda:{rank}')
    elif torch.cuda.is_available() and not isinstance(rank, int):
        # fallback if rank isn't an int (e.g., caller may pass device)
        device = torch.device('cuda:0')
    else:
        device = torch.device('cpu')

    model.to(device)

    # Wrap with DDP only if distributed is initialized AND we have CUDA device
    # (DDP with CPU backend requires different setup and is uncommon here)
    if torch.distributed.is_available() and torch.distributed.is_initialized() and device.type == 'cuda':
        # device.index might be None in some edge cases; handle safely
        device_idx = device.index if device.index is not None else 0
        model = DDP(model, device_ids=[device_idx], find_unused_parameters=adapter)
        if isinstance(rank, int) and rank == 0:
            print(f"[INFO] Model wrapped with DDP on device cuda:{device_idx}")
    else:
        if isinstance(rank, int) and rank == 0:
            if device.type == 'cpu':
                print("[INFO] Running model on CPU (no DDP).")
            else:
                print(f"[INFO] Running model on single GPU cuda:{device.index} (no DDP).")

    return model, macs, params
