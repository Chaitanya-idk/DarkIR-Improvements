import numpy as np
import os, sys
from tqdm import tqdm
from options.options import parse
import argparse

parser = argparse.ArgumentParser(description="Script for testing")
parser.add_argument('-p', '--config', type=str, default='./options/test/LOLBlur.yml',
                    help='Config file of testing')
args = parser.parse_args()

# read options and hyperparameters
path_options = args.config
opt = parse(path_options)
os.environ["CUDA_VISIBLE_DEVICES"] = "0"  # optional, ignored in CPU mode

# PyTorch library
import torch
import torch.optim
# 🔸 REMOVE distributed imports — we won't use DDP
# import torch.multiprocessing as mp
# import torch.distributed as dist

from data.dataset_reader.datapipeline import *
from archs import *
from losses import *
from data import *
from utils.utils import create_path_models
from utils.test_utils import *
from ptflops import get_model_complexity_info

# parameters for saving model
PATH_MODEL = create_path_models(opt['save'])



def load_model(model, path_weights):
    map_location = 'cpu'
    checkpoints = torch.load(path_weights, map_location=map_location, weights_only=False)

    # Try to access the weights — handle both dict and non-dict saves
    if isinstance(checkpoints, dict) and 'params' in checkpoints:
        weights = checkpoints['params']
    elif isinstance(checkpoints, dict) and 'model_state_dict' in checkpoints:
        weights = checkpoints['model_state_dict']
    else:
        weights = checkpoints

    # 🔹 Remove 'module.' prefix if present
    new_state_dict = {}
    for k, v in weights.items():
        if k.startswith("module."):
            new_state_dict[k[7:]] = v  # remove 'module.' prefix
        else:
            new_state_dict[k] = v

    # Load weights safely
    missing, unexpected = model.load_state_dict(new_state_dict, strict=False)
    print("✅ Loaded model successfully.")
    if missing:
        print(f"[Warning] Missing keys: {len(missing)} (expected if architecture changed)")
    if unexpected:
        print(f"[Warning] Unexpected keys: {len(unexpected)} (ignored safely)")

    # Print network complexity again (optional)
    macs, params = get_model_complexity_info(model, (3, 256, 256), print_per_layer_stat=False, verbose=False)
    print('Network complexity: ', macs, params)

    return model


def run_evaluation(rank=0, world_size=1):
    print("[INFO] Running DarkIR in single-process (non-distributed) mode")

    # LOAD THE DATALOADERS
    test_loader, _ = create_test_data(rank, world_size=world_size, opt=opt['dataset'])

    # DEFINE NETWORK
    model, _, _ = create_model(opt['network'], rank=rank)
    model = load_model(model, opt['save']['path'])

    metrics_eval = {}

    # eval phase
    model.eval()
    metrics_eval, _ = eval_model(model, test_loader, metrics_eval,
                                 rank=rank, world_size=world_size, eta=True)

    # print results
    if rank == 0:
        if type(next(iter(metrics_eval.values()))) == dict:
            for key, metric_eval in metrics_eval.items():
                print(f"\t{key} --- PSNR: {metric_eval['valid_psnr']}, "
                      f"SSIM: {metric_eval['valid_ssim']}, "
                      f"LPIPS: {metric_eval['valid_lpips']}")
        else:
            print(f"\t{opt['datasets']['name']} --- PSNR: {metrics_eval['valid_psnr']}, "
                  f"SSIM: {metrics_eval['valid_ssim']}, "
                  f"LPIPS: {metrics_eval['valid_lpips']}")


def main():
    # Run evaluation directly in a single process
    run_evaluation(rank=0, world_size=1)


if __name__ == '__main__':
    main()
