import torch
import torch.distributed as dist
import sys, os
from lpips import LPIPS
import torchvision.utils as vutils
import numpy as np
from tqdm import tqdm

sys.path.append('../losses')
sys.path.append('../data/datasets/datapipeline')
from losses import *

calc_SSIM = SSIM(data_range=1.)

# ---------- DDP Helpers ----------
def setup(rank, world_size, Master_port='12355'):
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = Master_port
    dist.init_process_group("nccl", rank=rank, world_size=world_size)

def cleanup():
    if dist.is_initialized():
        dist.destroy_process_group()

def reduce_tensor(tensor, world_size):
    if not dist.is_initialized():
        return tensor
    rt = tensor.clone()
    dist.all_reduce(rt, op=dist.ReduceOp.SUM)
    rt /= world_size
    return rt

def save_model(model, path):
    if not dist.is_initialized() or dist.get_rank() == 0:
        torch.save(model.state_dict(), path)

def shuffle_sampler(samplers, epoch):
    """Shuffle all Distributed samplers in the loaders."""
    if not samplers:
        return
    for sampler in samplers:
        sampler.set_epoch(epoch)


# ---------- Evaluation ----------
def eval_one_loader(model, test_loader, metrics, rank=0, world_size=1, eta=False, dataset_name="AllLOL"):
    """Evaluate model on a single dataloader."""
    device = torch.device(f"cuda:{rank}" if torch.cuda.is_available() else "cpu")
    calc_LPIPS = LPIPS(net='vgg', verbose=False).to(device)

    mean_metrics = {'valid_psnr': [], 'valid_ssim': [], 'valid_lpips': []}

    # Global image index counter
    if not hasattr(eval_one_loader, "global_idx"):
        eval_one_loader.global_idx = 0

    save_dir = f"./images/results/{dataset_name}_test/"
    os.makedirs(save_dir, exist_ok=True)

    if eta:
        pbar = tqdm(total=len(test_loader), desc=f"Evaluating {dataset_name}")

    with torch.no_grad():
        for high_batch_valid, low_batch_valid in test_loader:
            high_batch_valid = high_batch_valid.to(device)
            low_batch_valid = low_batch_valid.to(device)
            enhanced_batch_valid = model(low_batch_valid)

            # ---- Save every image uniquely ----
            for i in range(enhanced_batch_valid.size(0)):
                idx = eval_one_loader.global_idx + i + 1
                vutils.save_image(low_batch_valid[i].cpu().clamp(0, 1),
                                  os.path.join(save_dir, f"input_{idx:04d}.png"))
                vutils.save_image(enhanced_batch_valid[i].cpu().clamp(0, 1),
                                  os.path.join(save_dir, f"enhanced_{idx:04d}.png"))
                vutils.save_image(high_batch_valid[i].cpu().clamp(0, 1),
                                  os.path.join(save_dir, f"gt_{idx:04d}.png"))
            eval_one_loader.global_idx += enhanced_batch_valid.size(0)

            # ---- Compute metrics ----
            valid_loss_batch = torch.mean((high_batch_valid - enhanced_batch_valid) ** 2)
            valid_ssim_batch = calc_SSIM(enhanced_batch_valid, high_batch_valid)
            valid_lpips_batch = calc_LPIPS(enhanced_batch_valid, high_batch_valid)
            valid_psnr_batch = 20 * torch.log10(1. / torch.sqrt(valid_loss_batch))

            mean_metrics['valid_psnr'].append(valid_psnr_batch.item())
            mean_metrics['valid_ssim'].append(valid_ssim_batch.item())
            mean_metrics['valid_lpips'].append(torch.mean(valid_lpips_batch).item())

            if eta:
                pbar.update(1)

    # ---- Average metrics ----
    valid_psnr_tensor = reduce_tensor(torch.tensor(np.mean(mean_metrics['valid_psnr'])).to(device), world_size)
    valid_ssim_tensor = reduce_tensor(torch.tensor(np.mean(mean_metrics['valid_ssim'])).to(device), world_size)
    valid_lpips_tensor = reduce_tensor(torch.tensor(np.mean(mean_metrics['valid_lpips'])).to(device), world_size)

    metrics['valid_psnr'] = valid_psnr_tensor.item()
    metrics['valid_ssim'] = valid_ssim_tensor.item()
    metrics['valid_lpips'] = valid_lpips_tensor.item()

    imgs_dict = {
        'input': low_batch_valid[0].cpu(),
        'output': enhanced_batch_valid[0].cpu(),
        'gt': high_batch_valid[0].cpu()
    }

    if eta:
        pbar.close()

    return metrics, imgs_dict


def eval_model(model, test_loader, metrics, rank=None, world_size=1, eta=False):
    """Run model evaluation on one or multiple dataloaders."""
    if not isinstance(test_loader, dict):
        test_loader = {'data': test_loader}

    if len(test_loader) > 1:
        all_metrics, all_imgs_dict = {}, {}
        for key, loader in test_loader.items():
            all_metrics[key] = {}
            metrics, imgs_dict = eval_one_loader(
                model, loader['loader'], all_metrics[key],
                rank=rank, world_size=world_size, eta=eta, dataset_name=key
            )
            all_metrics[key] = metrics
            all_imgs_dict[key] = imgs_dict
        return all_metrics, all_imgs_dict
    else:
        metrics, imgs_dict = eval_one_loader(
            model, test_loader['data'], metrics,
            rank=rank, world_size=world_size, eta=eta
        )
        return metrics, imgs_dict


# ---------- Two-Model Evaluation ----------
def eval_one_loader_two_models(model1, model2, test_loader, metrics, devices=None, eta=False):
    if devices is None:
        devices = [
            torch.device("cuda:0" if torch.cuda.is_available() else "cpu"),
            torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        ]

    calc_LPIPS = LPIPS(net='vgg', verbose=False).to(devices[0])
    mean_metrics = {'valid_psnr': [], 'valid_ssim': [], 'valid_lpips': []}

    if eta:
        pbar = tqdm(total=len(test_loader))

    with torch.no_grad():
        for high_batch_valid, low_batch_valid in test_loader:
            high_batch_valid = high_batch_valid.to(devices[0])
            low_batch_valid = low_batch_valid.to(devices[0])

            enhanced_batch_valid = model1(low_batch_valid)
            enhanced_batch_valid = torch.clamp(enhanced_batch_valid, 0., 1.)
            enhanced_batch_valid = model2(enhanced_batch_valid.to(devices[1]))
            enhanced_batch_valid = enhanced_batch_valid.to(devices[0])

            valid_loss_batch = torch.mean((high_batch_valid - enhanced_batch_valid) ** 2)
            valid_ssim_batch = calc_SSIM(enhanced_batch_valid, high_batch_valid)
            valid_lpips_batch = calc_LPIPS(enhanced_batch_valid, high_batch_valid)
            valid_psnr_batch = 20 * torch.log10(1. / torch.sqrt(valid_loss_batch))

            mean_metrics['valid_psnr'].append(valid_psnr_batch.item())
            mean_metrics['valid_ssim'].append(valid_ssim_batch.item())
            mean_metrics['valid_lpips'].append(torch.mean(valid_lpips_batch).item())

            if eta:
                pbar.update(1)

    if eta:
        pbar.close()

    metrics['valid_psnr'] = np.mean(mean_metrics['valid_psnr'])
    metrics['valid_ssim'] = np.mean(mean_metrics['valid_ssim'])
    metrics['valid_lpips'] = np.mean(mean_metrics['valid_lpips'])

    imgs_dict = {
        'input': low_batch_valid[0].cpu(),
        'output': enhanced_batch_valid[0].cpu(),
        'gt': high_batch_valid[0].cpu()
    }

    return metrics, imgs_dict


def eval_model_two_models(model1, model2, test_loader, metrics, devices=None, eta=False):
    """Run two-model evaluation on one or multiple dataloaders."""
    if not isinstance(test_loader, dict):
        test_loader = {'data': test_loader}

    if len(test_loader) > 1:
        all_metrics, all_imgs_dict = {}, {}
        for key, loader in test_loader.items():
            all_metrics[key] = {}
            metrics, imgs_dict = eval_one_loader_two_models(
                model1, model2, loader['loader'], all_metrics[key],
                devices=devices, eta=eta
            )
            all_metrics[key] = metrics
            all_imgs_dict[key] = imgs_dict
        return all_metrics, all_imgs_dict
    else:
        metrics, imgs_dict = eval_one_loader_two_models(
            model1, model2, test_loader['data'], metrics,
            devices=devices, eta=eta
        )
        return metrics, imgs_dict
 