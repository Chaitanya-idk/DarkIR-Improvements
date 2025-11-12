import os
from torch.utils.data import DataLoader, DistributedSampler

try:
    from .datapipeline import *
    from .utils import *
except:
    from datapipeline import *
    from utils import *

def main_dataset_all_lol(rank=1, test_path='../../data/datasets/', batch_size_test=1, verbose=False,
                         num_workers=1, world_size=1):

    # ------------------------------------------------------------------------
    # Load LOLv2 Real dataset
    PATH_VALID = os.path.join(test_path, 'LOL-v2/Real_captured', 'test')

    paths_blur_valid = [os.path.join(PATH_VALID, 'Low', path) for path in os.listdir(os.path.join(PATH_VALID, 'Low'))]
    paths_sharp_valid = [os.path.join(PATH_VALID, 'Normal', path) for path in os.listdir(os.path.join(PATH_VALID, 'Normal'))]

    list_blur_valid_LOLv2_real = paths_blur_valid
    list_sharp_valid_LOLv2_real = paths_sharp_valid
    check_paths([list_blur_valid_LOLv2_real, list_sharp_valid_LOLv2_real])

    if verbose:
        print('Images in LOLv2-Real:')
        print("  Low  :", len(list_blur_valid_LOLv2_real))
        print("  Normal:", len(list_sharp_valid_LOLv2_real), '\n')

    # ------------------------------------------------------------------------
    # Load LOLv2 Synthetic dataset
    PATH_VALID = os.path.join(test_path, 'LOL-v2/Synthetic', 'test')

    paths_blur_valid = [os.path.join(PATH_VALID, 'Low', path) for path in os.listdir(os.path.join(PATH_VALID, 'Low'))]
    paths_sharp_valid = [os.path.join(PATH_VALID, 'Normal', path) for path in os.listdir(os.path.join(PATH_VALID, 'Normal'))]

    list_blur_valid_LOLv2_synth = paths_blur_valid
    list_sharp_valid_LOLv2_synth = paths_sharp_valid
    check_paths([list_blur_valid_LOLv2_synth, list_sharp_valid_LOLv2_synth])

    if verbose:
        print('Images in LOLv2-Synthetic:')
        print("  Low  :", len(list_blur_valid_LOLv2_synth))
        print("  Normal:", len(list_sharp_valid_LOLv2_synth), '\n')

    # ------------------------------------------------------------------------
    # Try loading LOLBlur dataset, but skip if not found
    PATH_VALID = os.path.join(test_path, 'LOLBlur', 'test')
    if not os.path.exists(PATH_VALID):
        if verbose:
            print("[WARNING] LOLBlur dataset not found — skipping this subset.\n")
        test_loader_lolblur = None
    else:
        try:
            paths_blur_valid = [os.path.join(PATH_VALID, 'low_blur_noise', path)
                                for path in os.listdir(os.path.join(PATH_VALID, 'low_blur_noise'))]
            paths_sharp_valid = [os.path.join(PATH_VALID, 'high_sharp_scaled', path)
                                 for path in os.listdir(os.path.join(PATH_VALID, 'high_sharp_scaled'))]
            paths_blur_valid = [[os.path.join(path_element, path_png)
                                 for path_png in os.listdir(path_element)] for path_element in paths_blur_valid]
            paths_sharp_valid = [[os.path.join(path_element, path_png)
                                  for path_png in os.listdir(path_element)] for path_element in paths_sharp_valid]
            list_blur_valid_lolblur = flatten_list_comprehension(paths_blur_valid)
            list_sharp_valid_lolblur = flatten_list_comprehension(paths_sharp_valid)
            check_paths([list_blur_valid_lolblur, list_sharp_valid_lolblur])
            if verbose:
                print('Images in LOLBlur:')
                print("  Low  :", len(list_blur_valid_lolblur))
                print("  Normal:", len(list_sharp_valid_lolblur), '\n')
        except Exception as e:
            print(f"[WARNING] Skipping LOLBlur dataset due to error: {e}")
            test_loader_lolblur = None

    # ------------------------------------------------------------------------
    # Transform + Dataset setup
    tensor_transform = transforms.ToTensor()

    test_dataset_lolv2 = MyDataset_Crop(list_blur_valid_LOLv2_real, list_sharp_valid_LOLv2_real,
                                        cropsize=None, tensor_transform=tensor_transform, test=True)
    test_dataset_lolv2_synth = MyDataset_Crop(list_blur_valid_LOLv2_synth, list_sharp_valid_LOLv2_synth,
                                              cropsize=None, tensor_transform=tensor_transform, test=True)

    # Distributed or single-process DataLoader setup
    if world_size > 1:
        test_sampler_lolv2 = DistributedSampler(test_dataset_lolv2, num_replicas=world_size, shuffle=True, rank=rank)
        test_sampler_lolv2_synth = DistributedSampler(test_dataset_lolv2_synth, num_replicas=world_size, shuffle=True, rank=rank)
        samplers = [test_sampler_lolv2, test_sampler_lolv2_synth]

        test_loader_lolv2 = DataLoader(test_dataset_lolv2, batch_size=batch_size_test, shuffle=False,
                                       num_workers=num_workers, pin_memory=True, drop_last=False, sampler=test_sampler_lolv2)
        test_loader_lolv2_synth = DataLoader(test_dataset_lolv2_synth, batch_size=batch_size_test, shuffle=False,
                                             num_workers=num_workers, pin_memory=True, drop_last=False, sampler=test_sampler_lolv2_synth)
    else:
        samplers = None
        test_loader_lolv2 = DataLoader(test_dataset_lolv2, batch_size=batch_size_test, shuffle=True,
                                       num_workers=num_workers, pin_memory=True, drop_last=False)
        test_loader_lolv2_synth = DataLoader(test_dataset_lolv2_synth, batch_size=batch_size_test, shuffle=True,
                                             num_workers=num_workers, pin_memory=True, drop_last=False)

    # If LOLBlur dataset exists, load it
    loaders = {
        'lolv2': {'loader': test_loader_lolv2, 'adapter': False},
        'lolv2_synth': {'loader': test_loader_lolv2_synth, 'adapter': False},
    }

    if 'test_loader_lolblur' in locals() and test_loader_lolblur is not None:
        loaders['lolblur'] = {'loader': test_loader_lolblur, 'adapter': False}

    return loaders, samplers


if __name__ == '__main__':
    test_loader, samplers = main_dataset_all_lol(verbose=True, test_path='../../data/datasets/')
