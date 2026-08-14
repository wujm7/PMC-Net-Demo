import random
import os
import time
import numpy as np
import torch
import torch.utils.data as data
import utils.utils_image as util
from utils.utils_swinmr import *
from numpy.lib.stride_tricks import as_strided
from scipy.io import loadmat


def normal_pdf(length, sensitivity):
    return np.exp(-sensitivity * (np.arange(length) - length / 2) ** 2)


def cartesian_mask(shape, acc, centred=False, sample_random=True):
    shape = tuple(shape)
    shape = shape[:-2] + (shape[-1], shape[-2])

    if acc == 4 or acc == 5:
        center_fraction = 0.08
    elif acc == 8 or acc == 10:
        center_fraction = 0.04
    elif acc == 16 or acc == 20:
        center_fraction = 0.02
    elif acc == 40 or acc == 50:
        center_fraction = 0.01
    elif acc == 100:
        center_fraction = 0.005
    else:
        raise ValueError('Unsupported Cartesian mask acceleration: {}'.format(acc))

    N, Nx, Ny = int(np.prod(shape[:-2])), shape[-2], shape[-1]
    sample_n = int(round(Nx * center_fraction))
    pdf_x = normal_pdf(Nx, 0.5 / (Nx / 10.) ** 2)
    lmda = Nx / (2. * acc)
    n_lines = int(Nx / acc)
    pdf_x += lmda * 1. / Nx

    if sample_n:
        pdf_x[Nx // 2 - sample_n // 2:Nx // 2 + sample_n - sample_n // 2] = 0
        pdf_x /= np.sum(pdf_x)
        n_lines -= sample_n

    mask = np.zeros((N, Nx))
    if not sample_random:
        np.random.seed(3210)

    for i in range(N):
        idx = np.random.choice(Nx, n_lines, False, pdf_x)
        mask[i, idx] = 1

    if not sample_random:
        t = 1000 * time.time()
        np.random.seed(int(t) % 2 ** 32)

    if sample_n:
        mask[:, Nx // 2 - sample_n // 2:Nx // 2 + sample_n - sample_n // 2] = 1

    size = mask.itemsize
    mask = as_strided(mask, (N, Nx, Ny), (size * Nx, size, 0))
    mask = mask.reshape(shape)

    if not centred:
        mask = np.fft.ifftshift(mask, axes=(-1, -2))

    return mask.transpose((-1, -2)).astype(np.float32)


def fftshift(x, axes=None):
    assert torch.is_tensor(x) is True
    if axes is None:
        axes = tuple(range(x.ndim()))
        shift = [dim // 2 for dim in x.shape]
    elif isinstance(axes, int):
        shift = x.shape[axes] // 2
    else:
        shift = [x.shape[axis] // 2 for axis in axes]
    return torch.roll(x, shift, axes)


def ifftshift(x, axes=None):
    assert torch.is_tensor(x) is True
    if axes is None:
        axes = tuple(range(x.ndim()))
        shift = [-(dim // 2) for dim in x.shape]
    elif isinstance(axes, int):
        shift = -(x.shape[axes] // 2)
    else:
        shift = [-(x.shape[axis] // 2) for axis in axes]
    return torch.roll(x, shift, axes)


def fft2(tensor):
    zero = torch.zeros_like(tensor)
    tensor = torch.cat((tensor,zero),dim=-1)
    assert tensor.shape[-1] == 2
    data1 = torch.view_as_complex(tensor)
    data1 = torch.fft.fftn(data1, dim=(-2, -1), norm='ortho')
    data1 = torch.view_as_real(data1)
    data1 = fftshift(data1, axes=(-3, -2))
    return data1

def ifft2(data1):
    assert data1.shape[-1] == 2
    data1 = ifftshift(data1, axes=(-3, -2))
    data1 = torch.view_as_complex(data1)
    data1 = torch.fft.ifftn(data1, dim=(-2, -1), norm='ortho')

    data1 = torch.abs(data1)
    return data1
class DatasetCCsagnpi(data.Dataset):

    def __init__(self, opt):
        super(DatasetCCsagnpi, self).__init__()
        print('Get L/H for image-to-image mapping. Both "paths_L" and "paths_H" are needed.')
        self.opt = opt
        self.n_channels = self.opt['n_channels']
        self.patch_size = self.opt['H_size']
        self.is_noise = self.opt['is_noise']
        self.noise_level = self.opt['noise_level']
        self.noise_var = self.opt['noise_var']
        self.is_mini_dataset = self.opt['is_mini_dataset']
        self.mini_dataset_prec = self.opt['mini_dataset_prec']

        self.paths_raw = util.get_image_paths(opt['dataroot_H'])
        assert self.paths_raw, 'Error: Raw path is empty.'

        self.paths_H = []
        self.paths_SM = []
        for path in self.paths_raw:
            if 'data' in path:
                self.paths_H.append(path)
            elif 'SensitivityMaps' in path:
                self.paths_SM.append(path)
            else:
                raise ValueError('Error: Unknown filename is in raw path')

        if self.is_mini_dataset:
            pass

        self.mask_acc = int(self.opt.get('mask_acc', 10))
        self.mask2 = torch.from_numpy(loadmat('mask/cartesian10x.mat')['mask']).float()

    def __getitem__(self, index):


        is_noise = self.is_noise
        noise_level = self.noise_level
        noise_var = self.noise_var

        # get gt image
        H_path = self.paths_H[index]
        img_H, _ = self.load_images(H_path, 0, isSM=False)
        img_H = torch.from_numpy(img_H)

        # get image information
        image_name_ext = os.path.basename(H_path)
        img_name, ext = os.path.splitext(image_name_ext)
        if self.opt['phase'] == 'train':
            H, W, _ = img_H.shape
            rnd_h = random.randint(0, max(0, H - self.patch_size))
            rnd_w = random.randint(0, max(0, W - self.patch_size))
            patch_H = img_H[rnd_h:rnd_h + self.patch_size, rnd_w:rnd_w + self.patch_size, :]
            mode = random.randint(0, 7)
            patch_H = util.augment_img(patch_H, mode=mode)
            mask = self.generate_train_mask(patch_H.shape[:2])
            patch_L,b= self.undersample_kspace(patch_H, mask, is_noise, noise_level, noise_var)
            img_L, img_H,b = util.float2tensor3(patch_L), util.float2tensor3(patch_H),util.float2tensor3(b) #320 320 1

        else:
            mask = self.mask2
            img_L,b = self.undersample_kspace(img_H, mask, is_noise, noise_level, noise_var)
            img_L, img_H,b = util.float2tensor3(img_L), util.float2tensor3(img_H),util.float2tensor3(b)
            mask = self.mask2
        return {'L': img_L,'b':b, 'H': img_H, 'H_path': H_path, 'mask': mask, 'SM': _, 'img_info': img_name}

    def __len__(self):
        return len(self.paths_H)

    def load_images(self, H_path, SM_path, isSM=True):
        gt = np.load(H_path).astype(np.float32)
        gt = np.reshape(gt, (gt.shape[0], gt.shape[1], 1))
        gt = (gt - gt.min()) / (gt.max() - gt.min())
        if isSM == True:
            sm = np.load(SM_path).astype(np.float32)[:, :, :, 1]
            sm = (sm - sm.min()) / (sm.max() - sm.min())
            return gt, sm
        else:
            return gt, 0
    def generate_train_mask(self, shape):
        mask = cartesian_mask(shape, acc=self.mask_acc, centred=True, sample_random=True)
        return torch.from_numpy(mask).float()

    def undersample_kspace(self, x, mask, is_noise, noise_level, noise_var):
        fft = fft2(x)
        mask = mask.unsqueeze(-1)
        fft = fft * mask
        x = ifft2(fft)
        return x,fft

    def generate_gaussian_noise(self, x, noise_level, noise_var):
        spower = np.sum(x ** 2) / x.size
        npower = noise_level / (1 - noise_level) * spower
        noise = np.random.normal(0, noise_var ** 0.5, x.shape) * np.sqrt(npower)
        return noise
