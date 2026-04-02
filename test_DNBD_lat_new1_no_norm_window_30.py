import cv2
import os
import argparse
import glob
import numpy as np
import torch
import torch.nn as nn
from torch.autograd import Variable

#from utils1.DeepSN_Net_non_blind_latest_no_downsample_32_new1_s as newton
from utils1.DeepSN_Net_non_blind_latest_no_downsample_32_new1_sml_15_exact_shared_m import  newton

from utils import *
import torchvision.utils as utils
import csv
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

parser = argparse.ArgumentParser(description="DnCNN_Test")
parser.add_argument("--num_of_layers", type=int, default=20, help="Number of total layers")
parser.add_argument("--logdir", type=str, default="model_deepsnnet_unroll_basic_32_L1_50_exact_shared_m", help='path of log files')
parser.add_argument("--test_data", type=str, default='Set68', help='test on Set12 or Set68')
parser.add_argument("--test_noiseL", type=float, default=15, help='noise level used on test set')
opt = parser.parse_args()

def window_partitions(x, window_size):
    """
    Args:
        x: (B, C, H, W)
        window_size (int): window size

    Returns:
        windows: (num_windows*B, C, window_size, window_size)
    """
    B, C, H, W = x.shape
    x = x.view(B, C, H // window_size, window_size, W // window_size, window_size)
    windows = x.permute(0, 2, 4, 1, 3, 5).contiguous().view(-1, C, window_size, window_size)
    return windows


def window_reverses(windows, window_size, H, W):
    """
    Args:
        windows: (num_windows*B, C, window_size, window_size)
        window_size (int): Window size
        H (int): Height of image
        W (int): Width of image

    Returns:
        x: (B, C, H, W)
    """
    # B = int(windows.shape[0] / (H * W / window_size / window_size))
    # print('B: ', B)
    # print(H // window_size)
    # print(W // window_size)
    C = windows.shape[1]
    # print('C: ', C)
    x = windows.view(-1, H // window_size, W // window_size, C, window_size, window_size)
    x = x.permute(0, 3, 1, 4, 2, 5).contiguous().view(-1, C, H, W)
    return x

def window_partitionx(x, window_size):
    _, _, H, W = x.shape
    h, w = window_size * (H // window_size), window_size * (W // window_size)
    x_main = window_partitions(x[:, :, :h, :w], window_size)
    b_main = x_main.shape[0]
    if h == H and w == W:
        return x_main, [b_main]
    if h != H and w != W:
        x_r = window_partitions(x[:, :, :h, -window_size:], window_size)
        b_r = x_r.shape[0] + b_main
        x_d = window_partitions(x[:, :, -window_size:, :w], window_size)
        b_d = x_d.shape[0] + b_r
        x_dd = x[:, :, -window_size:, -window_size:]
        b_dd = x_dd.shape[0] + b_d
        # batch_list = [b_main, b_r, b_d, b_dd]
        return torch.cat([x_main, x_r, x_d, x_dd], dim=0), [b_main, b_r, b_d, b_dd]
    if h == H and w != W:
        x_r = window_partitions(x[:, :, :h, -window_size:], window_size)
        b_r = x_r.shape[0] + b_main
        return torch.cat([x_main, x_r], dim=0), [b_main, b_r]
    if h != H and w == W:
        x_d = window_partitions(x[:, :, -window_size:, :w], window_size)
        b_d = x_d.shape[0] + b_main
        return torch.cat([x_main, x_d], dim=0), [b_main, b_d]

def window_reversex(windows, window_size, H, W, batch_list):
    h, w = window_size * (H // window_size), window_size * (W // window_size)
    x_main = window_reverses(windows[:batch_list[0], ...], window_size, h, w)
    B, C, _, _ = x_main.shape
    # print('windows: ', windows.shape)
    # print('batch_list: ', batch_list)
    res = torch.zeros([B, C, H, W],device=windows.device)
    res[:, :, :h, :w] = x_main
    if h == H and w == W:
        return res
    if h != H and w != W and len(batch_list) == 4:
        x_dd = window_reverses(windows[batch_list[2]:, ...], window_size, window_size, window_size)
        res[:, :, h:, w:] = x_dd[:, :, h - H:, w - W:]
        x_r = window_reverses(windows[batch_list[0]:batch_list[1], ...], window_size, h, window_size)
        res[:, :, :h, w:] = x_r[:, :, :, w - W:]
        x_d = window_reverses(windows[batch_list[1]:batch_list[2], ...], window_size, window_size, w)
        res[:, :, h:, :w] = x_d[:, :, h - H:, :]
        return res
    if w != W and len(batch_list) == 2:
        x_r = window_reverses(windows[batch_list[0]:batch_list[1], ...], window_size, h, window_size)
        res[:, :, :h, w:] = x_r[:, :, :, w - W:]
    if h != H and len(batch_list) == 2:
        x_d = window_reverses(windows[batch_list[0]:batch_list[1], ...], window_size, window_size, w)
        res[:, :, h:, :w] = x_d[:, :, h - H:, :]
    return res


def normalize(data):
    return data/1.

def main():
    # Build model
    print('Loading model ...\n')
    net = newton()
    device_ids = [0]
    model = nn.DataParallel(net, device_ids=device_ids).cuda()
    model.load_state_dict(torch.load(os.path.join(opt.logdir, 'DNDB_44epoch.pth')), strict=True)
    #model.load_state_dict(torch.load('DNDB_33epoch.pth'), strict=False)
    model.eval()
    # load data info
    print('Loading data info ...\n')
    torch.manual_seed(1234)# for reproducibility
    files_source = glob.glob(os.path.join('data', opt.test_data, '*.png'))
    files_source.sort()
    
    # Create CSV file
    csv_file_path = os.path.join('test_images_32_filters_sig2_init0', f'psnr_values_sigma_{opt.test_noiseL}_{opt.test_data}.csv')
    with open(csv_file_path, mode='w') as csv_file:
        fieldnames = ['Image Name', 'PSNR']
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()

        # process data
        psnr_test = 0
        for f in files_source:
            # image
            Img = cv2.imread(f)
            Img = normalize(np.float32(Img[:,:,0]))
            Img = np.expand_dims(Img, 0)
            Img = np.expand_dims(Img, 1)
            ISource = torch.Tensor(Img)
            # noise
            noise = torch.FloatTensor(ISource.size()).normal_(mean=0, std=opt.test_noiseL/1.)
            # noisy image
            sigma_val = torch.tensor([opt.test_noiseL/1.] * 1, dtype=torch.float32).unsqueeze(1).unsqueeze(2).unsqueeze(3)
            INoisy = ISource + noise
            
            ISource, INoisy = Variable(ISource.cuda()), Variable(INoisy.cuda())
            #print("INoisy",INoisy)
            #print("ISource",ISource)
            with torch.no_grad(): # this can save much memory
                #_,Out = torch.clamp(model(INoisy,sigma_val), 0., 1.)
                #_,Out = model(INoisy,sigma_val)

                _,_,h, w = INoisy.shape
                input1, batch_list = window_partitionx(INoisy, 256)
                #print(sigma_val)
                Out = model(input1,sigma_val)
                Out = window_reversex(Out, 256, h, w, batch_list)

            #print("Out",Out)
            Out = torch.clamp(Out, 0., 255.)
            psnr = batch_PSNR(Out, ISource, 255.)
            print(psnr)
            psnr_test += psnr
            print("%s PSNR %f" % (f, psnr))
            
            # Write to CSV file
            writer.writerow({'Image Name': os.path.basename(f), 'PSNR': psnr})
            
            # Save images
            original_image_title = 'Original Image'
            noisy_image_title = 'Noisy Image'
            reconstructed_image_title = 'Reconstructed Image'
            # Construct the file name with sigma value
            file_name = os.path.basename(f).split('.')[0] + f'_sigma_{opt.test_noiseL}_data_{opt.test_data}.png'
            file_path = os.path.join('test_images_32_filters_sig2_init0', file_name)
            #titles = [[original_image_title], [noisy_image_title], [reconstructed_image_title]]
            utils.save_image(torch.cat((ISource, INoisy, Out), dim=0),
                            file_path,
                             nrow=3, padding=5)            
        psnr_test /= len(files_source)
        print("\nPSNR on test data %f" % psnr_test)

if __name__ == "__main__":
    main()
