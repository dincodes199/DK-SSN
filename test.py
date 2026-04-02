import cv2
import os
import argparse
import glob
import numpy as np
import torch
import torch.nn as nn
from torch.autograd import Variable

#from utils1.DeepSN_Net_non_blind_latest_no_downsample_32_new1_s as newton
from utils1.DK-SSNet import  newton

from utils import *
import torchvision.utils as utils
import csv
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = "1"

parser = argparse.ArgumentParser(description="DnCNN_Test")
parser.add_argument("--num_of_layers", type=int, default=20, help="Number of total layers")
parser.add_argument("--logdir", type=str, default="model_deepsnnet_unroll_basic_32_L1_25_exact_shared_both", help='path of log files')
parser.add_argument("--test_data", type=str, default='Set68', help='test on Set12 or Set68')
parser.add_argument("--test_noiseL", type=float, default=25, help='noise level used on test set')
opt = parser.parse_args()

def normalize(data):
    return data/1.

def main():
    # Build model
    print('Loading model ...\n')
    net = newton()
    device_ids = [0]
    model = nn.DataParallel(net, device_ids=device_ids).cuda()
    model.load_state_dict(torch.load(os.path.join(opt.logdir, 'DNDB_46epoch.pth')), strict=True)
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
                Out = model(INoisy,sigma_val)
            #print("Out",Out)
            Out = torch.clamp(Out, 0., 255.)
            psnr = batch_PSNR(Out, ISource, 255.)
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

