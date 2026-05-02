'''
This code is based on https://github.com/carolineec/informative-drawings/blob/main/test.py.
'''

import argparse
import sys
import os
import glob
from pathlib import Path

import torchvision.transforms as transforms
from torchvision.utils import save_image
from torch.utils.data import DataLoader
from torch.autograd import Variable
import torch

from model import Generator, GlobalGenerator2, InceptionV3
from dataset import UnpairedDepthDataset
from PIL import Image
import numpy as np
from utils import channel2width

import cv2


from config import DATA_ROOT

parser = argparse.ArgumentParser()
parser.add_argument('--name', type=str, default="anime_style", help='name of this experiment')
parser.add_argument('--checkpoints_dir', type=str, default='checkpoints', help='Where the model checkpoints are saved')
parser.add_argument('--results_dir', type=str, default='results', help='where to save result images')
parser.add_argument('--geom_name', type=str, default='feats2Geom', help='name of the geometry predictor')
parser.add_argument('--batchSize', type=int, default=1, help='size of the batches')
parser.add_argument('--dataroot', type=str, default='', help='root directory of the dataset')
parser.add_argument('--depthroot', type=str, default='', help='dataset of corresponding ground truth depth maps')

parser.add_argument('--input_nc', type=int, default=3, help='number of channels of input data')
parser.add_argument('--output_nc', type=int, default=1, help='number of channels of output data')
parser.add_argument('--geom_nc', type=int, default=3, help='number of channels of geometry data')
parser.add_argument('--every_feat', type=int, default=1, help='use transfer features for the geometry loss')
parser.add_argument('--num_classes', type=int, default=55, help='number of classes for inception')
parser.add_argument('--midas', type=int, default=0, help='use midas depth map')

parser.add_argument('--ngf', type=int, default=64, help='# of gen filters in first conv layer')
parser.add_argument('--n_blocks', type=int, default=3, help='number of resnet blocks for generator')
parser.add_argument('--size', type=int, default=256, help='size of the data (squared assumed)')
parser.add_argument('--cuda', action='store_true', help='use GPU computation', default=True)
parser.add_argument('--n_cpu', type=int, default=8, help='number of cpu threads to use during batch generation')
parser.add_argument('--which_epoch', type=str, default='latest', help='which epoch to load from')
parser.add_argument('--aspect_ratio', type=float, default=1.0, help='The ratio width/height. The final height of the load image will be crop_size/aspect_ratio')

parser.add_argument('--mode', type=str, default='test', help='train, val, test, etc')
parser.add_argument('--load_size', type=int, default=256, help='scale images to this size')
parser.add_argument('--crop_size', type=int, default=256, help='then crop to this size')
parser.add_argument('--max_dataset_size', type=int, default=float("inf"), help='Maximum number of samples allowed per dataset. If the dataset directory contains more than max_dataset_size, only a subset is loaded.')
parser.add_argument('--preprocess', type=str, default='resize_and_crop', help='scaling and cropping of images at load time [resize_and_crop | crop | scale_width | scale_width_and_crop | none]')
parser.add_argument('--no_flip', action='store_true', help='if specified, do not flip the images for data augmentation')
parser.add_argument('--norm', type=str, default='instance', help='instance normalization or batch normalization')

parser.add_argument('--predict_depth', type=int, default=0, help='run geometry prediction on the generated images')
parser.add_argument('--save_input', type=int, default=0, help='save input image')
parser.add_argument('--reconstruct', type=int, default=0, help='get reconstruction')
parser.add_argument('--how_many', type=int, default=100, help='number of images to test')

parser.add_argument('--dataset', type=str, default="ModelSheets", help='dataset name')
parser.add_argument('--num', type=int, default=-1, help='data number')

opt = parser.parse_args()
print(opt)

opt.no_flip = True
opt.pad = 32

if torch.cuda.is_available() and not opt.cuda:
    print("WARNING: You have a CUDA device, so you should probably run with --cuda")


from torchvision.transforms import functional as F
class PadEdgeAndAlign4:
    def __init__(self, base_pad=0):
        self.base_pad = base_pad

    def __call__(self, img):
        # 1) Apply base padding in all directions (edge mode)
        img = F.pad(img,
                    (self.base_pad, self.base_pad, self.base_pad, self.base_pad),
                    padding_mode="edge")

        # 2) Ensure dimensions are multiples of 4
        w, h = img.size
        pad_w = (4 - w % 4) if w % 4 != 0 else 0
        pad_h = (4 - h % 4) if h % 4 != 0 else 0

        # Pad only right/bottom (edge mode)
        img = F.pad(img,
                    (0, 0, pad_w, pad_h),
                    padding_mode="edge")

        return img


def generate_images(opt):
    with torch.no_grad():
        # Networks

        net_G = 0
        net_G = Generator(opt.input_nc, opt.output_nc, opt.n_blocks)
        net_G.cuda()

        net_GB = 0
        if opt.reconstruct == 1:
            net_GB = Generator(opt.output_nc, opt.input_nc, opt.n_blocks)
            net_GB.cuda()
            net_GB.load_state_dict(torch.load(os.path.join(opt.checkpoints_dir, opt.name, 'netG_B_%s.pth' % opt.which_epoch)))
            net_GB.eval()
        
        netGeom = 0
        if opt.predict_depth == 1:
            usename = opt.name
            if (len(opt.geom_name) > 0) and (os.path.exists(os.path.join(opt.checkpoints_dir, opt.geom_name))):
                usename = opt.geom_name
            myname = os.path.join(opt.checkpoints_dir, usename, 'netGeom_%s.pth' % opt.which_epoch)
            netGeom = GlobalGenerator2(768, opt.geom_nc, n_downsampling=1, n_UPsampling=3)

            netGeom.load_state_dict(torch.load(myname))
            netGeom.cuda()
            netGeom.eval()

            numclasses = opt.num_classes
            ### load pretrained inception
            net_recog = InceptionV3(opt.num_classes, False, use_aux=True, pretrain=True, freeze=True, every_feat=opt.every_feat==1)
            net_recog.cuda()
            net_recog.eval()

        # Load state dicts
        net_G.load_state_dict(torch.load(os.path.join(opt.checkpoints_dir, opt.name, 'netG_A_%s.pth' % opt.which_epoch)))
        print('loaded', os.path.join(opt.checkpoints_dir, opt.name, 'netG_A_%s.pth' % opt.which_epoch))

        # Set model's test mode
        net_G.eval()

        
        transforms_r = [transforms.Resize(int(opt.size), Image.BICUBIC),
                        PadEdgeAndAlign4(opt.pad),
                        transforms.ToTensor()]



        test_data = UnpairedDepthDataset(opt.dataroot, '', opt, transforms_r=transforms_r, 
                    mode=opt.mode, midas=opt.midas>0, depthroot=opt.depthroot)

        dataloader = DataLoader(test_data, batch_size=opt.batchSize, shuffle=False)

        ###################################

        ###### Testing######

        full_output_dir = os.path.join(opt.results_dir)

        if not os.path.exists(full_output_dir):
            os.makedirs(full_output_dir)

        for i, batch in enumerate(dataloader):
            if i > opt.how_many:
                break;
            img_r  = Variable(batch['r']).cuda()
            img_depth  = Variable(batch['depth']).cuda()
            real_A = img_r

            name = batch['name'][0]
            
            input_image = real_A
            image = net_G(input_image)

            _,_, h, w = img_r.shape
            orig_w, orig_h = batch['orig_size']
            ratio = 256 / orig_w if orig_w < orig_h else 256 / orig_h
            resize_w, resize_h = torch.round(orig_w * ratio), torch.round(orig_h * ratio)
            pad_w = (4 - resize_w % 4) if resize_w % 4 != 0 else 0
            pad_h = (4 - resize_h % 4) if resize_h % 4 != 0 else 0

            # save_image(image.data[:, :, opt.pad:-opt.pad-h%4, opt.pad:-opt.pad-w%4], 
            save_image(image.data[:, :, :h-int(pad_h), :w-int(pad_w)], 
                       full_output_dir+'/%s.png' % name)
            # Saved with padding intact; resize_image.py removes it after mask extraction

            if (opt.predict_depth == 1):

                geom_input = image
                if geom_input.size()[1] == 1:
                    geom_input = geom_input.repeat(1, 3, 1, 1)
                _, geom_input = net_recog(geom_input)
                geom = netGeom(geom_input)
                geom = (geom+1)/2.0 ###[-1, 1] ---> [0, 1]

                input_img_fake = channel2width(geom)
                save_image(input_img_fake.data, full_output_dir+'/%s_geom.png' % name)

            if opt.reconstruct == 1:
                rec = net_GB(image)
                save_image(rec.data, full_output_dir+'/%s_rec.png' % name)

            if opt.save_input == 1:
                save_image(img_r, full_output_dir+'/drawing_padded/%s.png' % name)

            sys.stdout.write('\rGenerated images %04d of %04d' % (i, opt.how_many))

        sys.stdout.write('\n')
        ###################################


def blend_by_alpha(fg, bg, alpha):
    return fg * alpha + bg * (1 - alpha)

def drawing_ori_to_rgb(drawing_ori_dir, drawing_rgb_dir):
    os.makedirs(drawing_rgb_dir, exist_ok=True)
    imgs = os.listdir(drawing_ori_dir)
    for img_name in imgs:
        rgba_path = os.path.join(drawing_ori_dir, img_name)
        rgb_path = os.path.join(drawing_rgb_dir, img_name)
        os.makedirs(os.path.dirname(rgb_path), exist_ok=True)
        img = cv2.imread(rgba_path, cv2.IMREAD_UNCHANGED)

        if img.shape[2] == 4:
            alpha = img[..., 3:4] / 255.0
            img_rgb = img[..., :3]
            white_bg = np.ones_like(img_rgb, dtype=img.dtype) * 255
            blended = blend_by_alpha(img_rgb, white_bg, alpha)
        else:
            blended = img

        cv2.imwrite(rgb_path, blended)


if __name__ == "__main__":
    input_root = DATA_ROOT / opt.dataset
    output_root = DATA_ROOT / opt.dataset
    if opt.num == -1:
        dirs = sorted(glob.glob(str(input_root / "0*")))
    else:
        dirs = [str(input_root / f"{opt.num:03d}")]
        
    for dir in dirs:
        dir = Path(dir)
        dirname = os.path.basename(dir)

        drawing_ori_to_rgb(str(dir / "drawing_ori"), str(dir / "drawing_rgb"))

        opt.dataroot = str(dir / "drawing_rgb")
        opt.results_dir = str(output_root / dirname / "line_ori")
        generate_images(opt)
    
    # generate_images(opt)