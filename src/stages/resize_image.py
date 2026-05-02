import logging
from pathlib import Path
from typing import Dict, Any
import numpy as np
from PIL import Image
import cv2

from utils.img_util import resize_img

def run_resize_image(
        path_dict: Dict[str, Path],
        params: Dict[str, Any],
        seed: int | None = None,
        log_level: int = logging.INFO,
) -> bool:
    res = params.get('res', 1024)
    pad = params.get('padding', 32)
    line_thickness = params.get('line_thickness', 3)
    kernel_size = params.get('denoise_kernel_size', 5)

    view_angles = np.loadtxt(path_dict['view_txt'].as_posix(), dtype=np.float32)
    for i in range(len(view_angles)):
        # Input files
        img_ori_path = path_dict['img_ori_dir'] / f"{i:03d}.png"
        line_ori_path = path_dict['line_ori_dir'] / f"{i:03d}.png"
        if not img_ori_path.exists() or not line_ori_path.exists():
            logging.warning(f"Image {img_ori_path} does not exist, skipping.")
            continue

        # Output files
        img_path = path_dict['img_dir'] / f"{i:03d}.png"
        line_path = path_dict['line_dir'] / f"{i:03d}.png"
        mask_path = path_dict['mask_dir'] / f"{i:03d}.png"
        resized_img_path = path_dict['resized_img_dir'] / f"{i:03d}.png"
        resized_line_path = path_dict['resized_line_dir'] / f"{i:03d}.png"
        path_dict['img_dir'].mkdir(parents=True, exist_ok=True)
        path_dict['line_dir'].mkdir(parents=True, exist_ok=True)
        path_dict['mask_dir'].mkdir(parents=True, exist_ok=True)
        path_dict['resized_img_dir'].mkdir(parents=True, exist_ok=True)
        path_dict['resized_line_dir'].mkdir(parents=True, exist_ok=True)

        ## Line image processing: from black line to line mask
        line_ori = cv2.imread(line_ori_path, cv2.IMREAD_GRAYSCALE)
        line_pad = (line_ori < 192).astype(np.uint8) * 255

        ## Mask extraction
        # Pad line image
        # line_pad = cv2.copyMakeBorder(line, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
        line_pad = cv2.morphologyEx(
            line_pad,
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size)),
        )
        line = line_pad[pad:-pad, pad:-pad]
        Image.fromarray(line).save(line_path)

        # Flood fill to create bg mask
        bg_mask_pad2 = np.zeros((line_pad.shape[0] + 2, line_pad.shape[1] + 2), dtype=np.uint8)
        cv2.floodFill(line_pad, bg_mask_pad2, (0, 0), 255, flags=cv2.FLOODFILL_MASK_ONLY)
        mask_pad = cv2.bitwise_not(bg_mask_pad2[1:-1,1:-1] * 255)
        mask = mask_pad[pad:-pad, pad:-pad]

        # Erosion to compensate line thickness
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (line_thickness, line_thickness))
        mask = cv2.erode(mask, kernel, iterations=1)

        # Adjust mask size (img_ori.size != line_ori.size)
        img_ori = cv2.imread(img_ori_path, cv2.IMREAD_UNCHANGED)
        if img_ori.shape[-1] == 4:
            mask_resized = img_ori[..., 3]
            img_ori = img_ori[:,:,:3]
        else:
            mask_resized = cv2.resize(mask, (img_ori.shape[1], img_ori.shape[0]), interpolation=cv2.INTER_LINEAR)
        Image.fromarray(mask_resized).save(mask_path)
        
        ## Save rgba: concatenate original image and mask
        img = np.concatenate([img_ori, mask_resized[:,:,np.newaxis]], axis=-1)
        cv2.imwrite(img_path, img)

        ## Save resized images
        resized_img = resize_img(img, img_size=res, pad=pad)
        cv2.imwrite(resized_img_path, resized_img)
        resized_line = resize_img(cv2.resize(line, (img.shape[1], img.shape[0])), img_size=res, pad=pad)
        cv2.imwrite(resized_line_path, resized_line)

    return True