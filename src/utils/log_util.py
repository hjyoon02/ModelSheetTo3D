import logging
from pathlib import Path
import numpy as np
from PIL import Image

def make_logger(log_file: Path, level: int = logging.INFO) -> logging.Logger:
    logger = logging.getLogger(str(log_file))
    logger.setLevel(level)
    logger.propagate = False
    if not logger.handlers:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_file, encoding="utf-8")
        ch = logging.StreamHandler()
        fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
        fh.setFormatter(fmt)
        ch.setFormatter(fmt)
        logger.addHandler(fh)
        logger.addHandler(ch)
    return logger

def visualize_img_difference(src_img, tgt_img, save_path):
    diff = abs(src_img[:,:,:3] - tgt_img[:,:,:3])
    npimg = np.clip((diff * 255.0), 0, 255).astype(np.uint8)
    img_pil = Image.fromarray(npimg).convert('RGB')
    img_pil.save(save_path)
