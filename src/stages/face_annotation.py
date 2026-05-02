import os
import sys
import cv2
import numpy as np
import subprocess
import matplotlib.pyplot as plt
from pathlib import Path

sys.path.append('.') # src
from utils.img_util import resize_img

def get_polygon_from_user(image):
    pts = []
    fig, ax = plt.subplots(figsize=(12, 12))
    ax.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    ax.set_title("Click to define polygon vertices. Close window when done.")
    plt.axis('off')

    def onclick(event):
        if event.xdata is not None and event.ydata is not None:
            x, y = int(event.xdata), int(event.ydata)
            pts.append((x, y))
            ax.plot(x, y, 'ro')
            fig.canvas.draw()

    cid = fig.canvas.mpl_connect('button_press_event', onclick)
    plt.show()
    fig.canvas.mpl_disconnect(cid)
    return pts

def parse_args():
    import argparse
    from config import DATA_ROOT
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="ModelSheets")
    parser.add_argument("--data_root", type=Path, default=DATA_ROOT)
    parser.add_argument("--num", type=int, required=True)
    parser.add_argument("--skip_existing", action="store_true")
    return parser.parse_args()

# Environment: windows
if __name__ == '__main__':
    # Filenames
    args = parse_args()
    name = f"{args.num:03d}" # {num:03d}
    data_dir = args.data_root / args.dataset / name
    drawing_ori_dir = data_dir / "drawing_ori"
    decal_dir = data_dir / "decal"
    os.makedirs(decal_dir, exist_ok=True)

    # Find front view
    view_angles = np.loadtxt(f"{data_dir}/view.txt")
    zero_angle_indices = np.where(view_angles == 0)[0]
    if zero_angle_indices.size == 0:
        print("No angle 0 found in view_angles.")
        quit()
    idx = zero_angle_indices[0]

    # GUI application
    img_path = drawing_ori_dir / f"{idx:03d}.png"
    decal_mask_path = decal_dir / "mask.png"
    if not decal_mask_path.exists() or not args.skip_existing:
        img = cv2.imread(img_path.as_posix())
        polygon = get_polygon_from_user(img)
        if len(polygon) < 3:
            print("A polygon with less than 3 points was defined. Exiting.")
            exit()
        mask = np.zeros(img.shape[:2], dtype=np.uint8)
        pts_np = np.array([polygon], dtype=np.int32)
        cv2.fillPoly(mask, pts_np, 255)
        cv2.imwrite(decal_mask_path.as_posix(), mask)
        print(f"Saved the polygon mask to {decal_mask_path}.")
    else:
        print(f"{decal_mask_path} already exists.")
