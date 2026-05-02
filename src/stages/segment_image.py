import logging
from pathlib import Path
from typing import Dict, Any
import numpy as np
from PIL import Image
import cv2
import glob
import shutil

from skimage.color import rgb2lab, lab2rgb
import hdbscan

import gco
import nvdiffrast.torch as dr
from skimage.morphology import skeletonize

import sys
sys.path.append(".")

from config import dtype, device
from modules.view import View
from utils.log_util import make_logger
from utils.io_util import load_mesh, save_image
from utils.img_util import resize_img, blend_by_alpha

def extract_color_palette(
        path_dict: Dict[str, Path],
        params: Dict[str, Any],
        log_dir: Path,
        logger: logging.Logger,
) -> bool:
    ### Concatenate all images
    img_list = glob.glob(path_dict['img_dir'].as_posix() + '/*.png')
    N = len(img_list)

    imgs = []
    masks = []
    line_masks = []

    # find maximum height and width
    max_h, max_w = 0, 0
    for i in range(N):
        img = cv2.imread(path_dict['img_dir'] / f'{i:03d}.png', cv2.IMREAD_UNCHANGED)
        img_rgb = cv2.cvtColor(img[:,:,:3], cv2.COLOR_BGR2RGB)
        # mask = create_mask(img_rgb, diff=10)
        mask = img[:,:,3] > 127

        h, w = img_rgb.shape[:2]
        max_h = max(max_h, h)
        max_w = max(max_w, w)

        imgs.append(img_rgb)
        masks.append(mask)

        line_path = path_dict['line_dir'] / f'{i:03d}.png'
        line = cv2.imread(line_path, cv2.IMREAD_GRAYSCALE)
        # resize line mask to match this image
        line_resized = cv2.resize(line, (w, h), interpolation=cv2.INTER_NEAREST)
        line_masks.append((line_resized > 127).astype(np.uint8))

    # pad each to (max_h, max_w) at top-left corner
    padded_imgs = []
    padded_masks = []
    padded_lines = []
    for img_rgb, mask, line_mask in zip(imgs, masks, line_masks):
        h, w = img_rgb.shape[:2]

        canvas_img = np.zeros((max_h, max_w, 3),   dtype=img_rgb.dtype)
        canvas_img[:h, :w] = img_rgb
        padded_imgs.append(canvas_img)

        canvas_mask = np.zeros((max_h, max_w),       dtype=mask.dtype)
        canvas_mask[:h, :w] = mask
        padded_masks.append(canvas_mask)

        canvas_line = np.zeros((max_h, max_w),     dtype=line_mask.dtype)
        canvas_line[:h, :w] = line_mask
        padded_lines.append(canvas_line)

    # now all arrays have the same shape and can be stacked
    img_all  = np.vstack(padded_imgs)   # (N*max_h, max_w, 3)
    mask_all   = np.vstack(padded_masks)    # (N*max_h, max_w)
    line_all = np.vstack(padded_lines)  # (N*max_h, max_w)

    # log
    cv2.imwrite(log_dir / 'all.png', cv2.cvtColor(img_all, cv2.COLOR_BGR2RGB))
    cv2.imwrite(log_dir / 'mask.png', mask_all.astype(np.uint8) * 255)
    cv2.imwrite(log_dir / 'line.png', line_all.astype(np.uint8) * 255)


    ### Extract color palette
    ## Line color
    # get coordinates of all True mask pixels
    ys, xs = np.nonzero(line_all)              # each of shape (M,)
    # sample RGB at those locations → (M, 3)
    line_pixels = img_all[ys, xs]
    # convert to LAB and take median per channel
    lab_pixels    = rgb2lab(line_pixels / 255.0)  # (M, 3)
    lab_median    = np.median(lab_pixels, axis=0)  # (3,)
    # reshape to (1, 1, 3)
    line_center_lab = lab_median.reshape(1, 1, 3)

    ## Color palette
    # initial clustering of non-bg/non-line pixels
    lab = rgb2lab(img_all / 255.0)
    # cv2.imwrite('lab.png', img_all * (mask_all & ~line_all).astype(np.float32)[...,np.newaxis])  # debug
    flat_lab = lab.reshape(-1, 3)
    mask_flat = (mask_all.astype(bool) & ~line_all.astype(bool)).reshape(-1)
    pts = flat_lab[mask_flat]
    clusterer = hdbscan.HDBSCAN(min_cluster_size=params.get("min_cluster_size"))
    labels = clusterer.fit_predict(pts)
    centers = [pts[labels == lbl].mean(axis=0)
            for lbl in set(labels) if lbl >= 0]
    logger.debug(f'number of initial clusters: {len(centers)}')

    # merge similar centers greedily
    merged = []
    for c in centers:
        found = False
        for m in merged:
            if np.linalg.norm(c - m['center']) < params.get("merge_thresh"):
                # update mean
                m['center'] = (m['center'] * m['count'] + c) / (m['count'] + 1)
                m['count'] += 1
                found = True
                break
        if not found:
            merged.append({'center': c.copy(), 'count': 1})
    merged_centers = [m['center'] for m in merged]
    logger.debug(f'number of merged clusters: {len(merged_centers)}')

    # Correct line color
    # Find the darkest color (lowest L in LAB) among line and palette colors
    all_labs = np.vstack([line_center_lab.reshape(1, 3), np.stack(merged_centers)])
    l_values = all_labs[:, 0]  # L channel
    darkest_idx = np.argmin(l_values)
    if darkest_idx != 0:
        # Assign the darkest palette color as the line color
        line_center_lab = merged_centers[darkest_idx - 1].reshape(1, 1, 3)
        # Remove it from palette
        # del merged_centers[darkest_idx - 1]
    
    # log
    line_rgb = (lab2rgb(line_center_lab.reshape(1,1,3))[0,0] * 255).astype(np.uint8)
    palette_rgb = [(lab2rgb(c.reshape(1,1,3))[0,0] * 255).astype(np.uint8) 
                for c in merged_centers]
    logger.debug(f'line color: {line_rgb}')
    logger.debug(f'palette colors: {np.array(palette_rgb)}')

    ## Save palette
    def save_palette_image(line_color_rgb, palette_centers_rgb, square=50, path='palette.png'):
        """Save palette with line color first."""
        palette = [line_color_rgb] + palette_centers_rgb
        # build image
        n = len(palette)
        img = np.zeros((square, square*n, 3), np.uint8)
        for i, rgb in enumerate(palette):
            img[:, i*square:(i+1)*square] = rgb
        cv2.imwrite(path, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))

    save_palette_image(line_rgb, palette_rgb, path=path_dict['palette_dir'] / 'palette.png')
    np.save(path_dict['palette_dir'] / 'palette.npy', palette_rgb)
    np.save(path_dict['palette_dir'] / 'line_color.npy', line_rgb.astype(np.uint8))

    return True


def segment_image_by_graph_cut(
            path_dict: Dict[str, Path],
            params: Dict[str, Any],
            log_dir: Path,
            logger: logging.Logger,
        ) -> bool:
    # Load views
    view_angles = np.loadtxt(path_dict['view_txt'])
    views = []
    for i, angle in enumerate(view_angles):
        view = View(angle=angle,
                    img_path=path_dict['img_dir'] / f"{i:03d}.png",
                    line_path=path_dict['line_dir'] / f"{i:03d}.png",
                    res=None)
        views.append(view)

    # Color palette information
    palette   = np.load(path_dict['palette_dir'] / "palette.npy").astype(np.float32)/255.0
    L = len(palette)  # number of labels

    # Load decal
    # decal_mask_np = cv2.imread(path_dict['decal_mask_dir'] / "mask.png", cv2.IMREAD_GRAYSCALE) / 255.0
    
    # Image color segmentation
    labels_all = []
    colors_all = []
    for view in views:
        H, W = view.H, view.W 

        ## Data term
        img_np = view.rgb.detach().permute(1,2,0).cpu().numpy()  # (H,W,3)
        img_lab = cv2.cvtColor((img_np * 255).astype(np.uint8), cv2.COLOR_RGB2Lab)  # (H*W,3)
        img_lab = img_lab.astype(np.float32) / 255.0
        cols_lab = img_lab.reshape(-1,1,3)  # (H*W,1,3)
        palette_lab = cv2.cvtColor((palette * 255).astype(np.uint8).reshape(1,-1,3), 
                                   cv2.COLOR_RGB2Lab).squeeze(0)  # (1,L,3)
        palette_lab = palette_lab.astype(np.float32) / 255.0
        unary = np.linalg.norm(cols_lab - palette_lab, axis=2)  # (H*W,L)

        # Mask out line pixels
        line_np = view.line.detach().cpu().numpy()  # (H,W)
        line_mask_flat = (line_np > 0.5).ravel()
        mask_np = view.mask.detach().cpu().numpy()  # (H,W)
        mask_flat = (mask_np > 0.5).ravel()
        unary[line_mask_flat, :] *= 0.0
        unary[~mask_flat, :] *= 0.0

        # Visualize unary term
        unary_img = unary[..., 0].reshape(H, W)  # (H,W)
        save_image(log_dir / f"{view.id}_unary.png", unary_img)
        img_masked = img_np.copy()
        img_masked[(line_np > 0.5) | (mask_np < 0.5), :] = 0.0
        save_image(log_dir / f"{view.id}_masked.png", img_masked)
    
        ## Pairwise term
        weight_smooth = params.get("graphcut_smooth_weight", 1)
        smooth = (np.ones((L, L), dtype=np.int32)
                - np.eye(L, dtype=np.int32)) * weight_smooth
        
        ## Connectivity
        def grid_edges(W, H):
            N = W * H
            idx = np.arange(N).reshape(H, W)
            # Right neighbors
            e1 = idx[:, :-1].ravel()
            e2 = idx[:, 1: ].ravel()
            hor = np.stack((e1, e2), axis=1)
            # Left neighbors
            e3 = idx[:-1, :].ravel()
            e4 = idx[1: , :].ravel()
            ver = np.stack((e3, e4), axis=1)
            # Integrate
            return np.vstack((hor, ver))
        edges_arr   = grid_edges(W, H)  # (E,2)
        i, j = edges_arr.T                         # start and end points (E,), (E,)
        keep = mask_flat[i] | mask_flat[j]         # valid edges

        edges_masked = edges_arr[keep]             # (E_masked, 2)

        ## Weights
        i, j = edges_arr.T                              # (E,), (E,)

        line_mask_flat = line_np.ravel().astype(np.float32)  # (N,)
        edge_line_all = line_mask_flat[i] + line_mask_flat[j]      # (E,), one of 0, 1, 2

        # Skeletonize the line mask
        line_skel = skeletonize(line_np > 0.5)  # (H,W)
        line_skel_flat = line_skel.ravel().astype(np.float32)
        edge_line_skel = line_skel_flat[i] + line_skel_flat[j]

        # 0.5 if only one pixel is on a line, 0.1 if both are, 1.0 otherwise (0+0)
        weights_arr = np.ones((edges_arr.shape[0], 1), dtype=np.float32) # (E,)
        weights_arr[edge_line_all == 1] = 0.5
        weights_arr[edge_line_all == 2] = 0.1
        weights_arr[edge_line_skel > 0] = 0.1  # (E,)

        weights_masked = weights_arr[keep]  # (E_masked,)

        ## Graph cut (α-expansion)
        labels = gco.cut_general_graph(
            edges_masked,
            weights_masked,
            unary,
            smooth,
            n_iter=-1,
            algorithm='expansion',  # or 'swap'
            down_weight_factor=1
        )  # (H*W,)
        labels = labels.reshape(H, W)
        colors = palette[labels]  # (H,W,3)
        # colors[line_np > 0.5, :] = 0.0
        mask_discrete = (mask_np > 0.5).astype(np.float32)
        colors = np.concatenate([colors, mask_discrete[..., np.newaxis]], axis=-1)

        # colors[mask_np < 0.5, :] = 1.0
        # colors[line_skel > 0.5, :] = 0.0

        labels_all.append((labels + 1) * mask_discrete) # {BG} + {palette labels}
        colors_all.append(colors)

        save_image(log_dir / f"{view.id}.png", colors)

    # Move into data directory and resize images
    color_dir = path_dict['color_dir']
    resized_color_dir = path_dict['resized_color_dir']
    seg_dir = path_dict['seg_dir']

    res = params.get("res")
    pad = params.get("pad")
    for i, view in enumerate(views):
        save_image(color_dir / f"{view.id}.png", colors_all[i])
        resized_img = resize_img((colors_all[i] * 255).astype(np.uint8), 
                                 img_size=res, pad=pad, value=255)
        Image.fromarray(resized_img).save(resized_color_dir / f"{view.id}.png")
        Image.fromarray(labels_all[i].astype(np.uint8)).save(seg_dir / f"{view.id}.png")

    # Save decomposed layers
    resized_line_dir = path_dict['resized_line_dir']
    layer_dir = path_dict['layer_dir']

    line_color = np.load(path_dict['palette_dir'] / "line_color.npy").astype(np.uint8)
    palette_color = (palette * 255).astype(np.uint8)

    for i in range(len(views)):
        label = resize_img(labels_all[i].astype(np.uint8), img_size=res, pad=pad, value=0)
        # Line color
        line_path = resized_line_dir / f'{i:03d}.png'
        alpha = np.array(Image.open(line_path).convert('L'))
        img_rgb = np.tile(line_color, (alpha.shape[0], alpha.shape[1], 1)) # (H,W,3)
        img_rgba = np.concatenate([img_rgb, alpha[...,np.newaxis]], axis=-1)
        Image.fromarray(img_rgba).save(layer_dir / f'{i:03d}_01.png')

        # Each color in palette
        for j, color in enumerate(palette_color):
            alpha = (label == j+1).astype(np.uint8) * 255
            img_rgb = np.tile(color, (alpha.shape[0], alpha.shape[1], 1)) # (H,W,3)
            img_rgba = np.concatenate([img_rgb, alpha[...,np.newaxis]], axis=-1)
            Image.fromarray(img_rgba).save(layer_dir / f'{i:03d}_{j+2:02d}.png') # Leave 00 for decal
    return True

def extract_decal(
        path_dict: Dict[str, Path],
        params: Dict[str, Any],
        log_dir: Path,
        logger: logging.Logger,
    ) -> bool:
    res = params.get("res")
    pad = params.get("pad")

    # Load decal mask
    decal_path = path_dict['decal_mask_dir'] / 'mask.png'
    if not decal_path.exists():
        logger.warning(f"Decal mask not found: {decal_path.as_posix()}")
        return False
    decal_mask = cv2.imread(decal_path.as_posix(), cv2.IMREAD_GRAYSCALE)
    decal_mask = (decal_mask > 127).astype(np.uint8) * 255
    
    # Find front view
    view_angles = np.loadtxt(path_dict['view_txt'])
    idx = np.where(view_angles == 0)[0][0]
    img = cv2.imread((path_dict['img_dir'] / f'{idx:03d}.png').as_posix(), cv2.IMREAD_UNCHANGED)
    
    # Find color label of decal region
    seg = cv2.imread((path_dict['seg_dir'] / f'{idx:03d}.png').as_posix(), cv2.IMREAD_UNCHANGED)
    labels_in_decal = seg[decal_mask > 0]
    unique, counts = np.unique(labels_in_decal, return_counts=True)
    most_common_label = unique[np.argmax(counts)]
    logger.info(f"Most common label in decal region: {most_common_label}")
    face_color_rgb = np.load(path_dict['palette_dir'] / 'palette.npy')[most_common_label - 1]  # -1 for BG label
    face_color_hsv = cv2.cvtColor(face_color_rgb.reshape(1,1,3).astype(np.uint8), cv2.COLOR_RGB2HSV)[0,0]
    with open(path_dict['decal_dir'] / "decal_label.txt", "w") as f:
        f.write(f"{int(most_common_label)}\n")

    # Chromakey: remove pixels close to face_color_hsv
    img_hsv = cv2.cvtColor(img[:,:,:3], cv2.COLOR_BGR2HSV)
    def chroma_key_mask(img_hsv, color_hsv, dh=10, ds=30, dv=30):
        h0, s0, v0 = map(int, color_hsv)

        s_low, s_high = max(0, s0-ds), min(255, s0+ds)
        v_low, v_high = max(0, v0-dv), min(255, v0+dv)

        if h0 - dh >= 0 and h0 + dh <= 179:
            low  = np.array([h0-dh, s_low, v_low],  np.uint8)
            high = np.array([h0+dh, s_high, v_high], np.uint8)
            mask = cv2.inRange(img_hsv, low, high)
        else:
            low1  = np.array([0, s_low, v_low], np.uint8)
            high1 = np.array([(h0+dh)%180, s_high, v_high], np.uint8)
            low2  = np.array([(h0-dh)%180, s_low, v_low], np.uint8)
            high2 = np.array([179, s_high, v_high], np.uint8)
            mask1 = cv2.inRange(img_hsv, low1, high1)
            mask2 = cv2.inRange(img_hsv, low2, high2)
            mask  = cv2.bitwise_or(mask1, mask2)

        return mask
    bg_mask = chroma_key_mask(img_hsv, face_color_hsv)
    fg_mask = cv2.bitwise_not(bg_mask)
    cv2.imwrite((log_dir / f'{idx:03d}_chroma_fg.png').as_posix(), fg_mask)

    # Extract decal patch
    soft_mask = fg_mask * (decal_mask > 0).astype(np.uint8)
    expand_size = params.get('decal_expand_size', 3)
    blur_size = params.get('decal_blur_size', 7)
    kernel = np.ones((expand_size, expand_size), np.uint8)
    outer = cv2.dilate(soft_mask, kernel, iterations=3)
    soft  = cv2.GaussianBlur(outer, (blur_size, blur_size), 0)
    soft_mask = cv2.add(soft_mask, soft)
    decal = np.concatenate([img[:,:,:3], soft_mask[...,np.newaxis]], axis=-1)
    cv2.imwrite((log_dir / f'{idx:03d}_00.png').as_posix(), decal)
    resized_decal = resize_img(decal, img_size=res, pad=pad, value=255)
    cv2.imwrite((path_dict['layer_dir'] / f'{idx:03d}_00.png').as_posix(), resized_decal)

    return True

def run_segment_image(
        path_dict: Dict[str, Path],
        params: Dict[str, Any],
        seed: int | None = None,
        log_level: int = logging.INFO,
) -> bool:
    # Log setup
    log_dir = path_dict['log_dir'] / "img_segment"
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = make_logger(log_dir / "log.txt", level=log_level)
    logger.info(f"Stage: Segment image")

    # Extract color palette
    path_dict['palette_dir'].mkdir(parents=True, exist_ok=True)
    path_dict['decal_dir'].mkdir(parents=True, exist_ok=True)
    if not extract_color_palette(path_dict, params, log_dir, logger):
        return False

    # Color segmentation for each image
    path_dict['color_dir'].mkdir(parents=True, exist_ok=True)
    path_dict['resized_color_dir'].mkdir(parents=True, exist_ok=True)
    path_dict['layer_dir'].mkdir(parents=True, exist_ok=True)
    path_dict['seg_dir'].mkdir(parents=True, exist_ok=True)
    if not segment_image_by_graph_cut(path_dict, params, log_dir, logger):
        return False

    # Decal extraction for face
    extract_decal(path_dict, params, log_dir, logger) # Return False is OK

    # Log blended images of all layers
    color_dir = path_dict['color_dir']
    view_angles = np.loadtxt(path_dict['view_txt'])
    for i in range(len(view_angles)):
        img = cv2.imread((path_dict['resized_img_dir'] / f'{i:03d}.png').as_posix(), cv2.IMREAD_UNCHANGED) / 255.0
        layer_paths = sorted(glob.glob((path_dict['layer_dir'] / f'{i:03d}_*.png').as_posix()), reverse=True)
        blended = np.zeros_like(img)
        for layer_path in layer_paths:  # The line layer (00) is the last to be blended
            # Save except for line layer
            if layer_path.endswith('01.png'): # line layer 
                color_decal = blended.copy()
                if layer_paths[-1].endswith('00.png'): # if decal exists, add decal
                    decal = cv2.imread(layer_paths[-1], cv2.IMREAD_UNCHANGED) / 255.0
                    rgb = blend_by_alpha(decal[:,:,:3], blended[:,:,:3], decal[:,:,3:])
                    color_decal = np.concatenate([rgb, blended[:,:,3:]], axis=-1)
                cv2.imwrite((color_dir / f'{i:03d}_color.png').as_posix(), (color_decal * 255).astype(np.uint8))
            layer = cv2.imread(layer_path, cv2.IMREAD_UNCHANGED) / 255.0
            # Alpha blending
            rgb = blend_by_alpha(layer[:,:,:3], blended[:,:,:3], layer[:,:,3:])
            blended = np.concatenate([rgb, np.clip(blended[:,:,3:] + layer[:,:,3:], 0, 1)], axis=-1)
        cv2.imwrite((color_dir / f'{i:03d}_all.png').as_posix(), (blended * 255).astype(np.uint8))
        # diff = np.sqrt(((img - blended) ** 2).mean(axis=2)) * img[:,:,3]
        # cv2.imwrite((log_dir / f'{i:03d}_diff.png').as_posix(), (diff * 255).astype(np.uint8))
        # # TODO: use the above diff results to extract decals

    return True
