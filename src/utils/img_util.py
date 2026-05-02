import cv2
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from scipy.ndimage import sobel
from scipy import ndimage
import torch

def normalize_color(image, bg_color=(240, 240, 240), flip=True):
    image = image.copy()

    if image.dtype != np.uint8:
        image = np.clip(image * 255, 0, 255).astype(np.uint8)

    if len(image.shape) > 2:
        if image.shape[2] == 4:
            alpha = image[:, :, 3:4] / 255.0
            image = (
                image[:, :, :3] * alpha
                + np.reshape(bg_color, (1, 1, 3)) * (1.0 - alpha)
            ).astype(np.uint8)

        if flip:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    return image


def detect_mask(image, kernel_size=21, pivot=(0.5, 0.5)):
    edge = cv2.Canny(image, 20, 70)
    edge = cv2.morphologyEx(
        edge,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size)),
    )
    edge = cv2.copyMakeBorder(edge, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    edge_mask = cv2.copyMakeBorder(edge, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    _, bg, _, _ = cv2.floodFill(np.zeros_like(edge), edge_mask, (0, 0), 255)
    bg = bg[1:-1, 1:-1]

    num_labels, labels = cv2.connectedComponents(255 - bg)
    label_colored = np.zeros_like(image)
    for i in range(num_labels):
        label_colored[labels == i] = np.reshape(
            (np.random.rand(3) * 255).astype(np.uint8), (1, 1, 3)
        )

    com_labels = np.zeros((num_labels, 2))
    x, y = np.meshgrid(
        np.linspace(0, 1, image.shape[1]), np.linspace(0, 1, image.shape[0])
    )
    for i in range(num_labels):
        com_labels[i] = np.mean(x[labels == i]), np.mean(y[labels == i])

    cx, cy = pivot
    dist_labels = np.sqrt((com_labels[:, 0] - cx) ** 2 + (com_labels[:, 1] - cy) ** 2)
    com_labels = np.argsort(dist_labels)

    edge = edge[1:-1, 1:-1]

    for i in range(num_labels):
        mask = (com_labels[i] == labels).astype(np.uint8) * 255
        if mask[0, 0] != 0 or mask[-1, -1] != 0 or mask[0, -1] != 0 or mask[-1, 0] != 0:
            continue
        else:
            return mask, bg, edge

    return 255 - bg, bg, edge


def extract_contour_color(image, kernel_size=41):
    mask = image[:, :, 3]

    sample = mask
    sample = cv2.morphologyEx(
        sample,
        cv2.MORPH_GRADIENT,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size)),
    )
    sample = cv2.morphologyEx(
        sample,
        cv2.MORPH_ERODE,
        cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (kernel_size // 2 - 1, kernel_size // 2 - 1)
        ),
    )
    sample = cv2.bitwise_and(sample, mask)

    contour = mask
    contour = cv2.morphologyEx(
        contour,
        cv2.MORPH_GRADIENT,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)),
    )
    contour = cv2.morphologyEx(
        contour,
        cv2.MORPH_ERODE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
    )
    contour = cv2.bitwise_and(contour, mask)

    colored = image.copy()
    colored[contour == 0] = [0, 0, 0, 0]

    image_lab = cv2.cvtColor(image[:, :, :3], cv2.COLOR_RGB2LAB)
    lab = image_lab[sample != 0][:, :3]
    l10 = np.percentile(lab[:, 0], 10)
    lab = lab[lab[:, 0] <= l10]
    lab = cv2.cvtColor(np.reshape(lab.astype(np.uint8), (-1, 1, 3)), cv2.COLOR_LAB2RGB)
    outline_color = np.mean(np.squeeze(lab), axis=0).astype(np.uint8)

    return outline_color, contour, colored


def select_color(image, outline_color, threshold=40.0, kernel_size=7):
    image = image.copy()
    image[0, 0] = outline_color.copy()
    image = equalize_histogram(image)
    image = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
    outline_color = image[0, 0].copy()
    image[0, 0] = image[-1, -1]

    outline = np.linalg.norm(image - np.reshape(outline_color, (1, 1, 3)), axis=-1)
    outline = outline < threshold
    outline = (outline * 255).astype(np.uint8)

    outline = cv2.morphologyEx(
        outline,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size)),
    )

    return outline


def equalize_histogram(image):
    image = cv2.cvtColor(image, cv2.COLOR_RGB2YUV)
    image[:, :, 0] = cv2.equalizeHist(image[:, :, 0])
    image = cv2.cvtColor(image, cv2.COLOR_YUV2RGB)
    return image


def quantize(arr, min_k=2, max_k=10):
    silhouette_scores = []
    n_samples = arr.shape[0]
    for k in range(min_k, min(max_k, n_samples - 1) + 1):
        kmeans = KMeans(n_clusters=k, random_state=0, n_init=10)
        labels = kmeans.fit_predict(arr)
        score = silhouette_score(arr, labels)
        silhouette_scores.append(score)

    optimal_k = np.argmax(silhouette_scores) + min_k

    kmeans = KMeans(n_clusters=optimal_k, random_state=0, n_init=10)
    labels = kmeans.fit_predict(arr)
    return kmeans.cluster_centers_, labels


def outlier_rejecting_mean(arr, quantile=0.95):
    mean = np.mean(arr, axis=0)
    for i in range(15):
        if len(arr) <= 1:
            return mean

        dist = np.sqrt(np.sum((arr - mean) ** 2, axis=-1))
        threshold = np.percentile(dist, quantile * 100)
        mean = np.mean(arr[dist < threshold], axis=0)
    return mean


def extract_contour(image):
    image = cv2.blur(image, (3, 3))
    dx = sobel(image, axis=1)
    dy = sobel(image, axis=0)
    mags = np.mean(np.sqrt(dx**2 + dy**2), axis=2)

    boundary = mags > 3.0
    boundary = boundary.astype(np.uint8) * 255

    boundary = cv2.morphologyEx(
        boundary, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    )

    _, labels = cv2.connectedComponents(255 - boundary)
    background_label = labels[0][0]

    foreground = (labels != background_label).astype(np.uint8) * 255
    contour = cv2.morphologyEx(
        foreground,
        cv2.MORPH_ERODE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)),
    )
    inside = cv2.morphologyEx(
        contour, cv2.MORPH_ERODE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    )
    contour = contour - inside

    return contour, inside


def skeletonize(image):
    image = image.copy()
    skel = image.copy()

    skel[:, :] = 0
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

    while True:
        eroded = cv2.morphologyEx(image, cv2.MORPH_ERODE, kernel)
        temp = cv2.morphologyEx(eroded, cv2.MORPH_DILATE, kernel)
        temp = cv2.subtract(image, temp)
        skel = cv2.bitwise_or(skel, temp)
        image[:, :] = eroded[:, :]
        if cv2.countNonZero(image) == 0:
            break

    skel = cv2.morphologyEx(skel, cv2.MORPH_DILATE, kernel)

    return skel


def segment_image(image_orig):
    image = cv2.blur(image_orig, (3, 3))
    dx = sobel(image, axis=1)
    dy = sobel(image, axis=0)
    mags = np.mean(np.sqrt(dx**2 + dy**2), axis=2)

    boundary = (mags > 3.0).astype(np.uint8) * 255
    seams = cv2.morphologyEx(
        boundary, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    )
    seams = skeletonize(seams)

    num_labels, labels = cv2.connectedComponents(cv2.bitwise_not(seams), connectivity=4)
    colors = np.zeros((num_labels, 3))
    for i in range(num_labels):
        colors[i] = outlier_rejecting_mean(image_orig[labels == i])

    quantized_colors, quantized_labels = quantize(colors)
    return quantized_labels[labels], quantized_colors

def process_image(image_path):
    image = normalize_color(cv2.imread(image_path), 
                            bg_color=[255,255,255],
                            flip=False)
    scale = np.sqrt(1024**2 / image.shape[0] / image.shape[1])
    # image = cv2.resize(image, None, fx=scale, fy=scale)
    image = cv2.copyMakeBorder(
        image, 16, 16, 16, 16, cv2.BORDER_CONSTANT, value=[255, 255, 255]
    )

    # Mask detection
    mask, bg, edge = detect_mask(image)

    margin = 16
    image_masked = np.concatenate([image, np.expand_dims(mask, axis=-1)], axis=-1)
    image_masked = cv2.copyMakeBorder(
        image_masked, margin, margin, margin, margin, cv2.BORDER_CONSTANT, value=0
    )

    # Contour color extraction
    outline_color, contour, colored_contour = extract_contour_color(image_masked)
    outline_color_swatch = cv2.resize(
        np.reshape(outline_color, (1, 1, 3)).astype(np.uint8), (100, 100)
    )

    # Outline detection
    outline = select_color(normalize_color(image_masked), outline_color)
    outline = 255 - outline

    # # Color palette extraction (fail)
    # labels, colors = segment_image(image / 255.0)
    # labeled_image = image.copy()
    # labeled_image = colors[labels]

    info = {
        "image": image.astype(np.float32) / 255.0,
        "mask": mask.astype(np.float32) / 255.0,
        "outline": outline.astype(np.float32) / 255.0,
        "image_masked": image_masked.astype(np.float32) / 255.0,   
        "outline_color": outline_color.astype(np.float32) / 255.0,
        "outline_color_swatch": outline_color_swatch.astype(np.float32) / 255.0,
        "contour": contour.astype(np.float32) / 255.0,
        "colored_contour": colored_contour.astype(np.float32) / 255.0,
        # "labeled_image": labeled_image.astype(np.float32),
        # "labels": labels.astype(np.int32),
        # "colors": colors.astype(np.float32),
        "bg": bg.astype(np.float32) / 255.0,
        "edge": edge.astype(np.float32) / 255.0
    }

    return info

def print_info(img_path):
    image_info = process_image(img_path)
    for key, value in image_info.items():
        if isinstance(value, np.ndarray):
            print(f"{key} - shape {value.shape} dtype {value.dtype} min {value.min()} max {value.max()}")
            if len(value.shape) == 2 or len(value.shape) == 3:
                if value.dtype == np.float32:
                    img = (value * 255).astype(np.uint8)
                else:
                    img = value
                cv2.imwrite(f"tmp/{key}.png", img)
        else:
            print(f"{key}: not numpy but {type(value)}")


def remove_background(image_path, output_path=None):
    from rembg import remove
    
    img = cv2.imread(image_path, cv2.IMREAD_UNCHANGED)

    p = 10
    img = cv2.copyMakeBorder(img, p, p, p, p, cv2.BORDER_REPLICATE)  # Add padding

    result = remove(img)[p:-p, p:-p]

    if output_path is not None:
        cv2.imwrite(output_path, result)

    return result

# Code from preprocess_modelsheets.py
def resize_img(img, img_size=256, pad=10, value=0, interpolation=cv2.INTER_NEAREST):
    h, w = img.shape[:2]

    # adjust size for padding
    scale = (img_size - 2*pad) / max(h, w)
    new_w, new_h = int(w * scale), int(h * scale)
    resized = cv2.resize(img, (new_w, new_h), interpolation=interpolation)

    # # RGBA -> RGB
    # if resized.ndim == 3 and resized.shape[2] == 4:
    #     alpha = resized[..., 3:4] / 255.0
    #     resized = (resized[..., :3] * alpha + 255 * (1 - alpha)).astype(img.dtype)

    # White backgroud
    if img.ndim == 3:
        canvas = np.full((img_size, img_size, img.shape[2]), value, dtype=img.dtype)
        if img.shape[2] == 4:
            canvas[..., 3] = 0
    else:
        canvas = np.full((img_size, img_size), value, dtype=img.dtype)
        
    x_offset = pad + ((img_size - 2*pad) - new_w) // 2
    y_offset = pad + ((img_size - 2*pad) - new_h) // 2
    canvas[y_offset:y_offset+new_h, x_offset:x_offset+new_w] = resized
    return canvas

def blend_by_alpha(fg, bg, alpha):
    return fg * alpha + bg * (1 - alpha)

def extend_color(gray_t, mask_t):
    gray = gray_t.squeeze(0).detach().cpu().numpy()
    mask = mask_t.squeeze(0).detach().cpu().numpy()

    invert_mask_np = ~mask

    dists, inds = ndimage.distance_transform_edt(
        invert_mask_np,
        return_distances=True,
        return_indices=True
    )
    inds_row, inds_col = inds    # Each is an (H, W) array

    # 4) Fill RGB channels using nearest-neighbor
    filled = gray.copy()
    # Get nearest RGB value for every pixel
    nearest_rgb = gray[inds_row, inds_col]   # shape: (H, W)
    # Apply only to transparent pixel positions
    filled[~mask] = nearest_rgb[~mask]

    # (Optional) To also make fully transparent pixels opaque:
    # filled[..., 3] = 255

    filled_t = torch.tensor(filled, dtype=gray_t.dtype, device=gray_t.device)
    
    return filled_t
