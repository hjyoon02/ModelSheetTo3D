import cv2
import numpy as np
import os
import shutil
import glob
import trimesh
import igl
import argparse
from dotenv import load_dotenv
load_dotenv()
from src.config import DATA_ROOT

def extract_views(image_path, output_folder, min_contour_area=500, dilation_size=3):
    """
    Extract character views using dilation to group closely connected contours.
    """
    os.makedirs(output_folder, exist_ok=True)

    # Load image
    image = cv2.imread(image_path)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    # Edge detection
    edges = cv2.Canny(blurred, 50, 150)

    # Find contours
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # Create an empty mask
    mask = np.zeros_like(gray)

    # Draw contours on the mask
    cv2.drawContours(mask, contours, -1, (255), thickness=cv2.FILLED)

    # Expand contours using dilation
    kernel = np.ones((dilation_size, dilation_size), np.uint8)
    dilated_mask = cv2.dilate(mask, kernel, iterations=1)

    # Find new contours on the expanded mask
    new_contours, _ = cv2.findContours(dilated_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # Get bounding boxes
    final_bboxes = [cv2.boundingRect(c) for c in new_contours if cv2.contourArea(c) > min_contour_area]

    # Draw bounding boxes for visualization
    bb_image = image.copy()
    for x, y, w, h in final_bboxes:
        cv2.rectangle(bb_image, (x, y), (x + w, y + h), (0, 0, 255), 2)

    # cv2.imshow("Bounding Boxes", bb_image)
    # cv2.waitKey(0)

    # Save each extracted view
    cv2.imwrite(os.path.join(output_folder, "original.png"), image)
    for idx, (x, y, w, h) in enumerate(final_bboxes):
        cropped_view = image[y:y+h, x:x+w]
        output_path = os.path.join(output_folder, f"{idx:03d}.png")
        cv2.imwrite(output_path, cropped_view)

    print(f"Saved {len(final_bboxes)} views.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--img_path', type=str, required=True, help='Path to input image')
    parser.add_argument('--num', type=int, required=True, help='Numeric folder name (e.g. 0 -> 000)')
    parser.add_argument('--min_contour_area', type=int, default=500)
    parser.add_argument('--dilation_size', type=int, default=3)
    args = parser.parse_args()

    img_path = args.img_path
    num = args.num
    name = f"{num:03d}"

    if not os.path.exists(img_path):
        alt = os.path.splitext(img_path)[0] + ".png"
        if os.path.exists(alt):
            img_path = alt
        else:
            print(f"Image not found: {img_path}")
            raise SystemExit(1)

    output_folder = str(DATA_ROOT / f"ModelSheets/{name}/drawing_ori")
    os.makedirs(output_folder, exist_ok=True)
    extract_views(img_path, output_folder, min_contour_area=args.min_contour_area, dilation_size=args.dilation_size)