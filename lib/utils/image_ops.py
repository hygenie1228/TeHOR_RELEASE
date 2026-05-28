import cv2
import numpy as np


def expand_bbox(bbox, ratio=1.25, img_shape=None):
    x1, y1, x2, y2 = bbox
    w, h = x2 - x1, y2 - y1
    cx, cy = x1 + w // 2, y1 + h // 2

    new_w, new_h = int(w * ratio), int(h * ratio)
    new_x1 = cx - new_w // 2
    new_y1 = cy - new_h // 2
    new_x2 = new_x1 + new_w
    new_y2 = new_y1 + new_h
    expanded_bbox = (new_x1, new_y1, new_x2, new_y2)

    if img_shape is not None:
        h_img, w_img = img_shape[:2]
        x1, y1, x2, y2 = expanded_bbox
        expanded_bbox = (max(0, x1), max(0, y1), min(w_img, x2), min(h_img, y2))

    return expanded_bbox


def safe_crop_with_warpaffine(image, bbox):
    if image is None:
        return None

    x1, y1, x2, y2 = bbox
    crop_w, crop_h = x2 - x1, y2 - y1

    # Shift image so bbox top-left maps to (0, 0).
    matrix = np.float32([[1, 0, -x1], [0, 1, -y1]])
    # Pixels outside source bounds are filled with zeros.
    return cv2.warpAffine(image, matrix, (crop_w, crop_h), borderValue=0)
