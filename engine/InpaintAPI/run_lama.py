import argparse
from pathlib import Path
import cv2
import torch
import numpy as np
from PIL import Image
from lama_cleaner.model_manager import ModelManager
from lama_cleaner.schema import Config

def dilate_mask(mask: np.ndarray, dilate_ratio: float) -> np.ndarray:
    if dilate_ratio <= 0:
        return mask

    ys, xs = np.where(mask > 0)
    if ys.size == 0 or xs.size == 0:
        return mask

    bbox_w = int(xs.max() - xs.min() + 1)
    bbox_h = int(ys.max() - ys.min() + 1)
    radius = int(round(max(bbox_w, bbox_h) * dilate_ratio))
    if radius < 1:
        return mask

    kernel_size = radius * 2 + 1
    kernel = np.ones((kernel_size, kernel_size), np.uint8)
    return cv2.dilate(mask, kernel, iterations=1)


def parse_comma_list(value: str):
    items = [x.strip() for x in value.split(",")]
    return [x for x in items if x]


def build_config() -> Config:
    return Config(
        ldm_steps=25,
        ldm_sampler="plms",
        hd_strategy="Resize",
        hd_strategy_crop_margin=32,
        hd_strategy_crop_trigger_size=512,
        hd_strategy_resize_limit=2048,
        prompt="",
        negative_prompt="",
        use_croper=False,
        croper_x=0,
        croper_y=0,
        croper_height=512,
        croper_width=512,
    )


def run_inpainting_batch(img_paths, mask_paths, output_paths, dilate_ratio=0.05):
    """LaMa inpainting for comma-separated path batches."""

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ModelManager(name="lama", device=device)
    config = build_config()

    for img_path, mask_path, output_path in zip(img_paths, mask_paths, output_paths):
        image = cv2.imread(img_path)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise FileNotFoundError(f"Failed to read image: {img_path}")
        if mask is None:
            raise FileNotFoundError(f"Failed to read mask: {mask_path}")

        mask = (mask > 127).astype(np.uint8) * 255
        mask = dilate_mask(mask, dilate_ratio)

        result = model(image, mask, config)
        if result.dtype in [np.float32, np.float64]:
            if result.max() <= 1.0:
                result = (result * 255.0).astype(np.uint8)
            else:
                result = np.clip(result, 0, 255).astype(np.uint8)
        elif result.dtype != np.uint8:
            result = np.clip(result, 0, 255).astype(np.uint8)

        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(result).save(output_path)
        print(f"LaMa inpainting complete! Result: {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--img_paths", type=str, required=True, help="Comma-separated input image paths")
    parser.add_argument("--mask_paths", type=str, required=True, help="Comma-separated input mask paths")
    parser.add_argument("--output_paths", type=str, required=True, help="Comma-separated output image paths")
    parser.add_argument("--dilate_ratio", type=float, default=0.05)

    args = parser.parse_args()
    img_paths = parse_comma_list(args.img_paths)
    mask_paths = parse_comma_list(args.mask_paths)
    output_paths = parse_comma_list(args.output_paths)

    if not (len(img_paths) == len(mask_paths) == len(output_paths)):
        raise ValueError(
            "Length mismatch: img_paths, mask_paths, and output_paths must have the same number of items. "
            f"Got {len(img_paths)}, {len(mask_paths)}, {len(output_paths)}"
        )

    run_inpainting_batch(img_paths, mask_paths, output_paths, args.dilate_ratio)
