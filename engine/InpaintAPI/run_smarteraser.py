import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageFilter


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--img_paths", required=True, type=str, help="Comma-separated image paths")
    p.add_argument("--mask_paths", required=True, type=str, help="Comma-separated mask paths")
    p.add_argument("--output_paths", required=True, type=str, help="Comma-separated output paths")
    p.add_argument("--checkpoint_dir", required=True, type=str)
    p.add_argument("--clip_dir", required=True, type=str)
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--scale", type=float, default=1.5)
    p.add_argument("--seed", type=int, default=1767861908)
    p.add_argument("--weight_dtype", type=str, default="float32", choices=["float32", "float16"])
    p.add_argument("--dilate_ratio", type=float, default=0.02)
    p.add_argument("--clip_vtexts", type=str, default=None, help="Comma-separated positive prompts per input")
    p.add_argument("--clip_vnegatives", type=str, default=None, help="Comma-separated negative prompts per input")
    return p.parse_args()


def parse_comma_list(value: str):
    items = [x.strip() for x in value.split(",")]
    return [x for x in items if x]


def dilate_mask(mask: Image.Image, dilate_ratio: float) -> Image.Image:
    if dilate_ratio <= 0:
        return mask
    mask_arr = np.array(mask, dtype=np.uint8)
    ys, xs = np.where(mask_arr > 0)
    if ys.size == 0 or xs.size == 0:
        return mask
    bbox_w = int(xs.max() - xs.min() + 1)
    bbox_h = int(ys.max() - ys.min() + 1)
    radius = int(round(max(bbox_w, bbox_h) * dilate_ratio))
    if radius < 1:
        return mask
    kernel_size = radius * 2 + 1
    return mask.filter(ImageFilter.MaxFilter(size=kernel_size))


def apply_gray_on_mask(image: Image.Image, mask: Image.Image, gray_value: int = 255) -> Image.Image:
    gray_layer = Image.new("RGB", image.size, color=(gray_value, gray_value, gray_value))
    return Image.composite(gray_layer, image, mask)


class PromptOverrideTokenizer:
    def __init__(self, base_tokenizer, prompt_text: str = None, negative_text: str = None):
        self.base_tokenizer = base_tokenizer
        self.prompt_text = prompt_text
        self.negative_text = negative_text

    def __call__(self, text, *args, **kwargs):
        if text == "Remove the instance of" and self.prompt_text is not None:
            text = self.prompt_text
        elif text == "" and self.negative_text is not None:
            text = self.negative_text
        return self.base_tokenizer(text, *args, **kwargs)

    def __getattr__(self, name):
        return getattr(self.base_tokenizer, name)


def main():
    args = parse_args()
    img_paths = [Path(p) for p in parse_comma_list(args.img_paths)]
    mask_paths = [Path(p) for p in parse_comma_list(args.mask_paths)]
    out_paths = [Path(p) for p in parse_comma_list(args.output_paths)]

    if not (len(img_paths) == len(mask_paths) == len(out_paths)):
        raise ValueError(
            "Length mismatch: img_paths, mask_paths, and output_paths must have the same number of items. "
            f"Got {len(img_paths)}, {len(mask_paths)}, {len(out_paths)}"
        )

    for img_path, mask_path, out_path in zip(img_paths, mask_paths, out_paths):
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if not img_path.is_file():
            raise FileNotFoundError(f"Image not found: {img_path}")
        if not mask_path.is_file():
            raise FileNotFoundError(f"Mask not found: {mask_path}")

    checkpoint_dir = Path(args.checkpoint_dir)
    clip_dir = Path(args.clip_dir)
    if not checkpoint_dir.exists():
        raise FileNotFoundError(
            f"SmartEraser checkpoint_dir not found: {checkpoint_dir}. "
            "Download weights and pass --checkpoint_dir accordingly."
        )
    if not clip_dir.exists():
        raise FileNotFoundError(
            f"SmartEraser clip_dir not found: {clip_dir}. "
            "Download CLIP weights and pass --clip_dir accordingly."
        )

    if not torch.cuda.is_available():
        raise RuntimeError("SmartEraser inference requires CUDA, but torch.cuda.is_available() is False.")

    repo_root = Path(__file__).resolve().parents[2]
    se_root = repo_root / "thirdparties" / "SmartEraser" / "Model_framework"
    if not se_root.is_dir():
        raise FileNotFoundError(f"SmartEraser Model_framework not found at: {se_root}")

    sys.path.insert(0, str(se_root))

    # Import without modifying SmartEraser code.
    from app_remove import MVRemoverController  # type: ignore

    weight_dtype = torch.float16 if args.weight_dtype == "float16" else torch.float32
    controller = MVRemoverController(weight_dtype, str(checkpoint_dir), str(clip_dir))
    base_tokenizer = controller.tokenizer

    def resolve_per_item(list_value, item_count, arg_name):
        values = [None] * item_count
        if list_value:
            parsed = parse_comma_list(list_value)
            if len(parsed) == 1:
                values = parsed * item_count
            elif len(parsed) == item_count:
                values = parsed
            else:
                raise ValueError(
                    f"{arg_name} length must be 1 or match the number of inputs. "
                    f"Got {len(parsed)} values for {item_count} inputs."
                )
        return values

    prompt_per_item = resolve_per_item(args.clip_vtexts, len(img_paths), "clip_vtexts")
    negative_per_item = resolve_per_item(args.clip_vnegatives, len(img_paths), "clip_vnegatives")

    for img_path, mask_path, out_path, prompt_text, negative_text in zip(
        img_paths, mask_paths, out_paths, prompt_per_item, negative_per_item
    ):
        image = Image.open(img_path).convert("RGB")
        mask = Image.open(mask_path).convert("L")

        if not np.any(np.array(mask, dtype=np.uint8)):
            image.save(out_path)
            continue
        image = apply_gray_on_mask(image, mask)
        mask = dilate_mask(mask, args.dilate_ratio)

        negative_text = negative_text + ", background noise, noisy patterns, blurred, grain, noise, artifact"

        controller.tokenizer = (
            PromptOverrideTokenizer(base_tokenizer, prompt_text=prompt_text, negative_text=negative_text)
            if (prompt_text is not None or negative_text is not None)
            else base_tokenizer
        )
        
        input_image = {
            "image": image,
            "mask": mask,
        }

        outputs, _ = controller.infer(
            input_image=input_image,
            ddim_steps=args.steps,
            scale=args.scale,
            seed=args.seed,
        )
        if not outputs:
            raise RuntimeError(f"SmartEraser returned no outputs for: {img_path}")

        outputs[0].save(out_path)


if __name__ == "__main__":
    main()

