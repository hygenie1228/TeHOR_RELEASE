import argparse
import os
import cv2
import torch
import numpy as np
from PIL import Image

import GroundingDINO.groundingdino.datasets.transforms as T
from GroundingDINO.groundingdino.models import build_model
from GroundingDINO.groundingdino.util.slconfig import SLConfig
from GroundingDINO.groundingdino.util.utils import clean_state_dict, get_phrases_from_posmap

from segment_anything.segment_anything import build_sam_hq, SamPredictor


def load_image(image_path):
    image_pil = Image.open(image_path).convert("RGB")
    transform = T.Compose([
        T.RandomResize([800], max_size=1333),
        T.ToTensor(),
        T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    image_tensor, _ = transform(image_pil, None)
    return image_pil, image_tensor

def load_grounding_model(config_path, ckpt_path, device):
    args = SLConfig.fromfile(config_path)
    args.device = device
    model = build_model(args)
    ckpt = torch.load(ckpt_path, map_location="cpu")
    model.load_state_dict(clean_state_dict(ckpt["model"]), strict=False)
    model.eval()
    return model

def get_boxes_from_caption(model, image, caption, box_thresh, text_thresh, device):
    caption = caption.lower().strip()
    if not caption.endswith("."):
        caption += "."
    model = model.to(device)
    image = image.to(device)

    with torch.no_grad():
        outputs = model(image[None], captions=[caption])
    logits = outputs["pred_logits"].sigmoid()[0]
    boxes = outputs["pred_boxes"][0]

    filt_mask = logits.max(dim=1)[0] > box_thresh
    boxes = boxes[filt_mask]
    logits = logits[filt_mask]

    return boxes, logits


def parse_comma_list(value):
    items = [x.strip() for x in value.split(",")]
    items = [x for x in items if x]
    return items


def load_mask_array(mask_path):
    mask_pil = Image.open(mask_path)

    # If RGBA/LA has useful alpha, use alpha channel as mask source.
    if "A" in mask_pil.getbands():
        alpha = np.array(mask_pil.getchannel("A"), dtype=np.uint8)
        if np.any(alpha != 255):
            return alpha

    return np.array(mask_pil.convert("L"), dtype=np.uint8)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--img_paths", type=str, required=True, help="Comma-separated image paths")
    parser.add_argument("--mask_paths", type=str, required=True, help="Comma-separated mask paths")
    parser.add_argument("--output_paths", type=str, required=True, help="Comma-separated output paths")
    args = parser.parse_args()

    img_paths = parse_comma_list(args.img_paths)
    mask_paths = parse_comma_list(args.mask_paths)
    output_paths = parse_comma_list(args.output_paths)

    if not (len(img_paths) == len(mask_paths) == len(output_paths)):
        raise ValueError(
            "Length mismatch: img_paths, mask_paths, and output_paths must have the same number of items. "
            f"Got {len(img_paths)}, {len(mask_paths)}, {len(output_paths)}"
        )

    # === config ===
    config_file = './engine/SegmentAPI/GroundingDINO/groundingdino/config/GroundingDINO_SwinT_OGC.py'
    grounding_ckpt = 'data/segmentation/groundingdino_swint_ogc.pth'
    sam_hq_ckpt = 'data/segmentation/sam_hq_vit_h.pth'
    device = "cuda" if torch.cuda.is_available() else "cpu"
    box_threshold = 0.3
    text_threshold = 0.25

    # === load models ===
    # run_from_mask only needs SAM-HQ; keeping GroundingDINO out avoids unnecessary load cost.
    sam = build_sam_hq(checkpoint=sam_hq_ckpt).to(device)
    predictor = SamPredictor(sam)

    for img_path, mask_path, output_path in zip(img_paths, mask_paths, output_paths):
        image_pil, _ = load_image(img_path)

        mask = load_mask_array(mask_path)
        ys, xs = np.where(mask > 127)
        if ys.size == 0 or xs.size == 0:
            raise RuntimeError(f"Mask has no positive region (>127): {mask_path}")

        x1, y1 = xs.min(), ys.min()
        x2, y2 = xs.max(), ys.max()

        cx = (x1 + x2) / 2
        cy = (y1 + y2) / 2
        w = x2 - x1
        h = y2 - y1
        boxes = torch.tensor([[cx, cy, w, h]]).float().to(device)

        # === preprocess for SAM ===
        image_cv = cv2.cvtColor(cv2.imread(img_path), cv2.COLOR_BGR2RGB)
        predictor.set_image(image_cv)

        W, H = image_pil.size
        boxes_xyxy = boxes  # already in pixel units (cx, cy, w, h)
        boxes_xyxy[:, :2] -= boxes_xyxy[:, 2:] / 2
        boxes_xyxy[:, 2:] += boxes_xyxy[:, :2]
        transformed_boxes = predictor.transform.apply_boxes_torch(boxes_xyxy, image_cv.shape[:2]).to(device)

        # === run SAM ===
        masks, _, _ = predictor.predict_torch(
            point_coords=None,
            point_labels=None,
            boxes=transformed_boxes,
            multimask_output=False,
        )

        final_mask = masks[0, 0].cpu().numpy().astype(np.uint8) * 255
        output_dir = os.path.dirname(output_path)
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
        cv2.imwrite(output_path, final_mask)
        print(f"Saved mask to {output_path}")