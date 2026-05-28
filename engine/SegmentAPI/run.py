import argparse
import cv2
import torch
import numpy as np
from PIL import Image

import GroundingDINO.groundingdino.datasets.transforms as T
from GroundingDINO.groundingdino.models import build_model
from GroundingDINO.groundingdino.util.slconfig import SLConfig
from GroundingDINO.groundingdino.util.utils import clean_state_dict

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


def get_boxes_from_caption(model, image, caption, box_thresh, device):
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--img_path", type=str, required=False, help="Single image path (legacy)")
    parser.add_argument("--img_paths", type=str, required=False, help="Comma-separated image paths")
    parser.add_argument("--captions", type=str, required=True, help="Comma-separated captions, e.g. human,air_cushion")
    parser.add_argument("--output_paths", type=str, required=True, help="Comma-separated output paths")
    args = parser.parse_args()

    if getattr(args, "img_paths", None):
        img_paths = parse_comma_list(args.img_paths)
    elif getattr(args, "img_path", None):
        img_paths = parse_comma_list(args.img_path)
    else:
        raise ValueError("Provide either --img_path or --img_paths")

    captions = parse_comma_list(args.captions)
    output_paths = parse_comma_list(args.output_paths)
    n_imgs = len(img_paths)
    n_caps = len(captions)

    if len(output_paths) == 0:
        raise ValueError("No output_paths provided")

    # Two possible calling conventions:
    # 1) "zip mode": len(img_paths) == len(captions) == len(output_paths)
    #    -> pair (img_paths[i], captions[i]) -> output_paths[i]
    # 2) "product mode": len(output_paths) == len(img_paths) * len(captions)
    #    -> for each image, run all captions and write in row-major order:
    #       output_paths[img_i * n_caps + cap_i]
    zip_mode = (n_imgs == n_caps) and (len(output_paths) == n_imgs)
    product_mode = (len(output_paths) == n_imgs * n_caps)

    if not (zip_mode or product_mode):
        raise ValueError(
            "output_paths length mismatch. Expected either:\n"
            f"- zip mode: len(img_paths)==len(captions)==len(output_paths) ({n_imgs})\n"
            f"- product mode: len(output_paths)==n_imgs*n_caps ({n_imgs*n_caps})\n"
            f"Got n_imgs={n_imgs}, n_caps={n_caps}, len(output_paths)={len(output_paths)}"
        )
    if len(captions) == 0:
        raise ValueError("No captions provided")

    config_file = "./engine/SegmentAPI/GroundingDINO/groundingdino/config/GroundingDINO_SwinT_OGC.py"
    grounding_ckpt = "data/segmentation/groundingdino_swint_ogc.pth"
    sam_hq_ckpt = "data/segmentation/sam_hq_vit_h.pth"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    box_threshold = 0.3

    grounding_model = load_grounding_model(config_file, grounding_ckpt, device)
    sam = build_sam_hq(checkpoint=sam_hq_ckpt).to(device)
    predictor = SamPredictor(sam)

    if zip_mode:
        # Pair-wise processing (same index across img/caption/output).
        for i in range(n_imgs):
            img_path = img_paths[i]
            caption = captions[i]
            output_path = output_paths[i]

            image_pil, image_tensor = load_image(img_path)
            image_cv = cv2.cvtColor(cv2.imread(img_path), cv2.COLOR_BGR2RGB)
            predictor.set_image(image_cv)
            W, H = image_pil.size

            boxes, _ = get_boxes_from_caption(
                grounding_model, image_tensor, caption, box_threshold, device
            )
            if boxes.shape[0] == 0:
                raise RuntimeError(f"No box found for caption: {caption}")

            boxes_xyxy = boxes * torch.tensor([W, H, W, H]).to(device)
            boxes_xyxy[:, :2] -= boxes_xyxy[:, 2:] / 2
            boxes_xyxy[:, 2:] += boxes_xyxy[:, :2]
            transformed_boxes = predictor.transform.apply_boxes_torch(
                boxes_xyxy, image_cv.shape[:2]
            ).to(device)

            masks, _, _ = predictor.predict_torch(
                point_coords=None,
                point_labels=None,
                boxes=transformed_boxes,
                multimask_output=False,
            )
            final_mask = masks[0, 0].cpu().numpy().astype(np.uint8) * 255
            cv2.imwrite(output_path, final_mask)
            print(f"Saved mask to {output_path}")
    else:
        # Product mode: for each image run all captions.
        for img_i, img_path in enumerate(img_paths):
            image_pil, image_tensor = load_image(img_path)
            image_cv = cv2.cvtColor(cv2.imread(img_path), cv2.COLOR_BGR2RGB)
            predictor.set_image(image_cv)
            W, H = image_pil.size

            for cap_i, caption in enumerate(captions):
                out_idx = img_i * n_caps + cap_i
                output_path = output_paths[out_idx]

                boxes, _ = get_boxes_from_caption(
                    grounding_model, image_tensor, caption, box_threshold, device
                )
                if boxes.shape[0] == 0:
                    raise RuntimeError(f"No box found for caption: {caption}")

                boxes_xyxy = boxes * torch.tensor([W, H, W, H]).to(device)
                boxes_xyxy[:, :2] -= boxes_xyxy[:, 2:] / 2
                boxes_xyxy[:, 2:] += boxes_xyxy[:, :2]
                transformed_boxes = predictor.transform.apply_boxes_torch(
                    boxes_xyxy, image_cv.shape[:2]
                ).to(device)

                masks, _, _ = predictor.predict_torch(
                    point_coords=None,
                    point_labels=None,
                    boxes=transformed_boxes,
                    multimask_output=False,
                )
                final_mask = masks[0, 0].cpu().numpy().astype(np.uint8) * 255
                cv2.imwrite(output_path, final_mask)
                print(f"Saved mask to {output_path}")
