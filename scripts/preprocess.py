import os
import sys
import subprocess
import json
import cv2
import numpy as np
from tqdm import tqdm

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from lib.utils.image_ops import expand_bbox, safe_crop_with_warpaffine
from lib.utils.vlm_utils import run_vlm

def parse_args():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpu', type=str, default='0')
    parser.add_argument('--img_path', '--img-path', type=str, required=True, dest='img_path')
    parser.add_argument('--exp_dir', '--exp-dir', type=str, required=True, dest='exp_dir')
    args = parser.parse_args()
    return args

def run_command_with_gpu(cmd, gpu, cwd=None):
    env = os.environ.copy()
    if gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    subprocess.run(cmd, check=True, env=env, cwd=cwd)


def run_crop_and_pack_images(exp_dir):
    orig_image = cv2.imread(f"{exp_dir}/png/image.png")
    human_mask = cv2.imread(f"{exp_dir}/png/human_mask.png", cv2.IMREAD_GRAYSCALE)
    object_mask = cv2.imread(f"{exp_dir}/png/object_mask.png", cv2.IMREAD_GRAYSCALE)
    mask = cv2.imread(f"{exp_dir}/png/mask.png", cv2.IMREAD_GRAYSCALE)
    human_image = orig_image.copy()
    object_image = orig_image.copy()

    combined_mask = mask.copy()
    x, y, w, h = cv2.boundingRect(combined_mask)
    bbox = (x, y, x + w, y + h)
    expanded_bbox = expand_bbox(bbox, ratio=1.25, img_shape=orig_image.shape)
    orig_cropped = safe_crop_with_warpaffine(orig_image, expanded_bbox)
    human_mask_cropped = safe_crop_with_warpaffine(human_mask, expanded_bbox)
    object_mask_cropped = safe_crop_with_warpaffine(object_mask, expanded_bbox)
    mask_cropped = safe_crop_with_warpaffine(mask, expanded_bbox)

    x, y, w, h = cv2.boundingRect(human_mask)
    human_bbox = (x, y, x + w, y + h)
    human_expanded_bbox = expand_bbox(human_bbox, ratio=1.25, img_shape=orig_image.shape)
    human_cropped = safe_crop_with_warpaffine(np.concatenate((human_image, human_mask[:, :, None]), -1), human_expanded_bbox)
    object_mask_human_centered = safe_crop_with_warpaffine(object_mask, human_expanded_bbox)

    x, y, w, h = cv2.boundingRect(object_mask)
    object_bbox = (x, y, x + w, y + h)
    object_expanded_bbox = expand_bbox(object_bbox, ratio=1.25, img_shape=orig_image.shape)
    object_cropped = safe_crop_with_warpaffine(np.concatenate((object_image, object_mask[:, :, None]), -1), object_expanded_bbox)
    human_mask_object_centered = safe_crop_with_warpaffine(human_mask, object_expanded_bbox)

    cv2.imwrite(f"{exp_dir}/png/image.png", orig_cropped)
    cv2.imwrite(f"{exp_dir}/png/human_image.png", human_cropped)
    cv2.imwrite(f"{exp_dir}/png/object_image.png", object_cropped)
    cv2.imwrite(f"{exp_dir}/png/human_mask.png", human_mask_cropped)
    cv2.imwrite(f"{exp_dir}/png/object_mask.png", object_mask_cropped)
    cv2.imwrite(f"{exp_dir}/png/human_mask_object_centered.png", human_mask_object_centered)
    cv2.imwrite(f"{exp_dir}/png/object_mask_human_centered.png", object_mask_human_centered)
    cv2.imwrite(f"{exp_dir}/png/mask.png", mask_cropped)

    warp_meta = {
        "combined_bbox": [int(v) for v in expanded_bbox],
        "human_bbox": [int(v) for v in human_expanded_bbox],
        "object_bbox": [int(v) for v in object_expanded_bbox],
    }
    return warp_meta

def run_image_segmentation(img_path, exp_dir, object_name, gpu):
    image_path = f"{exp_dir}/png/image.png"
    source_image_path = img_path if os.path.isfile(img_path) else f"data/datasets/open3dhoi_gt/{img_path}/image.jpg"
    image = cv2.imread(source_image_path)
    if image is None:
        raise FileNotFoundError(f"Failed to read image: {source_image_path}")

    h, w = image.shape[:2]
    max_side = max(h, w)
    if max_side > 1024:
        scale = 1024.0 / float(max_side)
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        image = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)

    cv2.imwrite(image_path, image)

    img_paths = f"{exp_dir}/png/image.png, {exp_dir}/png/image.png"
    captions = f"human, {object_name}"
    output_paths = f"{exp_dir}/png/human_mask.png, {exp_dir}/png/object_mask.png"

    cmd = [
        sys.executable,
        "engine/SegmentAPI/run.py",
        "--img_paths",
        img_paths,
        "--captions",
        captions,
        "--output_paths",
        output_paths,
    ]
    run_command_with_gpu(cmd, gpu)

    human_mask = cv2.imread(f"{exp_dir}/png/human_mask.png", cv2.IMREAD_GRAYSCALE)
    object_mask = cv2.imread(f"{exp_dir}/png/object_mask.png", cv2.IMREAD_GRAYSCALE)
    mask = (human_mask + object_mask).clip(0, 255).astype(np.uint8)
    cv2.imwrite(f"{exp_dir}/png/mask.png", mask)


def run_inpainting(exp_dir, obj_name, gpu):
    # 1) Background: use LaMa with the union mask.
    lama_cmd = [
        sys.executable,
        "engine/InpaintAPI/run_lama.py",
        "--img_paths",
        f"{exp_dir}/png/image.png",
        "--mask_paths",
        f"{exp_dir}/png/mask.png",
        "--output_paths",
        f"{exp_dir}/processed/background.png",
    ]
    run_command_with_gpu(lama_cmd, gpu)

    # 2) Human/Object cutouts: use SmartEraser.
    img_paths = f"{exp_dir}/png/human_image.png, {exp_dir}/png/object_image.png"
    mask_paths = f"{exp_dir}/png/object_mask_human_centered.png, {exp_dir}/png/human_mask_object_centered.png"
    out_paths = f"{exp_dir}/processed/human_image.png, {exp_dir}/processed/object_image.png"
    prompts = f"human-only image, {obj_name}-only image"
    negative_prompts = f"{obj_name}, human"

    # SmartEraser settings (do not modify SmartEraser itself).
    checkpoint_dir = os.environ.get(
        "SMARTERASER_CHECKPOINT_DIR",
        "data/smart-eraser",
    )
    clip_dir = os.environ.get(
        "SMARTERASER_CLIP_DIR",
        "data/clip-vit-large-patch14",
    )

    smarteraser_cmd = [
        sys.executable,
        "engine/InpaintAPI/run_smarteraser.py",
        "--img_paths",
        img_paths,
        "--mask_paths",
        mask_paths,
        "--output_paths",
        out_paths,
        "--checkpoint_dir",
        checkpoint_dir,
        "--clip_dir",
        clip_dir,
        "--clip_vtexts",
        prompts,
        "--clip_vnegatives",
        negative_prompts,
    ]
    run_command_with_gpu(smarteraser_cmd, gpu)



def run_resegmentation(exp_dir, warp_meta, gpu):
    img_paths = f"{exp_dir}/processed/human_image.png, {exp_dir}/processed/object_image.png"
    mask_paths = f"{exp_dir}/png/human_image.png, {exp_dir}/png/object_image.png"
    output_paths = f"{exp_dir}/processed/human_mask.png, {exp_dir}/processed/object_mask.png"

    cmd = [
        sys.executable,
        "engine/SegmentAPI/run_from_mask.py",
        "--img_paths",
        img_paths,
        "--mask_paths",
        mask_paths,
        "--output_paths",
        output_paths,
    ]
    run_command_with_gpu(cmd, gpu)

    ref_bbox = warp_meta["combined_bbox"]
    ref_w = int(ref_bbox[2] - ref_bbox[0])
    ref_h = int(ref_bbox[3] - ref_bbox[1])

    def restore_to_reference(mask, src_bbox, ref_bbox, out_size):
        dx = float(src_bbox[0] - ref_bbox[0])
        dy = float(src_bbox[1] - ref_bbox[1])
        matrix = np.float32([[1, 0, dx], [0, 1, dy]])
        return cv2.warpAffine(mask, matrix, out_size, borderValue=0)

    image = cv2.imread(f"{exp_dir}/png/image.png")
    cv2.imwrite(f"{exp_dir}/processed/image.png", image)
    human_image = cv2.imread(f"{exp_dir}/processed/human_image.png")
    object_image = cv2.imread(f"{exp_dir}/processed/object_image.png")
    human_mask = cv2.imread(f"{exp_dir}/processed/human_mask.png", cv2.IMREAD_GRAYSCALE)
    object_mask = cv2.imread(f"{exp_dir}/processed/object_mask.png", cv2.IMREAD_GRAYSCALE)

    human_mask_in_ref = restore_to_reference(
        human_mask,
        warp_meta["human_bbox"],
        ref_bbox,
        (ref_w, ref_h),
    )
    object_mask_in_ref = restore_to_reference(
        object_mask,
        warp_meta["object_bbox"],
        ref_bbox,
        (ref_w, ref_h),
    )

    human_image = np.concatenate((human_image, human_mask[:, :, None]), -1)
    object_image = np.concatenate((object_image, object_mask[:, :, None]), -1)
    cv2.imwrite(f"{exp_dir}/processed/human_image.png", human_image)
    cv2.imwrite(f"{exp_dir}/processed/object_image.png", object_image)
    cv2.imwrite(f"{exp_dir}/processed/human_mask.png", human_mask_in_ref)
    cv2.imwrite(f"{exp_dir}/processed/object_mask.png", object_mask_in_ref)
    
    mask = (human_mask_in_ref + object_mask_in_ref).clip(0, 255).astype(np.uint8)
    cv2.imwrite(f"{exp_dir}/processed/mask.png", mask)
    

def run_human_reconstruction(exp_dir, gpu, model_name="LHM-1B-HF"):
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    lhm_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "thirdparties", "LHM"))
    abs_exp_dir = os.path.abspath(exp_dir)
    lhm_setup_script = os.path.join(repo_root, "scripts", "_install", "lhm_setup.sh")

    if os.path.isfile(lhm_setup_script):
        print("Running LHM compatibility setup...")
        subprocess.run(["bash", lhm_setup_script], check=True, cwd=repo_root)

    cmd = [
        sys.executable,
        "-m",
        "LHM.launch",
        "infer.human_lrm",
        f"model_name={model_name}",
        f"image_input={abs_exp_dir}/processed/image.png",
        f"exp_dir={abs_exp_dir}/human",
    ]

    run_command_with_gpu(cmd, gpu, cwd=lhm_root)

def run_object_reconstruction(exp_dir, gpu, model_name="microsoft/TRELLIS-image-large", seed=1):
    """
    Run TRELLIS image-to-3D from exp_dir/processed/object_image.png.
    Export:
      - exp_dir/object/model.ply (3D Gaussian)
      - exp_dir/object/model.obj (mesh geometry)
    """
    abs_exp_dir = os.path.abspath(exp_dir)

    cmd = [
        sys.executable,
        "engine/TRELLIS/run.py",
        f"--gpu={gpu}",
        f"--exp_dir={abs_exp_dir}",
        f"--model_name={model_name}",
        f"--seed={seed}",
    ]
    run_command_with_gpu(cmd, gpu)


def main():
    args = parse_args()
    img_path = args.img_path
    exp_dir = args.exp_dir

    os.makedirs(exp_dir, exist_ok=True)
    os.makedirs(f"{exp_dir}/png", exist_ok=True)
    os.makedirs(f"{exp_dir}/processed", exist_ok=True)

    # Run VLM - Image Captioning
    if not os.path.isfile(f"{exp_dir}/prompts.json"):
        print(f"[{img_path}] Running VLM...")
        prompts = run_vlm(img_path)
        with open(f"{exp_dir}/prompts.json", "w") as f:
            json.dump(prompts, f, ensure_ascii=False, indent=2)
    else:
        with open(f"{exp_dir}/prompts.json", "r") as f:
            prompts = json.load(f)

    # Image Preprocessing
    if not os.path.isfile(f"{exp_dir}/processed/mask.png"):
        print(f"[{img_path}] Running image preprocessing...")
        run_image_segmentation(img_path, exp_dir, prompts["interacting_object"], args.gpu)
        warp_meta = run_crop_and_pack_images(exp_dir)
        run_inpainting(exp_dir, prompts["interacting_object"], args.gpu)
        run_resegmentation(exp_dir, warp_meta, args.gpu)

    # Initial Human Reconstruction
    if not os.path.isfile(f"{exp_dir}/human/gs_model.npz"):
        print(f"[{img_path}] Running initial human reconstruction...")
        run_human_reconstruction(exp_dir, args.gpu)
        
    # Initial Object Reconstruction
    if not os.path.isfile(f"{exp_dir}/object/gs_model.ply"):
        print(f"[{img_path}] Running initial object reconstruction...")
        run_object_reconstruction(exp_dir, args.gpu)

    print(f"[{img_path}] Preprocessing complete.")
        
if __name__ == "__main__":
    main()