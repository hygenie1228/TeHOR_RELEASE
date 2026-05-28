# -*- coding: utf-8 -*-
# @Organization  : Alibaba XR-Lab
# @Author        : Peihao Li
# @Email         : liphao99@gmail.com
# @Time          : 2025-03-19 12:47:58
# @Function      : image to pose process pipeline
import gc
import json
import os
import sys
import time

import argparse
import numpy as np
import torch

from pose_utils.inference_utils import get_camera_parameters

# Reuse the full pose-estimation pipeline from the (rolled-back) video script.
from video2motion import Video2MotionPipeline, load_video


def save_single_result(
    out_json_path,
    frame_id,
    poses,
    betas,
    transl,
    K,
    img_wh,
    pad_ratio,
    downsample_factor,
):
    """
    Save a single-frame SMPL-X parameter dict in the format expected by
    `LHM/runners/infer/utils.py`.
    """
    K_np = K[0].detach().cpu().numpy()

    i = int(frame_id)
    smplx_param = {
        "betas": betas[i].tolist(),
        "root_pose": poses[i, 0].tolist(),
        "body_pose": poses[i, 1:22].tolist(),
        "jaw_pose": poses[i, 22].tolist(),
        "leye_pose": [0.0, 0.0, 0.0],
        "reye_pose": [0.0, 0.0, 0.0],
        "lhand_pose": poses[i, 25:40].tolist(),
        "rhand_pose": poses[i, 40:55].tolist(),
        "trans": transl[i].tolist(),
        "focal": [float(K_np[0, 0]), float(K_np[1, 1])],
        "princpt": [float(K_np[0, 2]), float(K_np[1, 2])],
        "img_size_wh": [int(img_wh[0]), int(img_wh[1])],
        "pad_ratio": float(pad_ratio),
    }

    # If we downsampled the image before pose estimation, rescale focal/principal point
    # back to match the original (real) image size.
    if downsample_factor and downsample_factor > 0:
        smplx_param["focal"] = [
            smplx_param["focal"][0] / downsample_factor,
            smplx_param["focal"][1] / downsample_factor,
        ]
        smplx_param["princpt"] = [
            smplx_param["princpt"][0] / downsample_factor,
            smplx_param["princpt"][1] / downsample_factor,
        ]

    out_dir = os.path.dirname(out_json_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(out_json_path, "w") as f:
        json.dump(smplx_param, f)


class Image2PosePipeline(Video2MotionPipeline):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def load_image(self, image_path):
        """
        Build pseudo-video inputs for image pose estimation without tracker.

        Returns:
            all_frames (List[np.ndarray]): repeated BGR frames.
            frame_ids (np.ndarray): [0, 1, ..., T-1].
            bboxes (np.ndarray): repeated xyxy bbox for each frame.
            raw_H, raw_W, real_H, real_W, downsample_factor
        """
        # Reuse exactly the same image loading path as video2motion.load_video()
        # so `video2motion.py --video_path image.png` and image2pose start from
        # identical preprocessed frames.
        (
            all_frames,
            raw_H,
            raw_W,
            fps,
            _offset_w,
            _offset_h,
            real_H,
            real_W,
            downsample_factor,
        ) = load_video(
            image_path,
            pad_ratio=self.pad_ratio,
            max_resolution=self.MAX_RESOLUTION,
        )
        self.fps = fps

        ref_frame = all_frames[0]
        det_results, _ = self.keypoint_detector.compute_bbox(ref_frame)

        if len(det_results) > 0:
            # Keep the largest person bbox for single-subject inference.
            det_bboxes = np.array([d["bbox"] for d in det_results], dtype=np.float32)
            areas = (det_bboxes[:, 2] - det_bboxes[:, 0]) * (
                det_bboxes[:, 3] - det_bboxes[:, 1]
            )
            bbox_xyxy = det_bboxes[int(np.argmax(areas))]
        else:
            # Fallback to full-frame bbox if person detection fails.
            h, w = ref_frame.shape[:2]
            bbox_xyxy = np.array([0.0, 0.0, float(w - 1), float(h - 1)], dtype=np.float32)

        video_length = len(all_frames)
        frame_ids = np.arange(video_length, dtype=np.int32)
        bboxes = np.repeat(bbox_xyxy[None, :], video_length, axis=0)
        return (
            all_frames,
            frame_ids,
            bboxes,
            raw_H,
            raw_W,
            real_H,
            real_W,
            downsample_factor,
        )

    def __call__(self, image_path, output_path):
        start = time.time()

        (
            all_frames,
            frame_ids,
            bboxes,
            raw_H,
            raw_W,
            real_H,
            real_W,
            downsample_factor,
        ) = self.load_image(
            image_path
        )
        video_length = len(all_frames)

        raw_K = get_camera_parameters(
            max(raw_H, raw_W), fov=self.fov, p_x=None, p_y=None, device=self.device
        )
        raw_K[..., 0, -1] = raw_W / 2
        raw_K[..., 1, -1] = raw_H / 2

        try:
            frames = [all_frames[i] for i in frame_ids]
            bboxes, keypoints = self.detect_keypoint2d(bboxes, frames)
            gc.collect()
            torch.cuda.empty_cache()

            poses, betas, transl, _verts = self.estimate_pose(
                frame_ids, frames, keypoints, bboxes, raw_K, video_length
            )
        except Exception as e:
            import traceback
            print(f"[image2pose] failed: {repr(e)}")
            print(traceback.format_exc())
            # Conservative fallback: write zeros so downstream code can still run.
            poses = np.zeros((video_length, 55, 3), dtype=np.float32)
            betas = np.zeros((video_length, 10), dtype=np.float32)
            transl = np.zeros((video_length, 3), dtype=np.float32)
            frame_ids = [0]

        # Only save the first frame's parameters.
        if isinstance(frame_ids, np.ndarray):
            frame_ids = frame_ids.tolist()
        if len(frame_ids) == 0:
            frame_ids = [0]
        frame_id = frame_ids[0]

        if output_path.lower().endswith(".json"):
            out_json_path = output_path
        else:
            os.makedirs(output_path, exist_ok=True)
            out_json_path = os.path.join(output_path, "smplx_param.json")

        save_single_result(
            out_json_path=out_json_path,
            frame_id=frame_id,
            poses=poses,
            betas=betas,
            transl=transl,
            K=raw_K,
            img_wh=(real_W, real_H),
            pad_ratio=self.pad_ratio,
            downsample_factor=downsample_factor,
        )

        duration = time.time() - start
        print(f"{image_path} processing completed, duration: {duration:.2f}s")
        return out_json_path


def get_parse():
    parser = argparse.ArgumentParser(description="Image to pose process pipeline")
    parser.add_argument("--image_path", type=str, required=True)
    parser.add_argument("--output_path", type=str, default="./train_data/custom_motion")
    parser.add_argument(
        "--model_path",
        type=str,
        default="./data/human_model_files",
        help="model_path",
    )
    parser.add_argument(
        "--pad_ratio",
        type=float,
        default=0.0,
        help="padding images for more accurate estimation results",
    )
    parser.add_argument(
        "--kp_mode",
        type=str,
        default="vitpose",
        help="only ViTPose is supported currently",
    )
    parser.add_argument(
        "--fitting_steps",
        nargs="+",
        type=int,
        default=[30, 50],
        help="Number of iterations for the two-stage fitting in SMPLify",
    )
    parser.add_argument("--visualize", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    opt = get_parse()
    assert torch.cuda.is_available(), "CUDA is not available, please check your environment"
    assert os.path.exists(opt.image_path), f"Image does not exist: {opt.image_path}"

    FOV = 60  # follow the setting of multihmr
    device = torch.device("cuda:0")

    pipeline = Image2PosePipeline(
        opt.model_path,
        device,
        kp_mode=opt.kp_mode,
        visualize=opt.visualize,
        pad_ratio=opt.pad_ratio,
        fov=FOV,
    )
    pipeline(opt.image_path, opt.output_path)

