import glob
import json
import logging
import os
import pickle
from typing import Dict, Optional, Tuple

import cv2
import numpy as np
import torch
import trimesh

_LOGGER = logging.getLogger(__name__)


def _decode_scalar(value):
    if isinstance(value, bytes):
        return value.decode("utf-8")
    if isinstance(value, np.ndarray) and value.shape == ():
        return _decode_scalar(value.item())
    return value


def load_ann_pkl(ann_pkl: str) -> Dict:
    with open(ann_pkl, "rb") as f:
        ann = pickle.load(f)
    if not isinstance(ann, dict):
        raise ValueError(f"Annotation pkl must be a dict: {ann_pkl}")
    if "human_param" not in ann or "object_param" not in ann or "frame_times" not in ann:
        raise KeyError(f"Missing required keys in annotation pkl: {ann_pkl}")

    human = ann["human_param"]
    obj = ann["object_param"]
    frame_times = [str(_decode_scalar(x)) for x in ann["frame_times"]]
    object_name = str(_decode_scalar(obj["object_name"]))
    gender = str(_decode_scalar(human.get("gender", "neutral")))

    return {
        "frame_times": frame_times,
        "poses": np.asarray(human["poses"], dtype=np.float32),
        "betas": np.asarray(human["betas"], dtype=np.float32),
        "trans_smpl": np.asarray(human["trans"], dtype=np.float32),
        "gender": gender,
        "angles": np.asarray(obj["angle"], dtype=np.float32),
        "trans_obj": np.asarray(obj["trans"], dtype=np.float32),
        "object_name": object_name,
    }


def load_ann_json(human_json: str, object_json: str) -> Dict:
    with open(human_json, "r", encoding="utf-8") as f:
        human = json.load(f)
    with open(object_json, "r", encoding="utf-8") as f:
        obj = json.load(f)

    required_human = ["poses", "betas", "trans"]
    required_obj = ["angle", "trans", "object_name"]
    for key in required_human:
        if key not in human:
            raise KeyError(f"Missing key '{key}' in human json: {human_json}")
    for key in required_obj:
        if key not in obj:
            raise KeyError(f"Missing key '{key}' in object json: {object_json}")

    poses = np.asarray(human["poses"], dtype=np.float32)
    betas = np.asarray(human["betas"], dtype=np.float32)
    trans_smpl = np.asarray(human["trans"], dtype=np.float32)
    angles = np.asarray(obj["angle"], dtype=np.float32)
    trans_obj = np.asarray(obj["trans"], dtype=np.float32)

    num_frames = int(poses.shape[0])
    for name, value in [
        ("betas", betas),
        ("trans", trans_smpl),
        ("angle", angles),
        ("object trans", trans_obj),
    ]:
        if int(value.shape[0]) != num_frames:
            raise ValueError(
                f"Mismatched frame count: poses={num_frames}, {name}={value.shape[0]}"
            )

    frame_times = [f"{i:06d}" for i in range(num_frames)]
    intrinsics = human.get("intrinsics")
    if intrinsics is not None:
        intrinsics = np.asarray(intrinsics, dtype=np.float32).reshape(-1)
    expression = None
    if "expression" in human:
        expression = np.asarray(human["expression"], dtype=np.float32)
    elif "expr" in human:
        expression = np.asarray(human["expr"], dtype=np.float32)
    if expression is not None and int(expression.shape[0]) != num_frames:
        raise ValueError(
            f"Mismatched frame count: poses={num_frames}, expression={expression.shape[0]}"
        )

    return {
        "frame_times": frame_times,
        "poses": poses,
        "betas": betas,
        "trans_smpl": trans_smpl,
        "gender": str(_decode_scalar(human.get("gender", "neutral"))),
        "angles": angles,
        "trans_obj": trans_obj,
        "object_name": str(_decode_scalar(obj["object_name"])),
        "intrinsics": intrinsics,
        "expression": expression,
    }


def _npz_require(z: np.lib.npyio.NpzFile, key: str, path: str) -> np.ndarray:
    if key not in z.files:
        raise KeyError(f"Missing key '{key}' in npz: {path}")
    return z[key]


def _load_human_poses_from_npz(human: np.lib.npyio.NpzFile, human_npz: str) -> np.ndarray:
    """Load SMPL-H poses from split pose keys."""
    split_keys = ("global_orient", "body_pose", "lhand_pose", "rhand_pose")
    if not all(k in human.files for k in split_keys):
        missing = [k for k in split_keys if k not in human.files]
        raise KeyError(
            f"Missing pose keys in npz: {human_npz}. "
            f"Expected split keys {split_keys}; missing={missing}"
        )

    global_orient = np.asarray(human["global_orient"], dtype=np.float32)
    body_pose = np.asarray(human["body_pose"], dtype=np.float32)
    lhand_pose = np.asarray(human["lhand_pose"], dtype=np.float32)
    rhand_pose = np.asarray(human["rhand_pose"], dtype=np.float32)

    num_frames = int(global_orient.shape[0])
    for name, value in [
        ("body_pose", body_pose),
        ("lhand_pose", lhand_pose),
        ("rhand_pose", rhand_pose),
    ]:
        if int(value.shape[0]) != num_frames:
            raise ValueError(
                f"Mismatched frame count in split human pose npz: "
                f"global_orient={num_frames}, {name}={value.shape[0]} ({human_npz!s})"
            )

    return np.concatenate([global_orient, body_pose, lhand_pose, rhand_pose], axis=-1)


def load_ann_npz(human_npz: str, object_npz: str) -> Dict:
    """Load per-frame motion from two npz files (same tensor layout as load_ann_json)."""
    with np.load(human_npz, allow_pickle=True) as human:
        poses = _load_human_poses_from_npz(human, human_npz)
        betas = np.asarray(_npz_require(human, "betas", human_npz), dtype=np.float32)
        trans_smpl = np.asarray(_npz_require(human, "trans", human_npz), dtype=np.float32)

    with np.load(object_npz, allow_pickle=True) as obj:
        angles = np.asarray(_npz_require(obj, "angle", object_npz), dtype=np.float32)
        trans_obj = np.asarray(_npz_require(obj, "trans", object_npz), dtype=np.float32)
        object_name =obj['object_name'].item()

    num_frames = int(poses.shape[0])
    for name, value in [
        ("betas", betas),
        ("trans", trans_smpl),
        ("angle", angles),
        ("object trans", trans_obj),
    ]:
        if int(value.shape[0]) != num_frames:
            raise ValueError(
                f"Mismatched frame count: poses={num_frames}, {name}={value.shape[0]} "
                f"({human_npz!s} vs {object_npz!s})"
            )

    intrinsics = None
    with np.load(human_npz, allow_pickle=True) as human:
        if "intrinsics" in human.files:
            intrinsics = np.asarray(human["intrinsics"], dtype=np.float32).reshape(-1)
        expression = None
        if "expression" in human.files:
            expression = np.asarray(human["expression"], dtype=np.float32)
        elif "expr" in human.files:
            expression = np.asarray(human["expr"], dtype=np.float32)
        gender = "neutral"
        if "gender" in human.files:
            gender = human["gender"].item()
        frame_times = None
        if "frame_times" in human.files:
            ft = human["frame_times"]
            frame_times = [str(_decode_scalar(x)) for x in np.asarray(ft).reshape(-1)]

    if not frame_times:
        frame_times = [f"{i:06d}" for i in range(num_frames)]
    if expression is not None and int(expression.shape[0]) != num_frames:
        raise ValueError(
            f"Mismatched frame count: poses={num_frames}, expression={expression.shape[0]} "
            f"({human_npz!s})"
        )

    return {
        "frame_times": frame_times,
        "poses": poses,
        "betas": betas,
        "trans_smpl": trans_smpl,
        "gender": gender,
        "angles": angles,
        "trans_obj": trans_obj,
        "object_name": object_name,
        "intrinsics": intrinsics,
        "expression": expression,
    }


def split_smplh_pose(pose_vec: torch.Tensor):
    # SMPL-H pose layout: [global(3), body(63), lhand(45), rhand(45)].
    if pose_vec.ndim == 1:
        pose_vec = pose_vec.unsqueeze(0)
    if pose_vec.shape[-1] < 156:
        raise ValueError(f"Expected at least 156-dim SMPL-H pose, got {pose_vec.shape[-1]}")
    root_pose = pose_vec[:, 0:3]
    body_pose = pose_vec[:, 3:66]
    lhand_pose = pose_vec[:, 66:111]
    rhand_pose = pose_vec[:, 111:156]
    return root_pose, body_pose, lhand_pose, rhand_pose


def load_object_template_centered(
    exp_dir: str,
    seq_folder: str,
    object_name: str,
    logger: Optional[logging.Logger] = None,
):
    log = logger or _LOGGER
    local_mesh_path = os.path.join(exp_dir, "object", "model.obj")
    if os.path.isfile(local_mesh_path):
        temp_full = trimesh.load_mesh(local_mesh_path, process=False)
        center = np.mean(np.asarray(temp_full.vertices), axis=0)
        vertices_centered = np.asarray(temp_full.vertices, dtype=np.float32) - center
        faces = np.asarray(temp_full.faces, dtype=np.int64)
        log.info("load object mesh %s", local_mesh_path)
        return vertices_centered, faces
    else:
        raise FileNotFoundError(f"Object template not found: {local_mesh_path}")

def object_mesh_from_pose(vertices_centered, faces, angle_rotvec, trans):
    rot, _ = cv2.Rodrigues(np.asarray(angle_rotvec, dtype=np.float32).reshape(3, 1))
    vertices = vertices_centered @ rot.T + np.asarray(trans, dtype=np.float32).reshape(1, 3)
    return vertices.astype(np.float32), faces


def build_checkerboard_mesh(
    min_corner: torch.Tensor,
    max_corner: torch.Tensor,
    floor_y: float,
    device: torch.device,
):
    step_x = 0.5
    step_z = 0.5
    pad_cells = 2
    min_width_x = 2.0
    min_width_z = 2.0
    min_x = float(min_corner[0])
    min_z = float(min_corner[2])
    max_x = max(float(max_corner[0]), min_x + min_width_x)
    max_z = max(float(max_corner[2]), min_z + min_width_z)
    # Keep at least 2-cell padding around first-frame bounds.
    x0 = min_x - pad_cells * step_x
    z0 = min_z - pad_cells * step_z
    x1 = max(max_x + pad_cells * step_x, x0 + step_x)
    z1 = max(max_z + pad_cells * step_z, z0 + step_z)

    num_cells_x = max(1, int(np.ceil((x1 - x0) / step_x)))
    num_cells_z = max(1, int(np.ceil((z1 - z0) / step_z)))
    # Snap max bounds so every checker cell keeps identical size.
    x1 = x0 + num_cells_x * step_x
    z1 = z0 + num_cells_z * step_z

    verts = []
    faces = []
    colors = []
    dark = (0.50, 0.50, 0.50)
    light = (0.68, 0.68, 0.68)

    for gx in range(num_cells_x):
        for gz in range(num_cells_z):
            xa = x0 + gx * step_x
            xb = xa + step_x
            za = z0 + gz * step_z
            zb = za + step_z
            base = len(verts)
            verts.extend(
                [
                    [xa, floor_y, za],
                    [xb, floor_y, za],
                    [xb, floor_y, zb],
                    [xa, floor_y, zb],
                ]
            )
            faces.extend([[base, base + 1, base + 2], [base, base + 2, base + 3]])
            color = dark if (gx + gz) % 2 == 0 else light
            colors.extend([color, color, color, color])

    return (
        torch.tensor(verts, dtype=torch.float32, device=device),
        torch.tensor(faces, dtype=torch.int64, device=device),
        torch.tensor(colors, dtype=torch.float32, device=device),
    )


def load_kinect_color_image(seq_folder: str, frame_time: str, kinect_id: int, size_wh: Tuple[int, int]):
    seq_folder = os.path.abspath(seq_folder)
    seq_name = os.path.basename(seq_folder.rstrip(os.sep))
    candidates = [
        os.path.join(seq_folder, frame_time, f"k{kinect_id}.color.jpg"),
        os.path.join(seq_folder, "..", "..", "processed", seq_name, frame_time, f"k{kinect_id}.color.jpg"),
    ]

    img_bgr = None
    for frame_path in candidates:
        img_bgr = cv2.imread(frame_path, cv2.IMREAD_COLOR)
        if img_bgr is not None:
            break
    if img_bgr is None:
        return None
    target_w, target_h = size_wh
    return cv2.resize(img_bgr, (target_w, target_h), interpolation=cv2.INTER_LINEAR)


def load_video_frame(
    video_cap: cv2.VideoCapture,
    frame_idx: int,
    size_wh: Tuple[int, int],
):
    target_w, target_h = size_wh
    video_cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_idx))
    ok, frame_bgr = video_cap.read()
    if not ok or frame_bgr is None:
        return None
    return cv2.resize(frame_bgr, (target_w, target_h), interpolation=cv2.INTER_LINEAR)


def load_kinect_camera_params(
    exp_dir: str,
    device: torch.device,
    seq_folder: str,
    kinect_id: int,
    render_size_wh: Tuple[int, int],
    logger: Optional[logging.Logger] = None,
):
    log = logger or _LOGGER
    render_w, render_h = render_size_wh
    seq_name = os.path.basename(os.path.abspath(seq_folder).rstrip(os.sep))
    date_tag = seq_name.split("_")[0] if "_" in seq_name else seq_name
    kid = str(int(kinect_id))
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    compact_cfg_path = os.path.join(exp_dir, "annotations", "config.json")

    intr_json = None
    extr_json = None
    if os.path.isfile(compact_cfg_path) and os.path.getsize(compact_cfg_path) > 0:
        with open(compact_cfg_path, "r", encoding="utf-8") as f:
            compact_cfg = json.load(f)
        cam_cfg = compact_cfg.get("camera", compact_cfg)
        intr_cfg = cam_cfg.get("intrinsics")
        extr_cfg = cam_cfg.get("extrinsics")
        if intr_cfg is not None:
            if isinstance(intr_cfg, (list, tuple)) and len(intr_cfg) >= 4:
                intr_json = {
                    "color": {
                        "fx": float(intr_cfg[0]),
                        "fy": float(intr_cfg[1]),
                        "cx": float(intr_cfg[2]),
                        "cy": float(intr_cfg[3]),
                        "width": 2048.0,
                        "height": 1536.0,
                    }
                }
            elif isinstance(intr_cfg, dict):
                intr_json = {"color": intr_cfg}
            else:
                intr_json = None
            log.info("load camera intrinsics %s", compact_cfg_path)
        if extr_cfg is not None:
            extr_json = extr_cfg
            log.info("load camera extrinsics %s", compact_cfg_path)

    intr_candidates = [
        os.path.join(exp_dir, "calibs", "intrinsics", kid, "calibration.json"),
        os.path.join(repo_root, "BEHAVE_PATH", "calibs", "intrinsics", kid, "calibration.json"),
    ]
    extr_candidates = [
        os.path.join(exp_dir, "calibs", date_tag, "config", kid, "config.json"),
        os.path.join(repo_root, "BEHAVE_PATH", "calibs", date_tag, "config", kid, "config.json"),
    ]

    if intr_json is None:
        for path in intr_candidates:
            if os.path.isfile(path):
                with open(path, "r", encoding="utf-8") as f:
                    intr_json = json.load(f)
                log.info("load camera intrinsics %s", path)
                break

    if extr_json is None:
        for path in extr_candidates:
            if os.path.isfile(path):
                with open(path, "r", encoding="utf-8") as f:
                    extr_json = json.load(f)
                log.info("load camera extrinsics %s", path)
                break

    if intr_json is not None and "color" in intr_json:
        color = intr_json["color"]
        src_w = float(color.get("width", 2048.0))
        src_h = float(color.get("height", 1536.0))
        sx = render_w / src_w
        sy = render_h / src_h
        fx = float(color["fx"]) * sx
        fy = float(color["fy"]) * sy
        cx = float(color["cx"]) * sx
        cy = float(color["cy"]) * sy
    else:
        # Fallback to default Kinect 1 intrinsics.
        kinect_w, kinect_h = 2048.0, 1536.0
        sx = render_w / kinect_w
        sy = render_h / kinect_h
        fx = 979.7844 * sx
        fy = 979.840 * sy
        cx = 1018.952 * sx
        cy = 779.486 * sy
        log.warning("camera intrinsics file not found; fallback to default Kinect 1 parameters.")

    intr = torch.eye(4, dtype=torch.float32, device=device)
    intr[0, 0] = fx
    intr[1, 1] = fy
    intr[0, 2] = cx
    intr[1, 2] = cy

    c2w = torch.eye(4, dtype=torch.float32, device=device)
    if extr_json is not None and "rotation" in extr_json and "translation" in extr_json:
        R = np.asarray(extr_json["rotation"], dtype=np.float32).reshape(3, 3)
        t = np.asarray(extr_json["translation"], dtype=np.float32).reshape(3)
        c2w[:3, :3] = torch.from_numpy(R).to(device)
        c2w[:3, 3] = torch.from_numpy(t).to(device)
    else:
        log.warning("camera extrinsics file not found; fallback to identity pose.")
    return intr, c2w
