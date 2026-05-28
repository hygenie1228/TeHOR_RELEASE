import os
import cv2
import glob
import json
import tqdm
import random
import numpy as np

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader


def safe_normalize(x, eps=1e-20):
    return x / torch.sqrt(torch.clamp(torch.sum(x * x, -1, keepdim=True), min=eps))


def _build_tilt_rotation(tilt_deg, device):
    tilt_rad = np.deg2rad(tilt_deg)
    c = torch.cos(torch.tensor(tilt_rad, device=device))
    s = torch.sin(torch.tensor(tilt_rad, device=device))
    return torch.tensor([
        [1.0, 0.0, 0.0],
        [0.0, c, -s],
        [0.0, s, c],
    ], device=device, dtype=torch.float32)


def _apply_tilt_to_camera_vectors(centers, targets, right_vector, up_vector, forward_vector, tilt_deg, device):
    if tilt_deg == 0.0:
        return centers, right_vector, up_vector, forward_vector

    R = _build_tilt_rotation(tilt_deg, device)
    r = (centers - targets) @ R.T
    centers = targets + r
    right_vector = safe_normalize(right_vector @ R.T)
    up_vector = safe_normalize(up_vector @ R.T)
    forward_vector = safe_normalize(forward_vector @ R.T)
    return centers, right_vector, up_vector, forward_vector


def _build_pose_matrices(centers, targets, device):
    size = centers.shape[0]
    forward_vector = safe_normalize(targets - centers)
    up_vector = torch.tensor([0.0, 1.0, 0.0], dtype=torch.float32, device=device).unsqueeze(0).repeat(size, 1)
    right_vector = safe_normalize(torch.cross(up_vector, forward_vector, dim=-1))
    up_vector = safe_normalize(torch.cross(forward_vector, right_vector, dim=-1))
    return right_vector, up_vector, forward_vector


def _build_intrinsics(H, W, focal, device, batch_size):
    cx = H / 2
    cy = W / 2
    intrinsics = np.eye(4)
    intrinsics[0, 0] = focal
    intrinsics[1, 1] = focal
    intrinsics[0, 2] = cx
    intrinsics[1, 2] = cy
    intrinsics = torch.tensor(intrinsics, dtype=torch.float32, device=device)
    return intrinsics[None].repeat(batch_size, 1, 1)


def _build_projection(W, H, focal, near, far, device):
    return torch.tensor([
        [2 * focal / W, 0, 0, 0],
        [0, -2 * focal / H, 0, 0],
        [0, 0, -(far + near) / (far - near), -(2 * far * near) / (far - near)],
        [0, 0, -1, 0],
    ], dtype=torch.float32, device=device).unsqueeze(0)


def get_view_direction(thetas, phis, overhead, front, phi_diff=0):
    #                   phis [B,];          thetas: [B,]
    # front = 0         [0, front)
    # side (left) = 1   [front, 180)
    # back = 2          [180, 180+front)
    # side (right) = 3  [180+front, 360)
    # top = 4                               [0, overhead]
    # bottom = 5                            [180-overhead, 180]
    phis += phi_diff / 180 * np.pi
    phis[phis >= 2 * np.pi] -= np.pi * 2
    phis[phis < 0] += np.pi * 2
    res = torch.zeros(thetas.shape[0], dtype=torch.long)
    # first determine by phis
    res[(phis < front)] = 0
    res[(phis >= front) & (phis < np.pi)] = 1
    res[(phis >= np.pi) & (phis < (np.pi + front))] = 2
    res[(phis >= (np.pi + front))] = 3
    # override by thetas
    res[thetas <= overhead] = 4
    res[thetas >= (np.pi - overhead)] = 5
    return res



def rand_poses(size,
               device,
               radius_range=[1, 1.5],
               theta_range=[0, 120],
               phi_range=[0, 360],
               height_range=[0,0],
               return_dirs=False,
               angle_overhead=30,
               angle_front=60,
               jitter=False,
               uniform_sphere_rate=0.5,
               phi_diff=0,
               center_offset=0.,
               tilt=0.,
               ):
    ''' generate random poses from an orbit camera
    Args:
        size: batch size of generated poses.
        device: where to allocate the output.
        radius: camera radius
        theta_range: [min, max], should be in [0, pi]
        phi_range: [min, max], should be in [0, 2 * pi]
    Return:
        poses: [size, 4, 4]
    '''

    theta_range = np.deg2rad(theta_range)
    phi_range = np.deg2rad(phi_range) + np.deg2rad(180.0)
    angle_overhead = np.deg2rad(angle_overhead)
    angle_front = np.deg2rad(angle_front)

    radius = torch.rand(size, device=device) * (radius_range[1] - radius_range[0]) + radius_range[0]
    heights = torch.rand(size, device=device) * (height_range[1] - height_range[0]) + height_range[0]
    if random.random() < uniform_sphere_rate:
        unit_centers = F.normalize(
            torch.stack([
                (torch.rand(size, device=device) - 0.5) * 2.0,
                torch.rand(size, device=device),
                (torch.rand(size, device=device) - 0.5) * 2.0,
            ],
                        dim=-1),
            p=2,
            dim=1)
        thetas = torch.acos(unit_centers[:, 1])
        phis = torch.atan2(unit_centers[:, 0], unit_centers[:, 2])
        phis[phis < 0] += 2 * np.pi
        centers = unit_centers * radius.unsqueeze(-1)
        centers = centers + centers.new_tensor(center_offset)
    else:
        thetas = torch.rand(size, device=device) * (theta_range[1] - theta_range[0]) + theta_range[0]
        phis = torch.rand(size, device=device) * (phi_range[1] - phi_range[0]) + phi_range[0]

        centers = torch.stack([
            radius * torch.sin(thetas) * torch.sin(phis),
            radius * torch.cos(thetas) + heights,
            radius * torch.sin(thetas) * torch.cos(phis),
        ],
                              dim=-1)  # [B, 3]
        centers = centers + centers.new_tensor(center_offset)

    targets = torch.zeros_like(centers) + centers.new_tensor(center_offset)
    targets[:, 1] += heights

    # jitters
    if jitter:
        centers = centers + (torch.rand_like(centers) * 0.2 - 0.1)
        targets = targets + torch.randn_like(centers) * 0.2

    # lookat
    right_vector, up_vector, forward_vector = _build_pose_matrices(centers, targets, device)
    centers, right_vector, up_vector, forward_vector = _apply_tilt_to_camera_vectors(
        centers, targets, right_vector, up_vector, forward_vector, tilt, device
    )

    poses = torch.eye(4, dtype=torch.float, device=device).unsqueeze(0).repeat(size, 1, 1)
    poses[:, :3, :3] = torch.stack((right_vector, up_vector, forward_vector), dim=-1)
    poses[:, :3, 3] = centers

    if return_dirs:
        dirs = get_view_direction(thetas, phis, angle_overhead, angle_front, phi_diff=phi_diff)
    else:
        dirs = None

    return poses, dirs, radius


def circle_poses(device, radius=1.25, theta=60, phi=0, return_dirs=False, angle_overhead=30, angle_front=60, phi_diff=0, height=0,
               center_offset=0., tilt=0.):    
    theta = np.deg2rad(theta)
    phi = np.deg2rad(phi)
    angle_overhead = np.deg2rad(angle_overhead)
    angle_front = np.deg2rad(angle_front)

    thetas = torch.FloatTensor([theta]).to(device)
    phis = torch.FloatTensor([phi]).to(device)

    centers = torch.stack([
        radius * torch.sin(thetas) * torch.sin(phis),
        radius * torch.cos(thetas) + height,
        radius * torch.sin(thetas) * torch.cos(phis),
    ],
                          dim=-1)  # [B, 3]
    
    centers = centers + centers.new_tensor(center_offset)

    # lookat
    targets = torch.zeros_like(centers) + centers.new_tensor(center_offset)
    targets[:, 1] += height
    right_vector, up_vector, forward_vector = _build_pose_matrices(centers, targets, device)
    centers, right_vector, up_vector, forward_vector = _apply_tilt_to_camera_vectors(
        centers, targets, right_vector, up_vector, forward_vector, tilt, device
    )


    poses = torch.eye(4, dtype=torch.float, device=device).unsqueeze(0)
    poses[:, :3, :3] = torch.stack((right_vector, up_vector, forward_vector), dim=-1)
    poses[:, :3, 3] = centers

    if return_dirs:
        dirs = get_view_direction(thetas, phis, angle_overhead, angle_front, phi_diff=phi_diff)
    else:
        dirs = None

    return poses, dirs, radius


class ViewDataset:
    def __init__(self, cfg, device, type='train', H=256, W=256, size=100, render_upper=False, use_view_prompt=False, batch_size=1):
        super().__init__()
        self.cfg = cfg
        self.device = device
        self.type = type  # train, val, test
        self.batch_size = batch_size
        size = size * batch_size

        self.H = H
        self.W = W
        self.size = size
        self.num_frames = size
        if render_upper:
            self.size = self.num_frames * 2

        self.training = self.type in ['train', 'all']

        self.cx = self.H / 2
        self.cy = self.W / 2

        self.near = 0.01
        self.far = 1000

        self.aspect = self.W / self.H
        self.global_step = 0
        self.use_view_prompt = use_view_prompt 


    def update_global_step(self, global_step):
        self.global_step = global_step

    def _sample_train_pose(self, batch_size):
        if random.random() < self.cfg.upper_sample_ratio:
            poses, dirs, radius = rand_poses(
                batch_size,
                self.device,
                radius_range=self.cfg.upper_radius_range,
                return_dirs=self.use_view_prompt,
                angle_overhead=self.cfg.angle_overhead,
                angle_front=self.cfg.angle_front,
                jitter=False,
                uniform_sphere_rate=0.,
                phi_diff=self.cfg.phi_diff,
                theta_range=self.cfg.upper_theta_range,
                phi_range=self.cfg.upper_phi_range,
                height_range=self.cfg.upper_height_range,
                center_offset=np.array(self.cfg.spine_position),
                tilt=self.cfg.tilt,
            )
            return poses, dirs, radius, True

        poses, dirs, radius = rand_poses(
            batch_size,
            self.device,
            radius_range=self.cfg.radius_range,
            return_dirs=self.use_view_prompt,
            angle_overhead=self.cfg.angle_overhead,
            angle_front=self.cfg.angle_front,
            jitter=False,
            uniform_sphere_rate=0.,
            phi_diff=self.cfg.phi_diff,
            theta_range=self.cfg.theta_range,
            phi_range=self.cfg.phi_range,
            height_range=self.cfg.height_range,
            tilt=self.cfg.tilt,
        )
        return poses, dirs, radius, False

    def _sample_eval_pose(self, index):
        phi = ((index[0] / self.num_frames) * 360) % 360 + 180
        if not self.cfg.upperbody_mode:
            poses, dirs, radius = circle_poses(
                self.device,
                radius=(self.cfg.radius_range[0] + self.cfg.radius_range[1]) / 2 + 0.5,
                height=(self.cfg.height_range[0] + self.cfg.height_range[1]) / 2 - 0.4,
                theta=90,
                phi=phi,
                return_dirs=self.use_view_prompt,
                angle_overhead=self.cfg.angle_overhead,
                angle_front=self.cfg.angle_front,
                phi_diff=self.cfg.phi_diff,
                tilt=self.cfg.tilt + 5,
            )
            return poses, dirs, radius, False

        poses, dirs, radius = circle_poses(
            self.device,
            radius=(self.cfg.upper_radius_range[0] + self.cfg.upper_radius_range[1]) / 2 + 0.25,
            height=(self.cfg.height_range[0] + self.cfg.height_range[1]) / 2,
            theta=90,
            phi=phi,
            return_dirs=self.use_view_prompt,
            angle_overhead=self.cfg.angle_overhead,
            angle_front=self.cfg.angle_front,
            phi_diff=self.cfg.phi_diff,
            center_offset=np.array(self.cfg.spine_position),
            tilt=self.cfg.tilt,
        )
        return poses, dirs, radius, True

    def collate(self, index):
        B = len(index)  # always 1
        if self.training:
            poses, dirs, radius, is_upper = self._sample_train_pose(B)
            # random focal
            fov = random.random() * (self.cfg.fovy_range[1] - self.cfg.fovy_range[0]) + self.cfg.fovy_range[0]
        else:
            # circle pose
            poses, dirs, radius, is_upper = self._sample_eval_pose(index)

            # fixed focal
            fov = (self.cfg.fovy_range[1] + self.cfg.fovy_range[0]) / 2

        focal = self.H / (2 * np.tan(np.deg2rad(fov) / 2))
        intrinsics = _build_intrinsics(self.H, self.W, focal, self.device, B)
        projection = _build_projection(self.W, self.H, focal, self.near, self.far, self.device)
        mvp = projection @ torch.inverse(poses.cpu()).to(self.device)

        data = {
            'H': self.H,
            'W': self.W,
            'mvp': mvp,
            'poses': poses,
            'intrinsics': intrinsics,
            'dir': dirs,
            'near_far': [self.near, self.far],
            'is_upper': is_upper,
            'radius': radius,
        }

        return data

    def dataloader(self):
        loader = DataLoader(
            list(range(self.size)), batch_size=self.batch_size, collate_fn=self.collate, shuffle=self.training, num_workers=0)
        return loader