import os
import pdb
import pickle
import time
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def get_expon_lr_func(step, lr_init, lr_final=0.0, lr_start_steps=0, max_steps=1000000):
    if lr_final == 0.0:
        lr_final = lr_init * 1e-3 
    
    if step < 0 or lr_init == 0.0:
        return 0.0

    if step < lr_start_steps:
        return lr_init

    t = np.clip((step - lr_start_steps) / max_steps, 0, 1)
    return np.exp(np.log(lr_init) * (1 - t) + np.log(lr_final) * t)


class Model(nn.Module):
    def __init__(self, cfg, **kwargs):
        super().__init__()
        # Set config
        self.cfg = cfg

        # Load 3DGS renderer
        from lib.models.rendering.gs_renderer import GS3DRenderer
        self.gs_renderer = GS3DRenderer()

        # Load mesh renderer
        from lib.models.rendering.mesh_renderer import Mesh3DRenderer
        self.mesh_renderer = Mesh3DRenderer()


    def training_setup(self):
        l = [
            {'params': [self.human_gs.betas], 'lr': self.cfg.gaussian.hum_betas_lr, "name": "betas"},
            {'params': [self.human_gs.root_pose], 'lr': self.cfg.gaussian.hum_root_lr, "name": "root_pose"},
            {'params': [self.human_gs.body_pose], 'lr': self.cfg.gaussian.hum_body_lr, "name": "body_pose"},
            {'params': [self.human_gs.lhand_pose], 'lr': self.cfg.gaussian.hum_hands_lr, "name": "lhand_pose"},
            {'params': [self.human_gs.rhand_pose], 'lr': self.cfg.gaussian.hum_hands_lr, "name": "rhand_pose"},

            {'params': [self.object_gs.rot], 'lr': self.cfg.gaussian.obj_rot_lr, "name": "obj_rot"},
            {'params': [self.object_gs.trans_xy], 'lr': self.cfg.gaussian.obj_trans_lr, "name": "obj_trans_xy"},
            {'params': [self.object_gs.trans_z], 'lr': self.cfg.gaussian.obj_trans_lr, "name": "obj_trans_z"},
            {'params': [self.object_gs.scale], 'lr': self.cfg.gaussian.obj_scale_lr, "name": "obj_scale"},
        ]

        self.optimizer = torch.optim.Adam(l, eps=1e-15) 
        self.lr_scheduler = None
        self.scaler = torch.cuda.amp.GradScaler(enabled=False)

    
    def update_learning_rate(self, iteration):
        for param_group in self.optimizer.param_groups:
            if param_group["name"] == "obj_rot":
                param_group['lr'] = get_expon_lr_func(iteration, lr_init=self.cfg.gaussian.obj_rot_lr, 
                                                lr_start_steps=self.cfg.train.init_train_step, max_steps=self.cfg.train.max_step)

            if param_group["name"] == "obj_trans_z":
                param_group['lr'] = get_expon_lr_func(iteration, lr_init=self.cfg.gaussian.obj_trans_lr, 
                                                lr_start_steps=self.cfg.train.init_train_step, max_steps=self.cfg.train.max_step)

            if param_group["name"] == "obj_trans_xy":
                param_group['lr'] = get_expon_lr_func(iteration, lr_init=self.cfg.gaussian.obj_trans_lr, 
                                                lr_start_steps=self.cfg.train.init_train_step, max_steps=self.cfg.train.max_step)


    def refine_smplx_obj_meshes(self, h_points, o_points, h_mesh_vertices, o_mesh_vertices, chunk_size=1024, topk=10, contact_thres=0.2):
        hum_idx_all, obj_idx_all, dist_all = [], [], []
        Ns = h_points.shape[0]

        for start in range(0, Ns, chunk_size):
            end = min(start + chunk_size, Ns)
            s_chunk = h_points[start:end]
            D = torch.cdist(s_chunk, o_points)

            si, oi = torch.nonzero(D < contact_thres, as_tuple=True)
            if len(si) > 0:
                hum_idx_all.append(si + start)
                obj_idx_all.append(oi)
                dist_all.append(D[si, oi])

        if len(hum_idx_all) == 0 or len(obj_idx_all) == 0:
            return h_mesh_vertices, o_mesh_vertices

        hum_idx_all, obj_idx_all, dist_all = torch.cat(hum_idx_all), torch.cat(obj_idx_all), torch.cat(dist_all)
        k = min(topk, dist_all.numel())
        dists, idx = torch.topk(dist_all, k, largest=False)
        hum_closest, obj_closest = hum_idx_all[idx], obj_idx_all[idx]
        h_closest_pts, o_closest_pts = h_points[hum_closest], o_points[obj_closest]

        # (1) h_closest_pts ↔ h_mesh_vertices
        D_h = torch.cdist(h_closest_pts, h_mesh_vertices)   # [topk, Nh]
        d_h, flat_idx_h = torch.topk(D_h.reshape(-1), k, largest=False)
        h_q_idx = flat_idx_h // h_mesh_vertices.shape[0]    
        h_r_idx = flat_idx_h %  h_mesh_vertices.shape[0]    
        h_q_pts = h_closest_pts[h_q_idx]
        h_r_pts = h_mesh_vertices[h_r_idx]

        # (2) o_closest_pts ↔ o_mesh_vertices
        D_o = torch.cdist(o_closest_pts, o_mesh_vertices)   # [topk, No]
        d_o, flat_idx_o = torch.topk(D_o.reshape(-1), k, largest=False)
        o_q_idx = flat_idx_o // o_mesh_vertices.shape[0]
        o_r_idx = flat_idx_o %  o_mesh_vertices.shape[0]
        o_q_pts = o_closest_pts[o_q_idx]
        o_r_pts = o_mesh_vertices[o_r_idx]

        h_shift = (h_q_pts - h_r_pts).mean(dim=0)
        o_shift = (o_q_pts - o_r_pts).mean(dim=0)

        h_mesh_vertices += h_shift
        o_mesh_vertices += o_shift
        return h_mesh_vertices, o_mesh_vertices