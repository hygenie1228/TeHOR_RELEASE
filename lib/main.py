import logging
import os
import sys
import time
import glob
import json
import pickle
from typing import Dict, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from PIL import Image
from tqdm.auto import tqdm
import imageio
import trimesh

from lib.utils.loss_utils import l1_loss, l2_loss, ssim, hoi_contact_loss, HOCollisionLoss
from lib.utils.pose_utils import load_pose
from lib.utils import vis_utils
from lib.models.guidance import SDGuidance, prepare_text_embeddings
from pytorch3d.transforms import euler_angles_to_matrix, matrix_to_quaternion, quaternion_multiply

from lib.models.gs_modeling import GaussianModel, HumanGaussianModel, ObjectGaussianModel
from lib.models.rendering.smpl_x_voxel_dense_sampling import SMPLXVoxelMeshModel
logger = logging.getLogger(__name__)


class TeHOR:
    def __init__(
        self,
        exp_dir,
        enable_training_setup: bool = True,
        create_workspace_dirs: bool = True,
    ):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.cfg = self._load_cfg(exp_dir)
        self._setup_paths(create_dirs=create_workspace_dirs)
        self._load_prompts()

        # Build model
        self.model = self._build_model(self.cfg).to(self.device)
        self._init_smplx_model()

        # Setup Training (requires processed/{image,human_mask,object_mask,background}.png;
        # not needed for scripts.visualize — viz uses seq/video + motion json or ann pkl.)
        self.front_data = None
        smplx_params = self._load_smplx_params()
        self.guidance = None
        if (
            enable_training_setup
            and smplx_params is not None
            and self._has_processed_training_assets()
        ):
            self._setup_gaussians(smplx_params)
            self._setup_training_state()
            image_size = self._load_training_targets()
            self._configure_upper_body(image_size)
            self._setup_guidance()
        elif enable_training_setup and smplx_params is not None:
            logger.info(
                "processed/ training images missing under %s; skip gaussian/training setup "
                "(useful for scripts.visualize / inference-only).",
                self.cfg.exp_dir,
            )
        else:
            logger.warning(
                "smplx_param.json / smplx_params.json not found in %s; skip gaussian/training setup.",
                self.cfg.exp_dir,
            )

    def _load_cfg(self, exp_dir, config_path="lib/configs/tehor.yaml",):
        cfg = OmegaConf.load(config_path)

        if exp_dir is not None:
            cfg.merge_with(OmegaConf.create({"exp_dir": exp_dir}))
        return cfg

    def _has_processed_training_assets(self) -> bool:
        proc = os.path.join(self.cfg.exp_dir, "processed")
        required = (
            "image.png",
            "human_mask.png",
            "object_mask.png",
            "background.png",
        )
        return all(os.path.isfile(os.path.join(proc, name)) for name in required)

    def _setup_paths(self, create_dirs: bool = True):
        self.cfg.workspace = os.path.join(self.cfg.exp_dir, 'interaction')
        self.ckpt_path = os.path.join(self.cfg.workspace, 'checkpoints')
        self.prompt_path = os.path.join(self.cfg.exp_dir, 'prompts.json')
        if create_dirs:
            os.makedirs(self.cfg.workspace, exist_ok=True)
            os.makedirs(self.ckpt_path, exist_ok=True)

    def _load_prompts(self):
        if os.path.isfile(self.prompt_path):
            prompts = json.load(open(self.prompt_path))
            self.cfg.guidance.prompt = prompts['description']
            self.cfg.guidance.contact_prompt = prompts['contact_parts']

    def _init_smplx_model(self):
        model_cfg = self.cfg.model if "model" in self.cfg else {}
        self.smplx_model = SMPLXVoxelMeshModel(
            human_model_path=model_cfg.get("human_model_path", "./data/human_model_files"),
        ).to(self.device)

    def _load_smplx_params(self):
        smplx_path = os.path.join(self.cfg.exp_dir, 'human', 'smplx_param.json')
        smplx_seq_path = os.path.join(self.cfg.exp_dir, 'human', 'smplx_params.json')
        if os.path.isfile(smplx_path):
            with open(smplx_path) as f:
                smplx_raw_data = json.load(f)
                smplx_params = {
                    k: torch.FloatTensor(v)
                    for k, v in smplx_raw_data.items()
                    if "pad_ratio" not in k
                }
        elif os.path.isfile(smplx_seq_path):
            with open(smplx_seq_path, "r", encoding="utf-8") as f:
                smplx_raw_data = json.load(f)
            poses = torch.FloatTensor(smplx_raw_data["poses"])
            betas = torch.FloatTensor(smplx_raw_data["betas"])
            trans = torch.FloatTensor(smplx_raw_data["trans"])
            root_pose, body_pose, lhand_pose, rhand_pose = vis_utils.split_smplh_pose(poses[0:1])
            intr = smplx_raw_data.get("intrinsics", [979.7844, 979.840, 1018.952, 779.486])
            smplx_params = {
                "betas": betas[0],
                "root_pose": root_pose[0],
                "body_pose": body_pose[0].reshape(-1, 3),
                "lhand_pose": lhand_pose[0].reshape(-1, 3),
                "rhand_pose": rhand_pose[0].reshape(-1, 3),
                "jaw_pose": torch.zeros(3),
                "leye_pose": torch.zeros(3),
                "reye_pose": torch.zeros(3),
                "expr": torch.zeros(100),
                "trans": trans[0],
                "focal": torch.FloatTensor([float(intr[0]), float(intr[1])]),
                "princpt": torch.FloatTensor([float(intr[2]), float(intr[3])]),
            }
        else:
            return None

        if 'expr' not in smplx_params:
            smplx_params["expr"] = torch.FloatTensor([0.0] * 100)

        recon_c2w, recon_intr = load_pose(smplx_params)
        for k, v in smplx_params.items():
            smplx_params[k] = v[None]
        smplx_params = {k: v.to(self.device) for k, v in smplx_params.items()}
        smplx_trans = smplx_params['trans'].clone()
        smplx_params['trans'] = torch.tensor([0.0, 0.0, 0.0])[None].to(self.device)

        self.front_data = {
            'poses': recon_c2w[None].to(self.device),
            'intrinsics': recon_intr[None].to(self.device),
        }
        self.front_data['poses'][:, :3, [3]] -= (
            self.front_data['poses'][:, :3, :3] @ smplx_trans[None].permute(0, 2, 1)
        )
        return smplx_params


    def _setup_gaussians(self, smplx_params):
        with torch.no_grad():
            query_points, _, transform_mat_neutral_pose = self.smplx_model.get_query_points(
                smplx_params, device=self.device
            )
            smplx_params["transform_mat_neutral_pose"] = transform_mat_neutral_pose[0]

        self.model.human_gs = HumanGaussianModel(
            attr_path=f"{self.cfg.exp_dir}/human/gs_model.npz",
            query_points=query_points[0],
            smplx_params=smplx_params,
            smplx_model=self.smplx_model,
            contact_prompt=self.cfg.guidance.contact_prompt,
            device=self.device,
        )
        self.model.object_gs = ObjectGaussianModel(
            path=f"{self.cfg.exp_dir}/object/gs_model.ply",
            device=self.device,
        )
        self.model.training_setup()


    def _setup_training_state(self):
        self.global_step = 0
        self.max_step = self.cfg.train.max_step
        self.load_checkpoint()

    def _load_training_targets(self):
        self.input_image = Image.open(f"{self.cfg.exp_dir}/processed/image.png")
        self.input_image = np.array(self.input_image) / 255
        self.input_image = torch.tensor(self.input_image[..., :3], dtype=torch.float).to(self.device)

        self.human_mask = Image.open(f"{self.cfg.exp_dir}/processed/human_mask.png").convert('L')
        self.human_mask = np.array(self.human_mask) / 255
        self.human_mask = torch.tensor(self.human_mask, dtype=torch.float).to(self.device)
        self.human_image = self.input_image * self.human_mask[..., None]

        self.object_mask = Image.open(f"{self.cfg.exp_dir}/processed/object_mask.png").convert('L')
        self.object_mask = np.array(self.object_mask) / 255
        self.object_mask = torch.tensor(self.object_mask, dtype=torch.float).to(self.device)
        self.object_image = self.input_image * self.object_mask[..., None]

        self.hoi_mask = (self.human_mask.bool() + self.object_mask.bool()).float()
        self.hoi_image = self.input_image * self.hoi_mask[..., None]

        self.background_image = Image.open(f"{self.cfg.exp_dir}/processed/background.png")
        w, h = self.background_image.size
        m = min(w, h)
        self.background_image = self.background_image.crop(
            ((w - m) // 2, (h - m) // 2, (w + m) // 2, (h + m) // 2)
        )
        self.background_image = self.background_image.resize((self.cfg.data.width, self.cfg.data.height))
        self.background_image = np.array(self.background_image) / 255
        self.background_image = torch.tensor(self.background_image[..., :3], dtype=torch.float).to(self.device)
        return w, h


    def _configure_upper_body(self, image_size):
        w, h = image_size
        with torch.no_grad():
            _, _, smplx_joints = self.model.human_gs.get_smplx_body
        self.cfg.data.spine_position = smplx_joints[6].cpu().numpy().tolist()

        K = self.front_data['intrinsics'][0, :3, :3]
        w2c = torch.inverse(self.front_data['poses'][0])
        Xc = (w2c @ torch.cat((smplx_joints, torch.ones_like(smplx_joints[:, [0]])), -1).T).T[:, :3]
        z = Xc[:, 2].clamp(min=1e-8)
        proj_joints = torch.stack(
            [
                K[0, 0] * Xc[:, 0] / z + K[0, 2],
                K[1, 1] * Xc[:, 1] / z + K[1, 2],
            ],
            dim=-1,
        )
        proj_joints = proj_joints[[0, 1, 2, 4, 5, 7, 8, 10, 11]]
        inside_joints = (
            (proj_joints[:, 0] >= 0)
            & (proj_joints[:, 0] < w)
            & (proj_joints[:, 1] >= 0)
            & (proj_joints[:, 1] < h)
        )

        if inside_joints.sum() < 4:
            self.cfg.data.upperbody_mode = True
            self.cfg.data.upper_sample_ratio = 0.8

    def _setup_guidance(self):
        self.guidance = SDGuidance(
            self.device,
            self.cfg.guidance.sd_version,
            sd_step_range=self.cfg.guidance.step_range,
            sd_local_path=self.cfg.guidance.get("sd_local_path"),
        )
        for p in self.guidance.parameters():
            p.requires_grad = False

        self.text_z, self.text_z_novd = prepare_text_embeddings(
            self.cfg.guidance,
            self.guidance,
            use_view_prompt=self.cfg.guidance.use_view_prompt,
        )

    def _build_model(self, cfg):
        from lib.models.model import Model
        config_dict = OmegaConf.to_container(cfg.model, resolve=True) if "model" in cfg else {}
        config_dict["cfg"] = cfg
        model = Model(**config_dict)
        return model

       
    def train_step(self, front_data, data, debug_mode=True):
        self.model.human_gs.pose_deformation()
        self.model.hoi_gs = GaussianModel.merge(self.model.human_gs, self.model.object_gs)
        
        loss_front_view = self.calculate_loss_frontview(front_data, debug_mode=debug_mode)
        loss_other_view = self.calculate_loss_otherview(data, front_data, debug_mode=debug_mode)            
        loss = loss_front_view + loss_other_view
        return loss

        
    def calculate_loss_frontview(self, data, debug_mode=False):
        render_c2ws = data['poses']
        render_intrs = data['intrinsics']
        width, height = render_intrs[0][0][2] * 2, render_intrs[0][1][2] * 2

        gaussians = [self.model.hoi_gs, self.model.human_gs, self.model.object_gs]
        render_c2ws, render_intrs = render_c2ws.repeat(len(gaussians), 1, 1), render_intrs.repeat(len(gaussians), 1, 1)

        output = self.model.gs_renderer.forward_single_batch(gaussians, 
                                        c2ws=render_c2ws, intrinsics=render_intrs, 
                                        height=height, width=width)

        pred_rgb, pred_alpha, pred_depth = output["comp_rgb"], output["comp_mask"][..., 0], output["comp_depth"][..., 0]
            
        loss = 0
        # RGB loss
        Ll1 = l2_loss(pred_rgb[0], self.hoi_image, valid=self.hoi_mask)
        Ll1_h = l2_loss(pred_rgb[1], self.human_image, valid=self.human_mask)
        Ll1_o = l2_loss(pred_rgb[2], self.object_image, valid=self.object_mask)

        # Sil loss
        mask_loss = l2_loss(pred_alpha[0], self.hoi_mask) 
        mask_loss_h = l2_loss(pred_alpha[1], self.human_mask, valid=1-self.object_mask) 
        mask_loss_o = l2_loss(pred_alpha[2], self.object_mask, valid=1-self.human_mask)

        hoi_weight = 1000.0
        loss += (self.cfg.train.lambda_recon['hoi'] * Ll1 * hoi_weight + self.cfg.train.lambda_recon['human'] * Ll1_h + self.cfg.train.lambda_recon['object'] * Ll1_o)
        loss += (self.cfg.train.lambda_sil['hoi'] * mask_loss * hoi_weight + self.cfg.train.lambda_sil['human'] * mask_loss_h + self.cfg.train.lambda_sil['object'] * mask_loss_o)
        return loss
    

    def calculate_loss_otherview(self, data, front_data=None, debug_mode=True):
        render_intrs = data['intrinsics']
        render_c2ws = data['poses']

        gaussians = [self.model.hoi_gs] # [self.model.hoi_gs, self.model.human_gs, self.model.object_gs]
        batch_size, len_gaussians = len(render_c2ws), len(gaussians)

        render_c2ws, render_intrs = render_c2ws[None].repeat(1, len(gaussians), 1, 1), render_intrs[None].repeat(1, len(gaussians), 1, 1)
        render_c2ws, render_intrs = render_c2ws.reshape(-1, 4, 4), render_intrs.reshape(-1, 4, 4)
        gaussians = gaussians * batch_size

        output = self.model.gs_renderer.forward_single_batch(gaussians,
            c2ws=render_c2ws,
            intrinsics=render_intrs,
            height=self.cfg.data.height,
            width=self.cfg.data.height
            )
        pred_rgb, pred_alpha, pred_depth = output["comp_rgb"], output["comp_mask"][..., 0], output["comp_depth"][..., 0]
        
        # apply background
        background = self.background_image.unsqueeze(0).expand(pred_rgb.shape[0], -1, -1, -1) 
        pred_rgb = pred_alpha[...,None] * pred_rgb + (1 - pred_alpha[...,None]) * background 

        loss = 0
        if self.global_step >= self.cfg.train.init_train_step and self.guidance is not None:
            # SDS loss
            text_z = self.text_z_novd[None].repeat(batch_size, 1, 1, 1)
            sds_image = pred_rgb.reshape(len_gaussians, batch_size, pred_rgb.shape[1], pred_rgb.shape[2], pred_rgb.shape[3]) 
            sds_image = sds_image[0].permute(0,3,1,2).contiguous() # select comp_rgb
            sds_loss = self.guidance.train_step(text_z, sds_image, guidance_scale=self.cfg.guidance.guidance_scale)
            if self.cfg.train.lambda_sds > 0.0: loss += self.cfg.train.lambda_sds * sds_loss

            # Contact loss
            smplx_vertices, smplx_faces, smplx_joints = self.model.human_gs.get_smplx_body
            contact_loss = hoi_contact_loss(smplx_vertices, self.model.object_gs.get_xyz, self.model.human_gs.contact_vertices)
            loss += self.cfg.train.lambda_contact * contact_loss

            # Collision loss (SMPL-X body <-> obj)
            smplx_vertices, smplx_faces, smplx_joints = self.model.human_gs.get_smplx_body
            o_in_h_collision_loss = HOCollisionLoss(smplx_faces).to(self.device)
            smplx_center = torch.mean(smplx_vertices,dim=0,keepdim=True)

            hoi_dict = {
                'smplx_v_centered': (smplx_vertices - smplx_center).unsqueeze(0),
                'object_v_centered': (self.model.object_gs.get_xyz - smplx_center).unsqueeze(0)
            }

            collision_loss = o_in_h_collision_loss(hoi_dict)
            loss += self.cfg.train.lambda_collision * collision_loss

        return loss


    def test_step(self, data):
        render_c2ws = data['poses']
        render_intrs = data['intrinsics']
        render_bg_colors = torch.ones((1, 3)).to(self.device)

        output = self.model.gs_renderer.forward_single_batch([self.model.hoi_gs],
            c2ws=render_c2ws,
            intrinsics=render_intrs,
            height=self.cfg.data.test_height,
            width=self.cfg.data.test_width,
            background_color=render_bg_colors,
            )
        return output["comp_rgb"], output["comp_mask"]

    def render_human_gs_batch(self, human_gs, data, height: int, width: int):
        """Same rendering path as test_step, but human Gaussians only (no object / hoi merge)."""
        render_c2ws = data['poses']
        render_intrs = data['intrinsics']
        nv = render_c2ws.shape[0]
        render_bg_colors = torch.ones((nv, 3), device=self.device)
        # GS renderer expects one gaussian model entry per viewpoint.
        gs_list = [human_gs] * nv

        output = self.model.gs_renderer.forward_single_batch(
            gs_list,
            c2ws=render_c2ws,
            intrinsics=render_intrs,
            height=int(height),
            width=int(width),
            background_color=render_bg_colors,
        )
        return output["comp_rgb"], output["comp_mask"]
        

    def test_mesh_step(self, data, human_mesh, object_mesh):
        render_c2ws = data['poses']
        render_intrs = data['intrinsics']
        render_bg_colors = torch.ones((1, 3)).to(self.device)

        smplx_vertices, smplx_faces, smplx_joints = human_mesh
        obj_vertices, obj_faces, obj_colors = object_mesh

        output = self.model.mesh_renderer(smplx_vertices, smplx_faces,
            obj_vertices, obj_faces, obj_colors,
            c2ws=render_c2ws,
            intrinsics=render_intrs,
            height=self.cfg.data.test_height,
            width=self.cfg.data.test_width,
            background_color=render_bg_colors,
            )
        
        return output["comp_rgb"], output["comp_mask"] 


    def test(self, test_loader, write_video=True, render_mesh=False):
        with torch.no_grad():
            self.model.human_gs.pose_deformation()
            self.model.hoi_gs = GaussianModel.merge(self.model.human_gs, self.model.object_gs)
            smplx_vertices, smplx_faces, smplx_joints = self.model.human_gs.get_smplx_body
            obj_vertices, obj_faces, obj_colors = self.model.object_gs.get_obj_mesh

            # Refine mesh vertices
            if smplx_vertices is not None and obj_vertices is not None: 
                human_points, object_points = self.model.human_gs.get_xyz, self.model.object_gs.get_xyz
                smplx_vertices, obj_vertices = self.model.refine_smplx_obj_meshes(human_points, object_points, smplx_vertices, obj_vertices)

            human_mesh = (smplx_vertices, smplx_faces, smplx_joints)
            object_mesh = (obj_vertices, obj_faces, obj_colors)

        if write_video: 
            all_preds, all_preds_mesh = [], []

        logger.info("==> Start Test...")
        pbar = tqdm(total=len(test_loader))
        for i, data in enumerate(test_loader):
            with torch.no_grad():
                preds_rgb, preds_alpha = self.test_step(data)
            
                preds_alpha[preds_alpha < 0.5] = 0.0
                # Use white background for interaction visualization video.
                white_background = torch.ones_like(preds_rgb)
                batch_rgb = preds_rgb * preds_alpha + (1 - preds_alpha) * white_background
                batch_rgb = (batch_rgb.clamp(0,1) * 255).to(torch.uint8).detach().cpu().numpy()
                all_preds.append(batch_rgb[0])

                if render_mesh:
                    preds_rgb, preds_alpha = self.test_mesh_step(data, human_mesh, object_mesh)
                    preds_alpha[preds_alpha < 0.5] = 0.0
                    batch_rgb = preds_rgb * preds_alpha + (1 - preds_alpha) * 1
                    batch_rgb = (batch_rgb.clamp(0,1) * 255).to(torch.uint8).detach().cpu().numpy()
                    all_preds_mesh.append(batch_rgb[0])

            pbar.update(test_loader.batch_size)
        pbar.close()

        if write_video:
            all_preds = np.stack(all_preds, axis=0)
            vis_video_path = f'{self.cfg.workspace}/visualization.mp4'
            imageio.mimwrite(vis_video_path, all_preds, fps=30, quality=8, macro_block_size=1)
            logger.info(f"Saved at {vis_video_path}")


    def train(self, train_loader, test_loader):
        start_t = time.time()

        from itertools import islice, cycle
        loader = islice(cycle(train_loader), self.max_step)
        for itr, data in tqdm(enumerate(loader), total=self.max_step):
            if self.global_step >= self.max_step: break

            self.model.optimizer.zero_grad()
            with torch.cuda.amp.autocast(enabled=False):
                self.model.update_learning_rate(self.global_step)
                self.model.hoi_gs = GaussianModel.merge(self.model.human_gs, self.model.object_gs)
                loss = self.train_step(self.front_data, data)
            
            self.model.scaler.scale(loss).backward()
            self.model.scaler.step(self.model.optimizer)
            self.model.scaler.update()
            torch.cuda.empty_cache()

            self.global_step += 1
        
        self.save_checkpoint(full=True, final=True)
        end_t = time.time()
        logger.info(f"Training takes {(end_t - start_t):.4f} seconds.")
    

    def save_checkpoint(self, name=None, full=False, final=False, max_keep_ckpt=1):
        if name is None: name = f'{self.global_step:04d}'
        if final: name = "final"

        model_state_dict = self.model.state_dict()
        model_state_dict = {k: v for k, v in model_state_dict.items() if not k.startswith("human_gs.smplx")}

        state = {
            'global_step': self.global_step,
            'model': model_state_dict
        }

        if full:
            state.update({
                'optimizer': self.model.optimizer.state_dict(),
                'scaler': self.model.scaler.state_dict()
            })

        file_path = f"{name}.pth"
        torch.save(state, os.path.join(self.ckpt_path, file_path))
        logger.info(f"Checkpoint saved at {self.ckpt_path}/{file_path}")

        # Clean up old checkpoints
        previous_ckpts = sorted(glob.glob(f'{self.ckpt_path}/*.pth'))
        if len(previous_ckpts) > max_keep_ckpt:
            for ckpt in previous_ckpts[:-max_keep_ckpt]:
                try:
                    os.remove(ckpt)
                except OSError:
                    pass


    def load_checkpoint(self, checkpoint=None, model_only=False):
        if checkpoint is None:
            checkpoints = sorted(glob.glob(f"{self.ckpt_path}/*.pth"))
            if not checkpoints:
                logger.info("[WARN] No checkpoint found, model randomly initialized.")
                return
            checkpoint = checkpoints[-1]
            logger.info(f"[INFO] Latest checkpoint is {checkpoint}")

        checkpoint_dict = torch.load(checkpoint, map_location=self.device)

        # Backward compatibility for old checkpoints that only stored model weights.
        model_state = checkpoint_dict.get("model", checkpoint_dict)
        strict = "model" not in checkpoint_dict
        load_result = self.model.load_state_dict(model_state, strict=strict)
        logger.info("[INFO] loaded model.")

        if not strict:
            missing_keys, unexpected_keys = load_result
            if missing_keys:
                logger.info(f"[WARN] missing keys: {missing_keys}")
            if unexpected_keys:
                logger.info(f"[WARN] unexpected keys: {unexpected_keys}")

        if model_only or "model" not in checkpoint_dict:
            return

        self.global_step = checkpoint_dict["global_step"]
        logger.info(f"[INFO] load at global step {self.global_step}")

        def _load_training_state(component, key, component_name):
            if component is None or key not in checkpoint_dict:
                return
            try:
                component.load_state_dict(checkpoint_dict[key])
            except Exception:
                logger.info(f"[WARN] Failed to load {component_name}.")

        _load_training_state(self.model.optimizer, "optimizer", "optimizer")
        _load_training_state(self.model.lr_scheduler, "lr_scheduler", "scheduler")
        _load_training_state(self.model.scaler, "scaler", "scaler")


    def run(self):
        from lib.models.dataset import ViewDataset
        train_loader = ViewDataset(self.cfg.data, device=self.device, type='train', H=self.cfg.data.height, W=self.cfg.data.width, size=100, batch_size=self.cfg.train.batch_size, use_view_prompt=self.cfg.guidance.use_view_prompt).dataloader()
        test_loader = ViewDataset(self.cfg.data, device=self.device, type='test', H=self.cfg.data.test_height, W=self.cfg.data.test_width, size=100, batch_size=1).dataloader()
        
        self.train(train_loader, test_loader)
        self.test(test_loader)
        vis_video_path = os.path.join(self.cfg.workspace, "visualization.mp4")
        print(f"Done! Visualization path: {vis_video_path}")


    def _build_checkerboard_gs(
        self,
        min_corner: torch.Tensor,
        max_corner: torch.Tensor,
        floor_y: float,
        cell_size: float = 0.5,
        samples_per_cell: int = 8,
    ) -> GaussianModel:
        pad_cells = 2
        min_x = float(min_corner[0])
        min_z = float(min_corner[2])
        max_x = max(float(max_corner[0]), min_x + 2.0)
        max_z = max(float(max_corner[2]), min_z + 2.0)
        x0 = min_x - pad_cells * cell_size
        z0 = min_z - pad_cells * cell_size
        x1 = max_x + pad_cells * cell_size
        z1 = max_z + pad_cells * cell_size

        num_cells_x = max(1, int(np.ceil((x1 - x0) / cell_size)))
        num_cells_z = max(1, int(np.ceil((z1 - z0) / cell_size)))
        x1 = x0 + num_cells_x * cell_size
        z1 = z0 + num_cells_z * cell_size

        xyz = []
        rgb = []
        dark = np.array([0.3, 0.3, 0.3], dtype=np.float32)
        light = np.array([0.45, 0.45, 0.45], dtype=np.float32)

        sub_step = cell_size / float(samples_per_cell)
        for gx in range(num_cells_x):
            for gz in range(num_cells_z):
                xa = x0 + gx * cell_size
                za = z0 + gz * cell_size
                tile_color = dark if (gx + gz) % 2 == 0 else light
                for sx in range(samples_per_cell):
                    for sz in range(samples_per_cell):
                        px = xa + (sx + 0.5) * sub_step
                        pz = za + (sz + 0.5) * sub_step
                        xyz.append([px, floor_y, pz])
                        rgb.append(tile_color)

        xyz_t = torch.tensor(xyz, dtype=torch.float32, device=self.device)
        shs_t = torch.tensor(rgb, dtype=torch.float32, device=self.device).unsqueeze(1)
        opacity_t = torch.full((xyz_t.shape[0], 1), 0.90, dtype=torch.float32, device=self.device)
        rot_t = torch.zeros((xyz_t.shape[0], 4), dtype=torch.float32, device=self.device)
        rot_t[:, 0] = 1.0
        # Dense/smaller splats reduce checkerboard aliasing artifacts.
        point_scale = max(0.01, sub_step * 0.5)
        scale_t = torch.full((xyz_t.shape[0], 3), point_scale, dtype=torch.float32, device=self.device)
        return GaussianModel(
            xyz=xyz_t,
            opacity=opacity_t,
            rotation=rot_t,
            scaling=scale_t,
            shs=shs_t,
            use_rgb=True,
            device=self.device,
        )


    def animation(
        self,
        seq_folder: str,
        ann_pkl: str,
        output: str,
        start: int = 0,
        end: Optional[int] = None,
        fps: int = 30,
        render_width: Optional[int] = None,
        kinect_id: int = 1,
        gs_output: Optional[str] = None,
        human_gs_attr: Optional[str] = None,
        video_path: Optional[str] = None,
        human_params_json: Optional[str] = None,
        object_params_json: Optional[str] = None,
        human_params_npz: Optional[str] = None,
        object_params_npz: Optional[str] = None,
        camera_rot_deg: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        object_mask_output: Optional[str] = None,
        output_upsample: int = 1,
    ):
        seq_folder = os.path.abspath(seq_folder) if seq_folder else ""
        ann_pkl = os.path.abspath(ann_pkl) if ann_pkl else ""
        video_path = os.path.abspath(video_path) if video_path else None
        human_params_json = os.path.abspath(human_params_json) if human_params_json else None
        object_params_json = os.path.abspath(object_params_json) if object_params_json else None
        human_params_npz = os.path.abspath(human_params_npz) if human_params_npz else None
        object_params_npz = os.path.abspath(object_params_npz) if object_params_npz else None

        has_legacy_inputs = bool(seq_folder and os.path.isdir(seq_folder) and ann_pkl and os.path.isfile(ann_pkl))
        has_npz_inputs = bool(
            human_params_npz
            and os.path.isfile(human_params_npz)
            and object_params_npz
            and os.path.isfile(object_params_npz)
        )
        has_json_inputs = bool(
            human_params_json
            and os.path.isfile(human_params_json)
            and object_params_json
            and os.path.isfile(object_params_json)
        )
        has_compact_motion = has_npz_inputs or has_json_inputs
        if not has_legacy_inputs and not has_compact_motion:
            raise FileNotFoundError(
                "No valid animation inputs found. Provide either "
                "(seq_folder + ann_pkl) or "
                "(human_params_npz + object_params_npz) or "
                "(human_params_json + object_params_json)."
            )

        if has_npz_inputs:
            ann_data = vis_utils.load_ann_npz(human_params_npz, object_params_npz)
        elif has_json_inputs:
            ann_data = vis_utils.load_ann_json(human_params_json, object_params_json)
        else:
            ann_data = vis_utils.load_ann_pkl(ann_pkl)
        use_smplx_human_mesh = ann_data.get("expression") is not None
        logger.info(
            "Animation human mesh mode: %s (criterion: expression key in smplx_params)",
            "SMPL-X" if use_smplx_human_mesh else "SMPL-H",
        )
        frame_times = ann_data["frame_times"]
        if not frame_times:
            raise RuntimeError("No frame_times in annotation data.")

        render_w = int(render_width if render_width is not None else self.cfg.data.test_width)
        render_h = int(render_w * 0.75)
        render_w -= render_w % 2
        render_h -= render_h % 2
        upsample = max(1, int(output_upsample))
        output_w = render_w * upsample
        output_h = render_h * upsample

        video_cap = None
        video_src_w = None
        video_src_h = None
        if video_path and os.path.isfile(video_path):
            video_cap = cv2.VideoCapture(video_path)
            if video_cap.isOpened():
                video_src_w = int(video_cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                video_src_h = int(video_cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            else:
                video_cap = None
                logger.warning("Failed to open video at %s. Falling back to white background.", video_path)

        if has_compact_motion:
            intr = torch.eye(4, dtype=torch.float32, device=self.device)
            intr_values = ann_data.get("intrinsics")
            if intr_values is not None and intr_values.shape[0] >= 4:
                src_w = float(video_src_w) if video_src_w and video_src_w > 0 else float(render_w)
                src_h = float(video_src_h) if video_src_h and video_src_h > 0 else float(render_h)
                sx = float(render_w) / src_w
                sy = float(render_h) / src_h
                intr[0, 0] = float(intr_values[0]) * sx
                intr[1, 1] = float(intr_values[1]) * sy
                intr[0, 2] = float(intr_values[2]) * sx
                intr[1, 2] = float(intr_values[3]) * sy
            else:
                # Fallback to default Kinect-like intrinsics when intrinsics are absent.
                kinect_w, kinect_h = 2048.0, 1536.0
                sx = render_w / kinect_w
                sy = render_h / kinect_h
                intr[0, 0] = 979.7844 * sx
                intr[1, 1] = 979.840 * sy
                intr[0, 2] = 1018.952 * sx
                intr[1, 2] = 779.486 * sy
                logger.warning("Compact motion (npz/json): intrinsics not found; using default Kinect intrinsics.")
            c2w = torch.eye(4, dtype=torch.float32, device=self.device)
        else:
            intr, c2w = vis_utils.load_kinect_camera_params(
                exp_dir=self.cfg.exp_dir,
                device=self.device,
                seq_folder=seq_folder,
                kinect_id=int(kinect_id),
                render_size_wh=(render_w, render_h),
                logger=logger,
            )

        rot_deg = torch.tensor(camera_rot_deg, dtype=torch.float32, device=self.device).reshape(-1)
        if rot_deg.numel() != 3:
            raise ValueError(f"camera_rot_deg must have exactly 3 values (x, y, z), got {camera_rot_deg}")
        camera_rot_mat = None
        checkerboard_yaw_lock_rot = None
        camera_rot_pivot = None
        if torch.any(rot_deg != 0):
            # Apply user input as (x, y, z) degrees, but compose as Y -> X -> Z.
            # This reduces the gimbal-lock-prone behavior users observed with XYZ order.
            rot_ordered = torch.tensor(
                [float(rot_deg[1]), float(rot_deg[0]), float(rot_deg[2])],
                dtype=torch.float32,
                device=self.device,
            )
            delta_rot = euler_angles_to_matrix(torch.deg2rad(rot_ordered), convention="YXZ")
            human_center = torch.from_numpy(
                np.asarray(ann_data["trans_smpl"][0], dtype=np.float32)
            ).to(self.device)
            object_center = torch.from_numpy(
                np.asarray(ann_data["trans_obj"][0], dtype=np.float32)
            ).to(self.device)
            # Orbit camera around subject center (human/object midpoint) so the target stays in view.
            camera_rot_pivot = 0.5 * (human_center + object_center)
            c2w = c2w.clone()
            cam_pos = c2w[:3, 3]
            c2w[:3, :3] = delta_rot @ c2w[:3, :3]
            c2w[:3, 3] = camera_rot_pivot + delta_rot @ (cam_pos - camera_rot_pivot)
            camera_rot_mat = delta_rot
            # Keep checkerboard "front-facing" only for yaw (Y-axis) rotation.
            if float(rot_deg[1]) != 0.0:
                yaw_only = torch.tensor(
                    [float(rot_deg[1]), 0.0, 0.0],
                    dtype=torch.float32,
                    device=self.device,
                )
                checkerboard_yaw_lock_rot = euler_angles_to_matrix(
                    torch.deg2rad(yaw_only),
                    convention="YXZ",
                )

        smpl_layer = self.smplx_model.smplx_layer
        smpl_faces = torch.tensor(smpl_layer.faces, dtype=torch.int64, device=self.device)
        smplh_layer = None
        smplh_faces = None
        if not use_smplx_human_mesh:
            model_cfg = self.cfg.model if "model" in self.cfg else {}
            human_model_path = model_cfg.get("human_model_path", "./data/human_model_files")
            # smplx.create(model_type="smplh") expects the parent root that contains
            # the "smplh" folder. If user passes ".../smplh", normalize to parent.
            if os.path.basename(os.path.normpath(human_model_path)) == "smplh":
                human_model_path = os.path.dirname(os.path.normpath(human_model_path))
            gender = str(ann_data.get("gender", "neutral")).strip().lower()
            if gender not in ("male", "female", "neutral"):
                logger.warning("SMPL-H mesh mode expects male/female/neutral gender; got %s, fallback to neutral.", gender)
                gender = "neutral"
            import smplx

            smplh_layer = smplx.create(
                model_path=str(human_model_path),
                model_type="smplh",
                gender=gender,
                use_pca=False,
                num_betas=10,
            ).to(self.device)
            smplh_layer.eval()
            smplh_faces = torch.tensor(smplh_layer.faces, dtype=torch.int64, device=self.device)
        object_vertices_centered, object_faces_np = vis_utils.load_object_template_centered(
            exp_dir=self.cfg.exp_dir,
            seq_folder=seq_folder,
            object_name=ann_data["object_name"],
            logger=logger,
        )
        object_faces = torch.tensor(object_faces_np, dtype=torch.int64, device=self.device)
        object_color = torch.tensor([0.88, 0.42, 0.38], dtype=torch.float32, device=self.device)
        expr_dim = int(getattr(smpl_layer, "num_expression_coeffs", 10))

        num_frames = int(ann_data["poses"].shape[0])
        # num_frames = num_frames // 64 # do not removee
        start_idx = max(0, int(start))
        end_idx = num_frames if end is None else min(int(end), num_frames)
        if end_idx < start_idx:
            end_idx = start_idx
        # output/gs_output semantics:
        # - None: use default path
        # - "": disable that output
        # - "<path>": write to the given path
        save_mesh = output != ""
        out_path = None
        if save_mesh:
            out_path = os.path.abspath(output)
            os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        save_gs_requested = gs_output != ""
        gs_out_path = None
        if save_gs_requested:
            default_gs_base = os.path.dirname(out_path) if out_path else self.cfg.exp_dir
            gs_out_path = os.path.abspath(
                gs_output
                if gs_output is not None
                else os.path.join(default_gs_base or ".", "gs_visualization.mp4")
            )
            os.makedirs(os.path.dirname(gs_out_path) or ".", exist_ok=True)
        # object_mask_output semantics:
        # - None: keep legacy default path and write object_mask.mp4
        # - "": disable object-mask video output
        # - "<path>": write object-mask video to that path
        save_object_mask = object_mask_output != ""
        object_mask_out_path = None
        if save_object_mask:
            object_mask_out_path = os.path.abspath(
                object_mask_output
                if object_mask_output is not None
                else os.path.join(self.cfg.exp_dir, "processed", "object_mask.mp4")
            )
            os.makedirs(os.path.dirname(object_mask_out_path) or ".", exist_ok=True)
        gs_attr_path = os.path.abspath(
            human_gs_attr if human_gs_attr is not None else os.path.join(self.cfg.exp_dir, "human", "gs_model.npz")
        )
        object_gs_ply_path = os.path.join(self.cfg.exp_dir, "object", "gs_model.ply")
        enable_gs = bool(save_gs_requested)
        if not os.path.isfile(gs_attr_path):
            logger.warning("Animation GS disabled: missing human GS attr at %s", gs_attr_path)
            enable_gs = False
        if not os.path.isfile(object_gs_ply_path):
            logger.warning("Animation GS disabled: missing object GS model at %s", object_gs_ply_path)
            enable_gs = False

        human_gs: Optional[HumanGaussianModel] = None
        object_gs_template: Optional[GaussianModel] = None
        object_center_t: Optional[torch.Tensor] = None
        if enable_gs:
            init_pose = torch.from_numpy(ann_data["poses"][0:1]).to(self.device)
            init_betas = torch.from_numpy(ann_data["betas"][0:1]).to(self.device)
            init_trans = torch.from_numpy(ann_data["trans_smpl"][0:1]).to(self.device)
            init_root_pose, init_body_pose, init_lhand_pose, init_rhand_pose = vis_utils.split_smplh_pose(init_pose)

            gs_smplx_params = {
                "betas": init_betas,
                "root_pose": init_root_pose,
                "body_pose": init_body_pose.reshape(1, -1, 3),
                "lhand_pose": init_lhand_pose.reshape(1, -1, 3),
                "rhand_pose": init_rhand_pose.reshape(1, -1, 3),
                "jaw_pose": torch.zeros((1, 3), dtype=torch.float32, device=self.device),
                "leye_pose": torch.zeros((1, 3), dtype=torch.float32, device=self.device),
                "reye_pose": torch.zeros((1, 3), dtype=torch.float32, device=self.device),
                "expr": torch.zeros((1, expr_dim), dtype=torch.float32, device=self.device),
                "trans": init_trans,
            }
            with torch.no_grad():
                query_points, _, transform_mat_neutral_pose = self.smplx_model.get_query_points(
                    gs_smplx_params,
                    device=self.device,
                )
                gs_smplx_params["transform_mat_neutral_pose"] = transform_mat_neutral_pose[0]
                human_gs = HumanGaussianModel(
                    attr_path=gs_attr_path,
                    query_points=query_points[0],
                    smplx_params=gs_smplx_params,
                    smplx_model=self.smplx_model,
                    contact_prompt=None,
                    device=self.device,
                )

            obj_mesh_for_center = os.path.join(self.cfg.exp_dir, "object", "model.obj")
            if os.path.isfile(obj_mesh_for_center):
                _center_mesh = trimesh.load_mesh(obj_mesh_for_center, process=False)
                object_center_np = np.mean(np.asarray(_center_mesh.vertices), axis=0)
                object_center_t = torch.from_numpy(object_center_np.astype(np.float32)).to(self.device)
                object_gs_template = GaussianModel(device=self.device)
                object_gs_template.load_ply(object_gs_ply_path)
                logger.info("Animation GS: loaded object Gaussians from %s", object_gs_ply_path)
            else:
                logger.warning(
                    "Animation GS disabled: found %s but no object/model.obj for centroid.",
                    object_gs_ply_path,
                )
                enable_gs = False

        writer = imageio.get_writer(out_path, fps=int(fps), quality=8, macro_block_size=1) if save_mesh else None
        gs_writer = imageio.get_writer(gs_out_path, fps=int(fps), quality=8, macro_block_size=1) if enable_gs else None
        object_mask_writer = (
            imageio.get_writer(object_mask_out_path, fps=int(fps), quality=8, macro_block_size=1)
            if save_object_mask
            else None
        )
        n_written = 0
        n_written_gs = 0
        n_written_object_mask = 0
        checker_verts = None
        checker_faces = None
        checker_colors = None
        checker_gs = None
        seq_desc = os.path.basename(seq_folder) if seq_folder else os.path.basename(self.cfg.exp_dir.rstrip("/"))
        pbar = tqdm(range(start_idx, end_idx), desc=f"animate:{seq_desc}")
        try:
            for i in pbar:
                pose_i = torch.from_numpy(ann_data["poses"][i:i + 1]).to(self.device)
                betas_i = torch.from_numpy(ann_data["betas"][i:i + 1]).to(self.device)
                trans_i = torch.from_numpy(ann_data["trans_smpl"][i:i + 1]).to(self.device)

                root_pose, body_pose, lhand_pose, rhand_pose = vis_utils.split_smplh_pose(pose_i)
                zeros_jaw = torch.zeros((1, 3), dtype=torch.float32, device=self.device)
                zeros_eye = torch.zeros((1, 3), dtype=torch.float32, device=self.device)
                zeros_expr = torch.zeros((1, expr_dim), dtype=torch.float32, device=self.device)

                with torch.no_grad():
                    if use_smplx_human_mesh:
                        smpl_out = smpl_layer(
                            betas=betas_i,
                            global_orient=root_pose,
                            body_pose=body_pose,
                            left_hand_pose=lhand_pose,
                            right_hand_pose=rhand_pose,
                            jaw_pose=zeros_jaw,
                            leye_pose=zeros_eye,
                            reye_pose=zeros_eye,
                            expression=zeros_expr,
                        )
                        human_verts = smpl_out.vertices[0] + trans_i[0]
                        human_faces = smpl_faces
                    else:
                        assert smplh_layer is not None and smplh_faces is not None
                        smplh_out = smplh_layer(
                            betas=betas_i,
                            global_orient=root_pose,
                            body_pose=body_pose,
                            left_hand_pose=lhand_pose,
                            right_hand_pose=rhand_pose,
                            transl=trans_i,
                        )
                        human_verts = smplh_out.vertices[0]
                        human_faces = smplh_faces

                obj_vertices_np, _ = vis_utils.object_mesh_from_pose(
                    object_vertices_centered,
                    object_faces_np,
                    ann_data["angles"][i],
                    ann_data["trans_obj"][i],
                )
                obj_vertices = torch.from_numpy(obj_vertices_np).to(self.device)
                obj_colors = object_color.unsqueeze(0).repeat(obj_vertices.shape[0], 1)

                if checker_verts is None:
                    all_min = torch.min(torch.cat([human_verts, obj_vertices], dim=0), dim=0)[0]
                    all_max = torch.max(torch.cat([human_verts, obj_vertices], dim=0), dim=0)[0]
                    floor_y = float(all_max[1]) + 1e-3
                    checker_verts, checker_faces, checker_colors = vis_utils.build_checkerboard_mesh(
                        min_corner=all_min,
                        max_corner=all_max,
                        floor_y=floor_y,
                        device=self.device,
                    )
                    checker_gs = self._build_checkerboard_gs(
                        min_corner=all_min,
                        max_corner=all_max,
                        floor_y=floor_y,
                    )
                    if checkerboard_yaw_lock_rot is not None and camera_rot_pivot is not None:
                        pivot = camera_rot_pivot.unsqueeze(0)
                        checker_verts = (checker_verts - pivot) @ checkerboard_yaw_lock_rot.T + pivot
                        if checker_gs is not None:
                            checker_xyz = (checker_gs.xyz - pivot) @ checkerboard_yaw_lock_rot.T + pivot
                            checker_gs = GaussianModel(
                                xyz=checker_xyz,
                                opacity=checker_gs.opacity,
                                rotation=checker_gs.rotation,
                                scaling=checker_gs.scaling,
                                shs=checker_gs.shs,
                                use_rgb=checker_gs.use_rgb,
                                device=self.device,
                            )

                object_verts_render = torch.cat([obj_vertices, checker_verts], dim=0)
                object_faces_render = torch.cat([object_faces, checker_faces + obj_vertices.shape[0]], dim=0)
                object_colors_render = torch.cat([obj_colors, checker_colors], dim=0)

                if video_cap is not None:
                    base_bgr = vis_utils.load_video_frame(
                        video_cap=video_cap,
                        frame_idx=i,
                        size_wh=(render_w, render_h),
                    )
                else:
                    base_bgr = vis_utils.load_kinect_color_image(
                        seq_folder=seq_folder,
                        frame_time=frame_times[i],
                        kinect_id=int(kinect_id),
                        size_wh=(render_w, render_h),
                    )
                if base_bgr is None:
                    base_bgr = np.full((render_h, render_w, 3), 255, dtype=np.uint8)

                with torch.no_grad():
                    silhouette_out = self.model.mesh_renderer(
                        human_verts,
                        human_faces,
                        obj_vertices,
                        object_faces,
                        obj_colors,
                        c2ws=c2w.unsqueeze(0),
                        intrinsics=intr.unsqueeze(0),
                        height=render_h,
                        width=render_w,
                        background_color=torch.ones((1, 3), device=self.device),
                    )

                    if writer is not None:
                        mesh_out = self.model.mesh_renderer(
                            human_verts,
                            human_faces,
                            object_verts_render,
                            object_faces_render,
                            object_colors_render,
                            c2ws=c2w.unsqueeze(0),
                            intrinsics=intr.unsqueeze(0),
                            height=render_h,
                            width=render_w,
                            background_color=torch.ones((1, 3), device=self.device),
                        )
                        mesh_rgb = mesh_out["comp_rgb"][0]
                        mesh_alpha = mesh_out["comp_mask"][0][..., 0:1]
                        mesh_comp = mesh_rgb * mesh_alpha + (1.0 - mesh_alpha) * torch.ones_like(mesh_rgb)
                        mesh_frame = (mesh_comp.clamp(0, 1) * 255).to(torch.uint8).detach().cpu().numpy()
                        mesh_bgr = mesh_frame[:, :, ::-1]

                    if enable_gs:
                        assert human_gs is not None
                        assert object_gs_template is not None
                        assert object_center_t is not None
                        assert gs_writer is not None
                        human_gs.betas.copy_(betas_i)
                        human_gs.root_pose.copy_(root_pose)
                        human_gs.body_pose.copy_(body_pose.reshape(1, -1, 3))
                        human_gs.lhand_pose.copy_(lhand_pose.reshape(1, -1, 3))
                        human_gs.rhand_pose.copy_(rhand_pose.reshape(1, -1, 3))
                        human_gs.smplx_params["jaw_pose"] = zeros_jaw
                        human_gs.smplx_params["leye_pose"] = zeros_eye
                        human_gs.smplx_params["reye_pose"] = zeros_eye
                        human_gs.smplx_params["expr"] = zeros_expr
                        human_gs.smplx_params["trans"] = trans_i
                        human_gs.pose_deformation()

                        R_np, _ = cv2.Rodrigues(
                            np.asarray(ann_data["angles"][i], dtype=np.float32).reshape(3, 1)
                        )
                        R = torch.from_numpy(R_np).float().to(self.device)
                        t = torch.from_numpy(
                            np.asarray(ann_data["trans_obj"][i], dtype=np.float32)
                        ).to(self.device)
                        base_xyz = object_gs_template.xyz
                        base_rot = object_gs_template.rotation
                        xyz_w = (base_xyz - object_center_t) @ R.T + t
                        R_quat = matrix_to_quaternion(R.unsqueeze(0))
                        n_obj = base_xyz.shape[0]
                        rot_w = quaternion_multiply(R_quat.expand(n_obj, -1), base_rot)
                        object_gs_fr = GaussianModel(
                            xyz_w,
                            object_gs_template.opacity,
                            rot_w,
                            object_gs_template.scaling,
                            object_gs_template.shs,
                            use_rgb=object_gs_template.use_rgb,
                            device=self.device,
                        )
                        if checker_gs is not None:
                            gs_scene = GaussianModel.merge(human_gs, object_gs_fr, checker_gs)
                        else:
                            gs_scene = GaussianModel.merge(human_gs, object_gs_fr)

                        gs_out = self.model.gs_renderer.forward_single_batch(
                            [gs_scene],
                            c2ws=c2w.unsqueeze(0),
                            intrinsics=intr.unsqueeze(0),
                            height=render_h,
                            width=render_w,
                            background_color=torch.ones((1, 3), device=self.device),
                        )
                        gs_rgb = gs_out["comp_rgb"][0]
                        gs_alpha = gs_out["comp_mask"][0][..., 0:1]
                        gs_comp = gs_rgb * gs_alpha + (1.0 - gs_alpha) * torch.ones_like(gs_rgb)
                        gs_frame = (gs_comp.clamp(0, 1) * 255).to(torch.uint8).detach().cpu().numpy()
                        gs_bgr = gs_frame[:, :, ::-1]

                    silhouette_rgb = silhouette_out["comp_rgb"][0].detach().cpu().numpy()
                    silhouette_alpha = (
                        silhouette_out["comp_mask"][0][..., 0:1].detach().cpu().numpy() > 0.0
                    ).squeeze(-1)
                    red = silhouette_rgb[..., 0]
                    green = silhouette_rgb[..., 1]
                    blue = silhouette_rgb[..., 2]
                    object_visible = silhouette_alpha & (red > green + 0.06) & (red > blue + 0.06)
                    if object_mask_writer is not None:
                        object_mask_rgb = np.where(object_visible[..., None], 255, 0).astype(np.uint8)
                        if upsample > 1:
                            object_mask_rgb = cv2.resize(
                                object_mask_rgb,
                                (output_w, output_h),
                                interpolation=cv2.INTER_NEAREST,
                            )
                        object_mask_writer.append_data(object_mask_rgb)
                        n_written_object_mask += 1

                    if writer is not None:
                        mesh_alpha_np = (mesh_alpha.detach().cpu().numpy() > 0.0).astype(np.uint8)
                        mesh_alpha_np = cv2.resize(mesh_alpha_np, (render_w, render_h), interpolation=cv2.INTER_NEAREST).astype(bool)
                        mesh_overlay_bgr = np.full_like(base_bgr, 255, dtype=np.uint8)
                        mesh_overlay_bgr[mesh_alpha_np] = mesh_bgr[mesh_alpha_np]
                        cv2.putText(mesh_overlay_bgr, f"Frame: {i}", (20, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2, cv2.LINE_AA)
                        if upsample > 1:
                            base_for_output = cv2.resize(
                                base_bgr,
                                (output_w, output_h),
                                interpolation=cv2.INTER_LINEAR,
                            )
                            mesh_overlay_for_output = cv2.resize(
                                mesh_overlay_bgr,
                                (output_w, output_h),
                                interpolation=cv2.INTER_LINEAR,
                            )
                        else:
                            base_for_output = base_bgr
                            mesh_overlay_for_output = mesh_overlay_bgr

                        mesh_combined_bgr = np.concatenate([base_for_output, mesh_overlay_for_output], axis=1)
                        writer.append_data(mesh_combined_bgr[:, :, ::-1])
                        n_written += 1
                    if enable_gs:
                        gs_alpha_np = (gs_alpha.detach().cpu().numpy() > 0.0).astype(np.uint8)
                        gs_alpha_np = cv2.resize(gs_alpha_np, (render_w, render_h), interpolation=cv2.INTER_NEAREST).astype(bool)
                        gs_overlay_bgr = np.full_like(base_bgr, 255, dtype=np.uint8)
                        gs_overlay_bgr[gs_alpha_np] = gs_bgr[gs_alpha_np]
                        cv2.putText(gs_overlay_bgr, f"Frame: {i}", (20, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2, cv2.LINE_AA)
                        if upsample > 1:
                            base_for_output = cv2.resize(
                                base_bgr,
                                (output_w, output_h),
                                interpolation=cv2.INTER_LINEAR,
                            )
                            gs_overlay_for_output = cv2.resize(
                                gs_overlay_bgr,
                                (output_w, output_h),
                                interpolation=cv2.INTER_LINEAR,
                            )
                        else:
                            base_for_output = base_bgr
                            gs_overlay_for_output = gs_overlay_bgr
                        gs_combined_bgr = np.concatenate([base_for_output, gs_overlay_for_output], axis=1)
                        gs_writer.append_data(gs_combined_bgr[:, :, ::-1])
                        n_written_gs += 1
        finally:
            if writer is not None:
                writer.close()
            if gs_writer is not None:
                gs_writer.close()
            if object_mask_writer is not None:
                object_mask_writer.close()
            if video_cap is not None:
                video_cap.release()
        if writer is not None and n_written == 0:
            raise RuntimeError("No frames were rendered.")
        if enable_gs and n_written_gs == 0:
            raise RuntimeError("No GS frames were rendered.")
        if object_mask_writer is not None and n_written_object_mask == 0:
            raise RuntimeError("No object-mask frames were rendered.")

        if writer is not None:
            logger.info(f"Animation saved to {out_path}")
        if enable_gs:
            logger.info(f"GS animation saved to {gs_out_path}")
        if object_mask_writer is not None:
            logger.info(f"Object-mask animation saved to {object_mask_out_path}")