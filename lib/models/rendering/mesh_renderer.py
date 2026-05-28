import numpy as np
import omegaconf
import torch
import torch.nn as nn
import torchvision.transforms.functional as F

from pytorch3d.structures.meshes import Meshes
from pytorch3d.renderer import (
    PerspectiveCameras, DirectionalLights,
    MeshRenderer, MeshRasterizer,
    SoftPhongShader, HardPhongShader, RasterizationSettings, TexturesVertex, Materials
)

from .utils.typing import *
from lib.models.rendering.gs_renderer import Camera


class Mesh3DRenderer(nn.Module):
    def __init__(self, device='cuda'):
        super().__init__()
        self.device = device

    def __call__(self,
        human_verts, 
        human_faces, 
        object_verts = None, 
        object_faces = None,
        object_colors = None,
        c2ws: Float[Tensor, "Nv 4 4"] = None, 
        intrinsics: Float[Tensor, "Nv 4 4"] = None,
        height: int = None,
        width: int = None,
        background_color: Optional[Float[Tensor, "Nv 3"]] = None,
    ):
        v_colors = torch.zeros_like(human_verts) + 0.8
        
        if object_faces is None or object_colors is None:
            mesh = Meshes(verts=[human_verts], faces=[human_faces], textures=TexturesVertex(verts_features=v_colors[None]))
        else:
            verts = torch.cat((human_verts, object_verts))
            faces = torch.cat((human_faces, object_faces + len(human_verts)))
            v_colors = torch.cat((v_colors, object_colors))
            mesh = Meshes(verts=[verts], faces=[faces], textures=TexturesVertex(verts_features=v_colors[None]))

        out = {"comp_rgb": [], "comp_mask": []}
        for v_idx, (c2w, intrinsic) in enumerate(zip(c2ws, intrinsics)):
            focal = torch.tensor(intrinsic[[0, 1], [0, 1]]).to(self.device) .unsqueeze(0)
            princpt = torch.tensor(intrinsic[[0, 1], [2, 2]]).to(self.device) .unsqueeze(0)
            w2c = torch.inverse(c2w)
            R, T = w2c[:3, :3].unsqueeze(0), w2c[:3, 3].unsqueeze(0)

            cameras = PerspectiveCameras(focal_length=-focal, principal_point=princpt, image_size=((height, width),) ,
                                    in_ndc=False, device=self.device)

            lights = DirectionalLights(
                device=self.device,
                direction=[[0.0, 0.0, -1.0]],       
                ambient_color=[[0.5, 0.5, 0.5]],
                diffuse_color=[[0.5, 0.5, 0.5]],
                specular_color=[[0.0, 0.0, 0.0]]
            )

            raster_settings = RasterizationSettings(
                image_size=(height, width),
                blur_radius=0.0,
                faces_per_pixel=1,
                bin_size=0,
            )

            renderer = MeshRenderer(
                MeshRasterizer(cameras=cameras, raster_settings=raster_settings),
                HardPhongShader(cameras=cameras, lights=lights, device=self.device)
            )
            
            verts = mesh.verts_padded()
            num_verts = verts.shape[1]
            verts_homogeneous = torch.cat([verts[0], torch.ones(num_verts, 1, device=self.device)], dim=1)
            transformed_verts = torch.matmul(w2c, verts_homogeneous.T).T[:, :3]
            mesh = mesh.update_padded(new_verts_padded=transformed_verts.unsqueeze(0))
            rendered = renderer(mesh)

            # import cv2
            # cv2.imwrite('debug2.png', rendered[0][:,:,:3].cpu().numpy()[:,:,::-1]*255)
            out["comp_rgb"].append(rendered[0][:,:,:3])
            out["comp_mask"].append(rendered[0][:,:,3:])
            
        out = {k: torch.stack(v, dim=0) for k, v in out.items()}
        return out