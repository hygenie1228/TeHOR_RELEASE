import math
import os
import numpy as np
import torch
from plyfile import PlyData, PlyElement
from torch import nn
from torch import Tensor
import copy
import smplx
import trimesh

from pytorch3d.transforms import euler_angles_to_matrix, matrix_to_quaternion, quaternion_multiply
from .rendering.utils.sh_utils import RGB2SH, SH2RGB
from .rendering.utils.utils import rigid_align, get_contact_from_prompt


def inverse_sigmoid(x):
    if isinstance(x, float):
        x = torch.tensor(x).float()

    return torch.log(x / (1 - x))


class GaussianModel(nn.Module):    
    def setup_functions(self):
        self.scaling_activation = torch.exp
        self.scaling_inverse_activation = torch.log

        self.opacity_activation = torch.sigmoid
        self.inverse_opacity_activation = inverse_sigmoid
        self.rotation_activation = torch.nn.functional.normalize

        # rgb activation function
        self.rgb_activation = torch.sigmoid

    def __init__(self, xyz=None, opacity=None, rotation=None, scaling=None, shs=None, use_rgb=True, device='cpu') -> None:
        """
        Initializes the GSRenderer object.
        Args:
            xyz (Tensor): The xyz coordinates.
            opacity (Tensor): The opacity values.
            rotation (Tensor): The rotation values.
            scaling (Tensor): The scaling values.
            before_activate: if True, the output appearance is needed to process by activation function.
            shs (Tensor): The spherical harmonics coefficients.
            use_rgb (bool, optional): Indicates whether shs represents RGB values. Defaults to True.
        """
        super().__init__()
        self.setup_functions()

        self.xyz: Tensor = xyz
        self.opacity: Tensor = opacity
        self.rotation: Tensor = rotation
        self.scaling: Tensor = scaling
        self.shs: Tensor = shs  # [B, SH_Coeff, 3]

        self.use_rgb = use_rgb  # shs indicates rgb?
        if type(device) != str:
            device = str(device).split(':')[0]
        self.device = device

    @property
    def get_xyz(self):
        return self.xyz

    @property
    def get_rotation(self):
        return self.rotation

    @property
    def get_scaling(self):
        return self.scaling
    
    @property
    def get_opacity(self):
        return self.opacity

    def construct_list_of_attributes(self):
        l = ["x", "y", "z", "nx", "ny", "nz"]
        features_dc = self.shs[:, :1]
        features_rest = self.shs[:, 1:]

        for i in range(features_dc.shape[1] * features_dc.shape[2]):
            l.append("f_dc_{}".format(i))
        for i in range(features_rest.shape[1] * features_rest.shape[2]):
            l.append("f_rest_{}".format(i))
        l.append("opacity")
        for i in range(self.scaling.shape[1]):
            l.append("scale_{}".format(i))
        for i in range(self.rotation.shape[1]):
            l.append("rot_{}".format(i))
        return l

    def save_ply(self, path):
        xyz = self.get_xyz.detach().cpu().numpy()
        normals = np.zeros_like(xyz)

        if self.use_rgb:
            shs = RGB2SH(self.shs)
        else:
            shs = self.shs

        features_dc = shs[:, :1]
        features_rest = shs[:, 1:]

        f_dc = (
            features_dc.float().detach().flatten(start_dim=1).contiguous().cpu().numpy()
        )
        f_rest = (
            features_rest.float()
            .detach()
            .flatten(start_dim=1)
            .contiguous()
            .cpu()
            .numpy()
        )
        opacities = (
            inverse_sigmoid(torch.clamp(self.get_opacity, 1e-3, 1 - 1e-3))
            .detach()
            .cpu()
            .numpy()
        )

        scale = np.log(self.get_scaling.detach().cpu().numpy())
        rotation = self.get_rotation.detach().cpu().numpy()

        dtype_full = [
            (attribute, "f4") for attribute in self.construct_list_of_attributes()
        ]

        elements = np.empty(xyz.shape[0], dtype=dtype_full)
        attributes = np.concatenate(
            (xyz, normals, f_dc, f_rest, opacities, scale, rotation), axis=1
        )
        elements[:] = list(map(tuple, attributes))
        el = PlyElement.describe(elements, "vertex")
        PlyData([el]).write(path)

    def load_ply(self, path):

        plydata = PlyData.read(path)

        xyz = np.stack(
            (
                np.asarray(plydata.elements[0]["x"]),
                np.asarray(plydata.elements[0]["y"]),
                np.asarray(plydata.elements[0]["z"]),
            ),
            axis=1,
        )
        opacities = np.asarray(plydata.elements[0]["opacity"])[..., np.newaxis]

        features_dc = np.zeros((xyz.shape[0], 3, 1))
        features_dc[:, 0, 0] = np.asarray(plydata.elements[0]["f_dc_0"])
        features_dc[:, 1, 0] = np.asarray(plydata.elements[0]["f_dc_1"])
        features_dc[:, 2, 0] = np.asarray(plydata.elements[0]["f_dc_2"])

        extra_f_names = [
            p.name
            for p in plydata.elements[0].properties
            if p.name.startswith("f_rest_")
        ]

        extra_f_names = sorted(extra_f_names, key=lambda x: int(x.split("_")[-1]))
        sh_degree = int(math.sqrt((len(extra_f_names) + 3) / 3)) - 1

        print("load sh degree: ", sh_degree)

        features_extra = np.zeros((xyz.shape[0], len(extra_f_names)))
        for idx, attr_name in enumerate(extra_f_names):
            features_extra[:, idx] = np.asarray(plydata.elements[0][attr_name])
        # Reshape (P,F*SH_coeffs) to (P, F, SH_coeffs except DC)
        # 0, 3, 8, 15
        features_extra = features_extra.reshape(
            (features_extra.shape[0], 3, (sh_degree + 1) ** 2 - 1)
        )

        scale_names = [
            p.name
            for p in plydata.elements[0].properties
            if p.name.startswith("scale_")
        ]
        scale_names = sorted(scale_names, key=lambda x: int(x.split("_")[-1]))
        scales = np.zeros((xyz.shape[0], len(scale_names)))
        for idx, attr_name in enumerate(scale_names):
            scales[:, idx] = np.asarray(plydata.elements[0][attr_name])

        rot_names = [
            p.name for p in plydata.elements[0].properties if p.name.startswith("rot")
        ]
        rot_names = sorted(rot_names, key=lambda x: int(x.split("_")[-1]))
        rots = np.zeros((xyz.shape[0], len(rot_names)))
        for idx, attr_name in enumerate(rot_names):
            rots[:, idx] = np.asarray(plydata.elements[0][attr_name])

        xyz = torch.from_numpy(xyz).to(self.device)
        opacities = torch.from_numpy(opacities).to(self.device)
        rotation = torch.from_numpy(rots).to(self.device)
        scales = torch.from_numpy(scales).to(self.device)
        features_dc = torch.from_numpy(features_dc).to(self.device)
        features_rest = torch.from_numpy(features_extra).to(self.device)

        shs = torch.cat([features_dc, features_rest], dim=2)

        if self.use_rgb:
            shs = SH2RGB(shs)
        else:
            shs = shs

        self.xyz: Tensor = xyz
        self.opacity: Tensor = self.opacity_activation(opacities)
        self.rotation: Tensor = self.rotation_activation(rotation)
        self.scaling: Tensor = self.scaling_activation(scales)
        self.shs: Tensor = shs.permute(0, 2, 1)

        self.active_sh_degree = sh_degree

    def clone(self):
        xyz = self.xyz.clone()
        opacity = self.opacity.clone()
        rotation = self.rotation.clone()
        scaling = self.scaling.clone()
        shs = self.shs.clone()
        use_rgb = self.use_rgb
        device = self.device
        return GaussianModel(xyz, opacity, rotation, scaling, shs, use_rgb, device=device)


    @classmethod
    def merge(cls, *models):
        """
        Create a new GaussianModel by concatenating multiple GaussianModel instances.
        """
        base = models[0]
        assert all(m.use_rgb == base.use_rgb for m in models), "RGB mode mismatch"
        assert all(m.device == base.device for m in models), "Device mismatch"

        def get_attr(m, name, fallback):
            return getattr(m, name) if hasattr(m, name) else getattr(m, fallback)

        xyz      = torch.cat([get_attr(m, "get_xyz", "xyz")         for m in models], dim=0)
        opacity  = torch.cat([get_attr(m, "get_opacity", "opacity") for m in models], dim=0)
        rotation = torch.cat([get_attr(m, "get_rotation", "rotation") for m in models], dim=0)
        scaling  = torch.cat([get_attr(m, "get_scaling", "scaling")   for m in models], dim=0)
        shs      = torch.cat([m.shs for m in models], dim=0)

        return cls(xyz, opacity, rotation, scaling, shs, use_rgb=base.use_rgb, device=base.device)


class HumanGaussianModel(GaussianModel):
    def __init__(self, gs=None, attr_path=None, query_points=None, path=None, smplx_params=None, smplx_model=None, contact_prompt=None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if attr_path is not None:
            from lib.outputs.output import GaussianAppOutput
            gs_attr = np.load(attr_path) 
            gs_attr = {key: torch.tensor(gs_attr[key]).to(self.device) for key in gs_attr}
            self.gs_attr = GaussianAppOutput(**gs_attr)
            self.query_points = query_points

            self.cano_xyz = self.gs_attr.offset_xyz.clone()
            self.cano_rotation = self.gs_attr.rotation.clone()
            self.opacity = self.gs_attr.opacity.clone()
            self.scaling = self.gs_attr.scaling.clone()
            self.shs = self.gs_attr.shs.clone()
            self.use_rgb = self.gs_attr.use_rgb
        elif gs is not None:
            self.xyz = gs.xyz.clone()
            self.opacity = gs.opacity.clone()
            self.rotation = gs.rotation.clone()
            self.scaling = gs.scaling.clone()
            self.shs = gs.shs.clone()
            self.use_rgb = gs.use_rgb
            self.device = gs.device
        elif path is not None:
            self.load_ply(path)

        # Load smplx
        self.smplx_model = smplx_model 
        self.smplx_layer = copy.deepcopy(smplx_model.smplx_layer)
        self.smplx_params = smplx_params

        # Contact vertices
        if contact_prompt is not None:
            self.contact_vertices = get_contact_from_prompt(contact_prompt).to(self.device)
        else:
            self.contact_vertices = None

        # Set trainable paramters
        self.betas = nn.Parameter(smplx_params['betas'], requires_grad=True) 
        self.root_pose = nn.Parameter(smplx_params['root_pose'], requires_grad=True) 
        self.body_pose = nn.Parameter(smplx_params['body_pose'], requires_grad=True) 
        self.lhand_pose = nn.Parameter(smplx_params['lhand_pose'], requires_grad=True) 
        self.rhand_pose = nn.Parameter(smplx_params['rhand_pose'], requires_grad=True) 

        self.cano_xyz = nn.Parameter(self.cano_xyz, requires_grad=True) 
        self.cano_rotation = nn.Parameter(self.cano_rotation, requires_grad=True) 
        self.opacity = nn.Parameter(self.opacity, requires_grad=True) 
        self.scaling = nn.Parameter(self.scaling, requires_grad=True) 
        self.shs = nn.Parameter(self.shs, requires_grad=True) 
        
        # Pose deformation
        self.pose_deformation()

    @property
    def get_xyz(self):
        return self.xyz
    
    @property
    def get_rotation(self):
        return self.rotation

    @property
    def get_scaling(self):
        return self.scaling

    @property
    def get_smplx_body(self):
        output = self.smplx_layer(
            betas=self.betas,
            global_orient=self.root_pose,
            body_pose=self.body_pose,
            left_hand_pose=self.lhand_pose,
            right_hand_pose=self.rhand_pose,
            jaw_pose=self.smplx_params['jaw_pose'],
            leye_pose=self.smplx_params['leye_pose'],
            reye_pose=self.smplx_params['reye_pose'],
            expression=self.smplx_params['expr'],   
        )

        vertices = output.vertices[0]
        faces = torch.tensor(self.smplx_layer.faces).float().to(self.device)
        joints = output.joints[0]
        return vertices, faces, joints
        

    def pose_deformation(self):
        with torch.autocast(device_type=self.device, dtype=torch.float32): # REMOVE?
            mean_3d = self.query_points + self.cano_xyz # canonical space offset
            transform_mat_neutral_pose = self.smplx_params["transform_mat_neutral_pose"]
            mean_3d, query_points = mean_3d[None], self.query_points[None]
            transform_mat_neutral_pose = transform_mat_neutral_pose[None]

            smplx_data = {
                "betas": self.betas,
                "root_pose": self.root_pose,
                "body_pose": self.body_pose,
                "lhand_pose": self.lhand_pose,
                "rhand_pose": self.rhand_pose,
                "jaw_pose": self.smplx_params["jaw_pose"],
                "leye_pose": self.smplx_params["leye_pose"],
                "reye_pose": self.smplx_params["reye_pose"],
                "trans": self.smplx_params["trans"]
            }

            mean_3d, transform_matrix = (
                self.smplx_model.transform_to_posed_verts_from_neutral_pose(
                    mean_3d,
                    smplx_data,
                    query_points,
                    transform_mat_neutral_pose=transform_mat_neutral_pose,  # from predefined pose to zero-pose matrix
                    device=self.device,
                )
            )

            num_view, N, _, _ = transform_matrix.shape
            transform_rotation = transform_matrix[:, :, :3, :3]

            rigid_rotation_matrix = torch.nn.functional.normalize(matrix_to_quaternion(transform_rotation), dim=-1)
            I = matrix_to_quaternion(torch.eye(3)).to(self.device)

            # inference constrain
            is_constrain_body = self.smplx_model.is_constrain_body
            rigid_rotation_matrix[:, is_constrain_body] = I
            rotation_neutral_pose = self.cano_rotation.unsqueeze(0).repeat(num_view, 1, 1)
            rotation_pose_verts = quaternion_multiply(rigid_rotation_matrix, rotation_neutral_pose)

            # Assign xyz & rotation
            self.xyz = mean_3d[0]
            self.rotation = rotation_pose_verts[0]


class ObjectGaussianModel(GaussianModel):
    def __init__(self, gs=None, path=None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if gs is not None:
            self.xyz = gs.xyz.clone()
            self.opacity = gs.opacity.clone()
            self.rotation = gs.rotation.clone()
            self.scaling = gs.scaling.clone()
            self.shs = gs.shs.clone()
            self.use_rgb = gs.use_rgb
            self.device = gs.device
        elif path is not None:
            self.load_ply(path)

        if path is not None:
            mesh_path = path.replace('gs_model.ply', 'model.obj')
        else:
            mesh_path = None

        # Load textured mesh (for evaluation)
        self.mesh_vertices, self.mesh_faces, self.mesh_colors = None, None, None
        if mesh_path is not None and os.path.isfile(mesh_path):
            mesh = trimesh.load(mesh_path)
            if mesh.vertices.shape == self.xyz.shape:
                mesh.vertices = rigid_align(mesh.vertices, self.xyz.cpu().numpy())
            self.mesh_vertices = torch.tensor(mesh.vertices).float().to(self.device)
            self.mesh_faces = torch.tensor(mesh.faces).float().to(self.device)

            vertex_colors = mesh.visual.vertex_colors if hasattr(mesh.visual, "vertex_colors") else None
            if vertex_colors is not None and not np.all(np.asarray(vertex_colors)[:, :3] == 102):
                self.mesh_colors = torch.tensor(np.asarray(vertex_colors)[:, :3] / 255.).float().to(self.device)
            else:
                default_color = torch.tensor([0.38, 0.42, 0.88], dtype=torch.float32, device=self.device)
                self.mesh_colors = default_color.unsqueeze(0).repeat(self.mesh_vertices.shape[0], 1)

        # Set trainable paramters
        self.rot = nn.Parameter(torch.zeros(3, device=self.device), requires_grad=True) 
        self.scale = nn.Parameter(torch.zeros(1, device=self.device), requires_grad=True) 
        self.trans_xy = nn.Parameter(torch.zeros(2, device=self.device), requires_grad=True) 
        self.trans_z = nn.Parameter(torch.zeros(1, device=self.device), requires_grad=True) 

        self.xyz = nn.Parameter(self.xyz, requires_grad=True) 
        self.rotation = nn.Parameter(self.rotation, requires_grad=True) 
        self.opacity = nn.Parameter(self.opacity, requires_grad=True) 
        self.scaling = nn.Parameter(self.scaling, requires_grad=True) 
        self.shs = nn.Parameter(self.shs, requires_grad=True) 

        # self.scale_activation = lambda x: torch.clamp(5 * torch.tanh(x) + 1, min=0) # Max 10x
        self.scale_activation = torch.exp
        self.rotation_activation = torch.nn.functional.normalize

    @property
    def get_xyz(self):
        # return self.xyz
        x_angle, y_angle, z_angle = self.rot
        R = euler_angles_to_matrix(torch.stack([x_angle, y_angle, z_angle], dim=-1), convention='XYZ')
        center = self.xyz.mean(dim=0, keepdim=True)

        xyz = (self.xyz - center) * self.scale_activation(self.scale)
        xyz = xyz @ R.T
        xyz = xyz + center + torch.cat((self.trans_xy, self.trans_z))
        return xyz

    @property
    def get_rotation(self):
        # return self.rotation
        x_angle, y_angle, z_angle = self.rot
        R = euler_angles_to_matrix(torch.stack([x_angle, y_angle, z_angle], dim=-1), convention='XYZ')
        R_quat = matrix_to_quaternion(R.unsqueeze(0)) 
        rotation = quaternion_multiply(R_quat, self.rotation) 
        return self.rotation_activation(rotation)

    @property
    def get_scaling(self):
        # return self.scaling
        return self.scaling * self.scale_activation(self.scale)

    @property
    def get_obj_mesh(self):
        if self.mesh_vertices is None:
            return None, None, None
            
        x_angle, y_angle, z_angle = self.rot
        R = euler_angles_to_matrix(torch.stack([x_angle, y_angle, z_angle], dim=-1), convention='XYZ')
        center = self.xyz.mean(dim=0, keepdim=True)

        xyz = (self.mesh_vertices - center) * self.scale_activation(self.scale)
        xyz = xyz @ R.T
        xyz = xyz + center + torch.cat((self.trans_xy, self.trans_z))
        return xyz, self.mesh_faces, self.mesh_colors
    
    