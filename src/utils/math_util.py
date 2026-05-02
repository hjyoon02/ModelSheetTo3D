'''
code from https://github.com/NVlabs/nvdiffrast/blob/main/samples/torch/util.py
'''


# Copyright (c) 2020, NVIDIA CORPORATION.  All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.

from config import dtype, device
import numpy as np
import torch
from scipy.spatial.transform import Rotation as R
import torch.nn.functional as F

def vp_mtx_torch(view_dir, ortho_scales, trans,
                up=torch.tensor([0., 1., 0.], dtype=dtype, device=device)):
    # View angles to directions
    # view_dir = view_angle_to_view_dir_torch(angles_rad)

    # OpenGL coordiante
    f = view_dir / torch.norm(view_dir, dim=1, keepdim=True)
    up_norm = up / torch.norm(up)
    
    s = torch.cross(f, up_norm.unsqueeze(0).expand_as(f), dim=1)
    s = s / torch.norm(s, dim=1, keepdim=True)
    
    u = torch.cross(s, f, dim=1)
    
    view = torch.eye(4, device=view_dir.device, dtype=view_dir.dtype).unsqueeze(0).repeat(f.shape[0], 1, 1)
    view[:, 0, :3] = s
    view[:, 1, :3] = u
    view[:, 2, :3] = -f

    # Move camera to back
    view[:, 0, 3] = -torch.sum(s * (-view_dir), dim=1)
    view[:, 1, 3] = -torch.sum(u * (-view_dir), dim=1)
    view[:, 2, 3] = torch.sum(f * (-view_dir), dim=1)
    
    # Orthographic projection matrix
    proj_mtx = ortho_proj_mtx_torch(ortho_scales, cx=trans[:, 0], cy=trans[:, 1])

    view_mtx = view if view.shape[0] > 1 else view[0]
    vp_mtx = proj_mtx @ view_mtx
    
    return vp_mtx

# def vp_mtx_torch(view_dir, ortho_scales, trans,
#                 up=torch.tensor([0., 1., 0.], dtype=dtype, device=device)):
#     """
#     Args:
#         view_dir: (N, 3) viewing directions
#         ortho_scales: (N,) ortho height (scale)
#         trans: (N, 2) cx, cy offsets (in pixels or normalized units)
#     """

#     # Normalize forward/up/right
#     f = view_dir / torch.norm(view_dir, dim=1, keepdim=True)
#     up_norm = up / torch.norm(up)

#     s = torch.cross(f, up_norm.unsqueeze(0).expand_as(f), dim=1)
#     s = s / torch.norm(s, dim=1, keepdim=True)
#     u = torch.cross(s, f, dim=1)

#     # View matrix init
#     view = torch.eye(4, device=view_dir.device, dtype=view_dir.dtype).unsqueeze(0).repeat(f.shape[0], 1, 1)
#     view[:, 0, :3] = s
#     view[:, 1, :3] = u
#     view[:, 2, :3] = -f

#     # Camera position (original, without cx/cy)
#     R = view[:, :3, :3]  # (N, 3, 3)
#     C = -view_dir.unsqueeze(2)  # (N, 3, 1)
#     t = torch.bmm(R, C).squeeze(2)  # (N, 3)
#     view[:, :3, 3] = -t

#     # Apply cx, cy as pan in view matrix (instead of projection)
#     cx = trans[:, 0]
#     cy = trans[:, 1]
#     scale = ortho_scales

#     # offset in camera plane: right(s) and up(u) directions
#     # offset = (2.0 * cx / scale)[:, None] * s + (-2.0 * cy / scale)[:, None] * u
#     offset = cx[:, None] * s + cy[:, None] * u
#     # view[:, 0, 3] += offset[:, 0]
#     # view[:, 1, 3] += offset[:, 1]
#     # view[:, 2, 3] += offset[:, 2]
#     view = view.clone()
#     view[:, :3, 3] = view[:, :3, 3] + offset


#     # Projection (only scale + depth + y-flip)
#     proj = torch.eye(4, device=scale.device, dtype=scale.dtype).unsqueeze(0).repeat(scale.shape[0], 1, 1)
#     proj[:, 0, 0] = 2.0 / scale
#     proj[:, 1, 1] = -2.0 / scale  # keep y-flip for image coords
#     proj[:, 2, 2] = -2.0 / (2.0 - 0.1)
#     proj[:, 2, 3] = -(2.0 + 0.1) / (2.0 - 0.1)

#     vp_mtx = proj @ view
#     return vp_mtx

def view_angle_to_view_dir_torch(angles_rad, 
                                 up=torch.tensor([0, 1, 0], dtype=dtype, device=device)):
    # View angles to directions
    view_dir = torch.stack([
        -torch.sin(angles_rad),
        torch.zeros_like(angles_rad),
        -torch.cos(angles_rad)
    ], dim=1)

    return view_dir

def view_angle_to_view_dir(view_angles, up=np.array([0, 1, 0])):
    # View angles to directions
    view_dir = np.stack([
        - np.sin(np.deg2rad(view_angles)),
        np.zeros_like(view_angles),
        - np.cos(np.deg2rad(view_angles))
    ], axis=1)

    return view_dir

def view_mtx_to_view_dir_torch(view_mtx):
    # ensure batch dimension
    if view_mtx.dim() == 2:
        view_mtx = view_mtx.unsqueeze(0)
    # extract forward axis: view[:,2,:3] = -f
    neg_f = view_mtx[:, 2, :3]
    f = -neg_f
    # recover original magnitude from translation: view[:,2,3] = -||view_dir||
    mag = -view_mtx[:, 2, 3]  # shape (N,)
    # reconstruct view_dir with original scale
    view_dir = f * mag.unsqueeze(-1)
    # return single vector if batch size is 1
    return view_dir if view_dir.shape[0] > 1 else view_dir[0]

def view_dir_to_view_mtx(view_dir, up=np.array([0, 1, 0])):
    # OpenGL coordiante
    f = view_dir / np.linalg.norm(view_dir, axis=1, keepdims=True)
    up_norm = up / np.linalg.norm(up)
    
    s = np.cross(f, up_norm)
    s = s / np.linalg.norm(s, axis=1, keepdims=True)
    
    u = np.cross(s, f)
    
    view = np.tile(np.eye(4), (f.shape[0], 1, 1))
    view[:, 0, :3] = s
    view[:, 1, :3] = u
    view[:, 2, :3] = -f

    # Move camera to back
    view[:, 0, 3] = -np.sum(s * (-view_dir), axis=1)
    view[:, 1, 3] = -np.sum(u * (-view_dir), axis=1)
    view[:, 2, 3] = np.sum(f * (-view_dir), axis=1)
    
    return view if view.shape[0] > 1 else view[0]

def ortho_proj_mtx_torch(scale, cx=0.0, cy=0.0, near=0.1, far=1000):
    # OpenGL coordinate
    # scale: 1-D tensor of shape (N,)
    N = scale.shape[0]
    proj = torch.eye(4, device=scale.device, dtype=scale.dtype).unsqueeze(0).repeat(N, 1, 1)
    proj[:, 0, 0] = 2.0 / scale
    proj[:, 1, 1] = -2.0 / scale  # flip y axis for image coordinate

    # principal point offset
    proj[:, 0, 3] = -2.0 * cx / scale
    proj[:, 1, 3] =  2.0 * cy / scale

    proj[:, 2, 2] = -2.0 / (far - near)
    proj[:, 2, 3] = -(far + near) / (far - near)
    return proj

def ortho_proj_mtx(scale=1.114, near=0.1, far=1000):
    # OpenGL coordinate
    proj = np.eye(4)
    proj[0, 0] = 2 / scale
    proj[1, 1] = -2 / scale # flip y axis for image coordinate
    proj[2, 2] = -2 / (far - near)
    proj[2, 3] = -(far + near) / (far - near)
    
    return proj

def convert_yup_to_zup(matrix_yup):
    """
    Convert a 4x4 y-up transformation matrix to an equivalent z-up matrix.

    Args:
      matrix_yup: 4x4 numpy matrix in y-up coordinate system.

    Returns:
      matrix_zup: 4x4 numpy matrix in z-up coordinate system.
    """
    # Rotation matrix Q for y-up → z-up conversion (R_x(-90°))
    Q = np.array([[1,  0,  0, 0],
                  [0,  0,  1, 0],
                  [0, -1,  0, 0],
                  [0,  0,  0, 1]])

    # Q is orthogonal, so its inverse is its transpose
    Q_inv = Q.T

    # Similarity transform: M_zup = Q_inv * M_yup * Q
    matrix_zup = Q_inv @ matrix_yup @ Q
    return matrix_zup

def transform_pos(mtx, pos):
    posw = torch.cat([pos, torch.ones([pos.shape[0], 1]).cuda()], axis=1)
    return torch.matmul(posw, mtx.t())[None, ...]
#----------------------------------------------------------------------------
# Projection and transformation matrix helpers.
#----------------------------------------------------------------------------

def projection(x=0.1, n=1.0, f=50.0):
    return np.array([[n/x,    0,            0,              0],
                     [  0,  n/x,            0,              0],
                     [  0,    0, -(f+n)/(f-n), -(2*f*n)/(f-n)],
                     [  0,    0,           -1,              0]]).astype(np.float32)

def translate(x, y, z):
    return np.array([[1, 0, 0, x],
                     [0, 1, 0, y],
                     [0, 0, 1, z],
                     [0, 0, 0, 1]]).astype(np.float32)

def rotate_x(a):
    s, c = np.sin(a), np.cos(a)
    return np.array([[1,  0, 0, 0],
                     [0,  c, s, 0],
                     [0, -s, c, 0],
                     [0,  0, 0, 1]]).astype(np.float32)

def rotate_y(a):
    s, c = np.sin(a), np.cos(a)
    return np.array([[ c, 0, s, 0],
                     [ 0, 1, 0, 0],
                     [-s, 0, c, 0],
                     [ 0, 0, 0, 1]]).astype(np.float32)

def random_rotation_translation(t):
    m = np.random.normal(size=[3, 3])
    m[1] = np.cross(m[0], m[2])
    m[2] = np.cross(m[0], m[1])
    m = m / np.linalg.norm(m, axis=1, keepdims=True)
    m = np.pad(m, [[0, 1], [0, 1]], mode='constant')
    m[3, 3] = 1.0
    m[:3, 3] = np.random.uniform(-t, t, size=[3])
    return m

#----------------------------------------------------------------------------
# Bilinear downsample by 2x.
#----------------------------------------------------------------------------

def bilinear_downsample(x):
    w = torch.tensor([[1, 3, 3, 1], [3, 9, 9, 3], [3, 9, 9, 3], [1, 3, 3, 1]], dtype=torch.float32, device=x.device) / 64.0
    w = w.expand(x.shape[-1], 1, 4, 4) 
    x = torch.nn.functional.conv2d(x.permute(0, 3, 1, 2), w, padding=1, stride=2, groups=x.shape[-1])
    return x.permute(0, 2, 3, 1)


### Additional ###
def compute_vertex_normals(verts, faces):
    # Compute per-face normals
    face_normals = torch.linalg.cross(verts[faces[:, 1]] - verts[faces[:, 0]],
                            verts[faces[:, 2]] - verts[faces[:, 0]])

    # Accumulate face normals into vertex normals
    vertex_normals = torch.zeros_like(verts)

    # Add each face normal to the vertices it references
    for i in range(3):
        vertex_normals[faces[:, i]] += face_normals

    # Normalize per-vertex normals
    vertex_normals = vertex_normals / torch.norm(vertex_normals, dim=-1, keepdim=True)
    
    return vertex_normals

def compute_face_normals(verts: torch.Tensor, 
                         faces: torch.Tensor
                        ) -> torch.Tensor:
    """
    Compute per-face normals for a triangular mesh.

    Args:
        verts:  (V, 3) float tensor of vertex positions.
        faces:  (F, 3) int tensor of indices into verts (each row is a triangle).

    Returns:
        normals: (F, 3) float tensor of unit-length face normals.
    """
    # Extract three vertex positions per triangle
    v0 = verts[faces[:, 0]]  # (F,3)
    v1 = verts[faces[:, 1]]  # (F,3)
    v2 = verts[faces[:, 2]]  # (F,3)

    # Compute unnormalized normals via cross product of two edge vectors
    face_normals = torch.cross(v1 - v0, v2 - v0, dim=1)  # (F,3)

    # Normalize to unit vectors
    norms = face_normals.norm(dim=1, keepdim=True).clamp(min=1e-6)
    face_normals = face_normals / norms

    return face_normals

def normalize_vertices(v):
    trans_ori = np.mean(v, axis=0)
    scale_ori = np.array([np.max(np.abs(v[:, i])) for i in range(3)])
    scale_ori = np.max(np.linalg.norm(v, axis=-1)) * 2
    v_norm = (v - trans_ori[np.newaxis, :]) / scale_ori
    return v_norm, scale_ori, trans_ori


def solve_projection(A: torch.Tensor,
                    b: torch.Tensor,
                    x0: torch.Tensor = None,
                    reg_lambda: float = 1e-3,
                    eps: float = 1e-6):
    """
    A: (m,3) projection matrix stack
    b: (m,)   observation vector
    x0: (3,)  optional prior for regularization
    reg_lambda: ridge weight
    eps: singular value threshold for rank
    returns:
    x:        (3,) final solution
    rank:     int rank
    nullspace:(3,3-rank) null-space basis vectors
    """
    # 1) SVD decomposition
    U, S, Vh = torch.linalg.svd(A, full_matrices=False)
    rank = int((S > eps).sum().item())
    nullspace = Vh.T[:, rank:]   # (3, 3-rank)

    # print(f"[INFO] rank = {rank}, null-space dim = {3-rank}")

    # 2) Full-rank: unique least-squares solution
    if rank == 3:
        # Equivalent to using pseudoinverse
        x = torch.linalg.pinv(A) @ b
        # print("  → full rank: unique solution.")
        return x, rank, nullspace

    # 3) Under-determined: minimum-norm solution
    x_min_norm = torch.linalg.pinv(A) @ b
    # print("  → under-determined: minimal-norm solution via pinv:", x_min_norm)

    # 4) optional regularization toward x0
    if x0 is not None:
        # print(f"  → regularizing toward x0={x0.tolist()} with λ={reg_lambda}")
        ATA = A.T @ A
        M = ATA + reg_lambda * torch.eye(3, device=A.device, dtype=A.dtype)
        rhs = A.T @ b + reg_lambda * x0
        x_reg = torch.linalg.solve(M, rhs)
        # print("  → regularized solution:", x_reg)
        return x_reg, rank, nullspace

    # default: use minimal-norm solution
    return x_min_norm, rank, nullspace

def warp_proj_gpu(proj: torch.Tensor,
                mapping: list,
                H: int,
                W: int,
                fill_iters: int = 3) -> torch.Tensor:
    """
    Args:
        proj:        (V, n_views, 2)  normalized coords in [-1,1], on GPU
        mapping:     list of length n_views, each is (src, tgt) both (N_ctrl,2) Tensor
        mask_list:   list of length n_views, each is BoolTensor (H,W), True where mapping exists
        H, W:        grid height & width
        fill_iters:  how many times to diffuse/interpolate into holes

    Returns:
        warped:      (V, n_views, 2)  normalized coords in [-1,1], on GPU
    """
    device = proj.device
    dtype  = proj.dtype

    # 1) normalized[-1,1] → pixel coords [0..W-1], [0..H-1]
    scale = torch.tensor([W-1, H-1], device=device, dtype=dtype)
    proj_px = (proj + 1) * 0.5 * scale   # (V, n_views, 2)

    V, n_views, _ = proj_px.shape
    warped_px = torch.empty_like(proj_px)

    # Prepare 3×3 averaging kernel
    kernel = torch.ones((1,1,3,3), device=device, dtype=dtype)

    for i in range(n_views):
        src, tgt   = mapping[i]
        mask = torch.zeros((H, W), device=device, dtype=torch.bool)
        src_x = src[:,0].long()
        src_y = src[:,1].long()
        mask[src_y, src_x] = True
        mask = mask.unsqueeze(0).unsqueeze(0).float()  

        # 2) Build sparse flow field
        grid = torch.zeros((H, W, 2), device=device, dtype=dtype)
        src_x = src[:,0].long()
        src_y = src[:,1].long()
        grid[src_y, src_x] = tgt   # (H,W,2)
        # reshape for conv: (1,2,H,W)
        grid = grid.permute(2,0,1).unsqueeze(0)
        # 3) Fill holes (mask==False) by iteratively averaging neighboring True values
        for _ in range(fill_iters):
            # numerator: channel values * mask
            num = F.conv2d(grid * mask,    kernel.repeat(2,1,1,1), padding=1, groups=2)
            # denominator: sum of mask
            den = F.conv2d(mask,           kernel,            padding=1)
            filled = num / (den + 1e-6)    # (1,2,H,W)
            # Keep original where mask==1, use filled elsewhere
            grid = torch.where(mask.repeat(1,2,1,1).bool(), grid, filled)

        # 4) bilinear sampling
        pts = proj_px[:, i, :]           # (V,2)
        x, y = pts[:,0], pts[:,1]
        # corner indices
        x0 = torch.floor(x).clamp(0, W-2);  y0 = torch.floor(y).clamp(0, H-2)
        x1 = x0 + 1;                        y1 = y0 + 1
        wx = (x - x0).unsqueeze(1);         wy = (y - y0).unsqueeze(1)

        # (1,2,H,W) → (H,W,2)
        gf = grid.squeeze(0).permute(1,2,0)

        i00 = gf[y0.long(), x0.long()];  i10 = gf[y0.long(), x1.long()]
        i01 = gf[y1.long(), x0.long()];  i11 = gf[y1.long(), x1.long()]

        mapped = (
            i00 * (1-wx)*(1-wy)
            + i10 * (   wx)*(1-wy)
            + i01 * (1-wx)*(   wy)
            + i11 * (   wx)*(   wy)
        )  # (V,2)

        warped_px[:, i, :] = mapped

    # 5) pixel coords → normalized[-1,1]
    warped = warped_px / scale * 2 - 1
    return warped

def compute_adjacency_and_geo_weights(vertices, faces):
    """
    Compute face adjacency and cotangent-based geometric weights.
    Returns a list of tuples (face_i, face_j, w_geo, edge_vertices).
    """
    edge_dict = {}
    for fi, face in enumerate(faces):
        for k in range(3):
            v0, v1 = face[k], face[(k+1)%3]
            edge = tuple(sorted((v0, v1)))
            edge_dict.setdefault(edge, []).append(fi)
    adjacency = []
    for edge, fs in edge_dict.items():
        if len(fs) == 2:
            i, j = fs
            v0, v1 = vertices[edge[0]], vertices[edge[1]]
            opp_i = vertices[list(set(faces[i]) - set(edge))[0]]
            opp_j = vertices[list(set(faces[j]) - set(edge))[0]]
            def cot(a, b, c):
                u = a - b
                v = c - b
                return np.dot(u, v) / np.linalg.norm(np.cross(u, v))
            alpha = cot(opp_i, v0, v1)
            beta  = cot(opp_j, v1, v0)
            w_geo = 0.5 * (alpha + beta)
            w_geo = np.clip(w_geo, a_min=0.0, a_max=1.0)
            adjacency.append((i, j, w_geo, edge))
    return adjacency


def unproject_ndc(ndc_pts: torch.Tensor,
                  inv_vp: torch.Tensor) -> torch.Tensor:
    """
    ndc_homo: (N, 4), homogeneous clip coords
    inv_vp:    (4, 4), inverse of (proj @ view @ model)
    returns:
        pts3d: (N, 3), world-space 3D points
    """
    # 1) Convert to world-space homogeneous coordinates
    world_h = ndc_pts @ inv_vp.t()                   # (H*W, 4)

    # 2) Divide by w to get Cartesian coordinates
    w = world_h[:, 3:4].clamp(min=1e-8)
    world_xyz = world_h[:, :3] / w                     # (H*W, 3)

    return world_xyz

