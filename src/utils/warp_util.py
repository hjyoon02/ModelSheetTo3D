import torch
import torch.nn.functional as F
import numpy as np
from scipy.interpolate import RectBivariateSpline

def warp_pts_with_flow(
    src_pts: torch.Tensor,
    flow_full: torch.Tensor,
    interp_mode='bilinear'
) -> torch.Tensor:
    """
    Warp source points by a dense flow field.

    Args:
        src_pts: (N, 2) tensor of (x, y) pixel coordinates.
        flow_full: (1, 2, H, W) tensor of per-pixel displacements (in pixels).

    Returns:
        warped_pts: (N, 2) tensor of warped (x, y) coordinates.
    """
    # get height and width from flow
    _, _, H, W = flow_full.shape

    # split x and y
    x = src_pts[:, 0]
    y = src_pts[:, 1]

    # normalize coordinates to [-1, 1] for grid_sample
    x_norm = x / (W - 1) * 2 - 1
    y_norm = y / (H - 1) * 2 - 1

    # build sampling grid: (1, 1, N, 2)
    grid = torch.stack((x_norm, y_norm), dim=1)            # (N, 2)
    grid = grid.view(1, 1, -1, 2)

    # sample displacement at each point (bilinear)
    disp = F.grid_sample(
        flow_full,
        grid,
        mode=interp_mode,
        padding_mode='border',
        align_corners=True
    )                                                      # (1, 2, 1, N)
    disp = disp.view(2, -1).permute(1, 0)                  # (N, 2)

    # add displacement to original points
    warped_pts = src_pts + disp

    return warped_pts

def warp_image_with_flow(img_, flow, *, align_corners=False, flow_in_pixels=False,
                         interp_mode='bilinear', padding_mode='border'):
    """
    img  : (C,H,W) or (N,C,H,W)
    flow : (2,H,W)  or (N,2,H,W)  -- (dx, dy)
           - assumed to be in grid_sample normalized [-1,1] coordinates by default
           - if flow_in_pixels=True, pixel-unit flow is converted to [-1,1] internally
    returns: warped image with the same batch/channel shape as img

    Uses inverse warping: grid = id - flow
    """
    if img_.dim() == 3:
        img = img_.unsqueeze(0)  # (1,C,H,W)
    elif img_.dim() == 2:
        img = img_.unsqueeze(0).unsqueeze(0)  # (1,1,H,W)

    N, C, H, W = img.shape

    if flow.dim() == 3 and flow.shape[0] == 2:
        flow = flow.unsqueeze(0)  # (1,2,H,W)
    elif flow.dim() == 4 and flow.shape[1] == 2:
        pass
    else:
        raise ValueError("flow must be (2,H,W) or (N,2,H,W)")

    # Batch broadcast: replicate flow if it has 1 sample but img has N
    if flow.shape[0] == 1 and N > 1:
        flow = flow.expand(N, -1, -1, -1)
    if flow.shape[0] != N or flow.shape[2] != H or flow.shape[3] != W:
        raise ValueError(f"flow shape {tuple(flow.shape)} incompatible with img {tuple(img.shape)}")

    # Build identity grid in [-1,1] range
    if align_corners:
        xs = torch.linspace(-1, 1, W, device=img.device, dtype=img.dtype)
        ys = torch.linspace(-1, 1, H, device=img.device, dtype=img.dtype)
        gy, gx = torch.meshgrid(ys, xs, indexing='ij')  # (H,W)
    else:
        xs = (torch.arange(W, device=img.device, dtype=img.dtype) + 0.5) / W * 2 - 1
        ys = (torch.arange(H, device=img.device, dtype=img.dtype) + 0.5) / H * 2 - 1
        gy, gx = torch.meshgrid(ys, xs, indexing='ij')

    id_grid = torch.stack([gx, gy], dim=-1).unsqueeze(0).expand(N, -1, -1, -1)  # (N,H,W,2)

    # Convert flow units (pixels → [-1,1]) if needed
    if flow_in_pixels:
        sx = 2.0 / (W - 1) if align_corners else 2.0 / W
        sy = 2.0 / (H - 1) if align_corners else 2.0 / H
        flow_norm = torch.stack([flow[:, 0] * sx, flow[:, 1] * sy], dim=1)
    else:
        flow_norm = flow

    # inverse warping: grid = id - flow
    grid = id_grid - flow_norm.permute(0, 2, 3, 1)  # (N,H,W,2)

    warped = F.grid_sample(img, grid, mode=interp_mode,
                           align_corners=align_corners, padding_mode=padding_mode)

    if img_.dim() == 3:
        warped = warped.squeeze(0)  # (1,C,H,W)
    elif img_.dim() == 2:
        warped = warped.squeeze(0).squeeze(0)  # (1,1,H,W)
    return warped

def bspline_basis(x: torch.Tensor) -> torch.Tensor:
    """
    Compute cubic B-spline basis weights for parameter u.
    u: tensor of shape (...), values in [0,1]
    Returns: tensor of shape (..., 4), weights B0, B1, B2, B3
    """
    x2 = x * x
    x3 = x2 * x
    beta0 = (1 - 3*x + 3*x2 - x3) / 6.0
    beta1 = (4 - 6*x2 + 3*x3) / 6.0
    beta2 = (1 + 3*x + 3*x2 - 3*x3) / 6.0
    beta3 = x3 / 6.0
    return torch.stack([beta0, beta1, beta2, beta3], dim=-1)

def bspline_ffd_flow(control_points: torch.Tensor, H: int, W: int) -> torch.Tensor:
    """
    Given FFD control points, compute the full pixel-wise flow field
    using cubic B-spline interpolation.
    
    Args:
        control_points: Tensor of shape (1, 2, grid_h, grid_w)
        H, W: output height and width
    
    Returns:
        flow: Tensor of shape (1, 2, H, W)
    """
    device = control_points.device
    _, _, grid_h, grid_w = control_points.shape

    # Create pixel grid in control-point coordinate frame
    # Divide the grid into HxW cells, catch the up-left corner of each cell, and then move to the center
    ys = torch.linspace(0, grid_h - 3, steps=H+1, device=device)[:-1] + (grid_h-3)/(H+1)/2
    xs = torch.linspace(0, grid_w - 3, steps=W+1, device=device)[:-1] + (grid_w-3)/(W+1)/2
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing='ij')  # shape (H, W)

    # Local cell index and parameter u,v ∈ [0,1]
    i = torch.floor(grid_x).long()  # min > 0, max < grid_w - 3
    j = torch.floor(grid_y).long()  # min > 0, max < grid_h - 3
    u = grid_x - i  # [0, 1)
    v = grid_y - j  # [0, 1)

    # Compute basis weights
    Bx = bspline_basis(u)  # (H, W, 4)
    By = bspline_basis(v)  # (H, W, 4)

    # Initialize flow field
    flow = torch.zeros(1, 2, H, W, device=device)

    # Accumulate contributions from 4x4 neighborhood
    for dx in range(4):
        for dy in range(4):
            w = (Bx[..., dx] * By[..., dy]).unsqueeze(0).unsqueeze(0)  # (1, 1, H, W)
            cp_x = control_points[0, 0, j + dy, i + dx]               # (H, W)
            cp_y = control_points[0, 1, j + dy, i + dx]               # (H, W)
            flow[0, 0] += w[0, 0] * cp_x
            flow[0, 1] += w[0, 0] * cp_y

    return flow

def interpolate_control_points(flow, fine_grid, H, W, device='cuda'):
    flow_np = flow.squeeze().permute(1,2,0).detach().cpu().numpy()  # (H,W,2)
    Px = flow_np[:,:,0]  # (H,W)
    Py = flow_np[:,:,1]  # (H,W)
    degree = 3
    
    flow_u = np.linspace(0, 1, H+1)[:-1] + 1/H/2
    flow_v = np.linspace(0, 1, W+1)[:-1] + 1/W/2

    spline_x = RectBivariateSpline(flow_u, flow_v, Px, kx=degree, ky=degree, s=0)
    spline_y = RectBivariateSpline(flow_u, flow_v, Py, kx=degree, ky=degree, s=0)

    # fine grid
    nx_fine, ny_fine = fine_grid
    ncp_x_fine = nx_fine + degree         # 23
    ncp_y_fine = ny_fine + degree         # 23

    fine_u = np.linspace(0, 1, ncp_x_fine)
    fine_v = np.linspace(0, 1, ncp_y_fine)

    # Evaluate coarse spline at fine parameter locations
    Ppx = spline_x(fine_u, fine_v)  # (23×23)
    Ppy = spline_y(fine_u, fine_v)  # (23×23)

    init_fine = torch.from_numpy(np.stack((Ppx, Ppy), axis=0)).unsqueeze(0).float().to(device)  # (1,2,20,20)
    return init_fine

#--- Flow-based warping (not B-Spline FFD) ---#
def grid_normalize(pts, H, W):
    x_norm = 2*(pts[:,0] / (W-1)) - 1
    y_norm = 2*(pts[:,1] / (H-1)) - 1
    return torch.stack((x_norm, y_norm), dim=1).view(1, pts.shape[0], 1, 2)

def sample_flow(pts_xy, flow):
    grid = grid_normalize(pts_xy, flow.shape[2], flow.shape[3])  # (1,N,1,2)
    sampled_flow = F.grid_sample(flow, grid, align_corners=True) # (N,2)
    sampled_flow = (
        sampled_flow.squeeze(0)
                    .squeeze(-1)
                    .transpose(0,1)
    )  # (N,2) as (dx, dy)
    return sampled_flow

# ----------------------------
# 1) Boundary mask (for fixing or weakening boundary control points)
# ----------------------------
def make_boundary_mask_like(P: torch.Tensor, clamp_edges=True, edge_weight=0.0):
    """
    P: (B=1, 2, ncp_x, ncp_y)
    If clamp_edges=True, builds a mask that multiplies boundary CPs by edge_weight (default 0.0).
    Interior=1.0, boundary=edge_weight.
    """
    assert P.dim() == 4 and P.shape[1] == 2
    _, _, ncp_x, ncp_y = P.shape
    mask = torch.ones_like(P)

    if clamp_edges:
        # x-boundary
        mask[:, :, 0, :] = edge_weight
        mask[:, :, -1, :] = edge_weight
        # y-boundary
        mask[:, :, :, 0] = edge_weight
        mask[:, :, :, -1] = edge_weight
    return mask

# ----------------------------
# 2) Sampling matrix precomputation (Ax, Ay)
# ----------------------------
def precompute_sampling_mats(H, W, nx, ny, degree=3, device='cuda', dtype=torch.float32, align_corners=False):
    """
    H, W: image resolution
    nx, ny: number of FFD cells (for cubic: ncp_x=nx+3, ncp_y=ny+3)
    returns: Ax (H, ncp_x), Ay (W, ncp_y)  — dense matrices (only 4 non-zeros per row)
    """
    assert degree == 3, "Only cubic (p=3) is currently supported"

    ncp_x = nx + degree
    ncp_y = ny + degree

    # Normalize pixel center coordinates to [0,1]
    # align_corners=False convention: u = (x+0.5)/W, v = (y+0.5)/H
    # (Change this formula if switching to align_corners=True convention)
    if align_corners:
        # When aligning pixel centers to uniform [-1,1] division centers,
        # u = x/(W-1), v = y/(H-1) is the natural choice.
        xs = torch.linspace(0, 1, W, dtype=dtype, device=device)
        ys = torch.linspace(0, 1, H, dtype=dtype, device=device)
    else:
        xs = (torch.arange(W, dtype=dtype, device=device) + 0.5) / W
        ys = (torch.arange(H, dtype=dtype, device=device) + 0.5) / H

    # Map each pixel position to cell coordinates
    sx = xs * nx  # (W,)
    sy = ys * ny  # (H,)

    # i0 = floor(s) - 1  (start index for cubic), clamped to boundary
    j0 = torch.floor(sx).to(torch.int64) - 1
    i0 = torch.floor(sy).to(torch.int64) - 1

    j0 = torch.clamp(j0, 0, ncp_y - 4)   # x-axis matches ncp_y (columns)
    i0 = torch.clamp(i0, 0, ncp_x - 4)   # y-axis matches ncp_x (rows)

    ax = sx - torch.floor(sx)            # (W,)
    ay = sy - torch.floor(sy)            # (H,)

    wx = bspline_basis(ax)                 # (W,4)
    wy = bspline_basis(ay)                 # (H,4)

    # Build dense Ax, Ay (only 4 non-zeros per row)
    Ax = torch.zeros(H, ncp_x, dtype=dtype, device=device)
    Ay = torch.zeros(W, ncp_y, dtype=dtype, device=device)

    # Ax for y-axis (rows): row i fills i0[i]..i0[i]+3 with wy[i,k]
    for r in range(4):
        Ax[torch.arange(H, device=device), i0 + r] += wy[:, r]
    # Ay for x-axis (columns): col j fills j0[j]..j0[j]+3 with wx[j,k]
    for r in range(4):
        Ay[torch.arange(W, device=device), j0 + r] += wx[:, r]

    return Ax, Ay  # (H,ncp_x), (W,ncp_y)

# ----------------------------
# 3) FFD 평가: 제어점 -> 조밀 변위장
# ----------------------------
# def ffd_eval(P: torch.Tensor, Ax: torch.Tensor, Ay: torch.Tensor):
#     """
#     P: (1, 2, ncp_x, ncp_y)  — 제어점 변위(이미 grid_sample 정규화 단위라고 가정: [-1,1] 스케일)
#     Ax: (H, ncp_x), Ay: (W, ncp_y)
#     반환: U: (1, 2, H, W)
#     구현: Ux = Ax @ Px @ Ay^T, Uy 동일 (분리 가능)
#     """
#     assert P.dim() == 4 and P.shape[0] == 1 and P.shape[1] == 2
#     B, C, ncp_x, ncp_y = P.shape
#     H = Ax.shape[0]
#     W = Ay.shape[0]

#     Px = P[:, 0, :, :]        # (1, ncp_x, ncp_y)
#     Py = P[:, 1, :, :]

#     # 채널별로 matmul (batch=1이므로 squeeze/unsqueeze)
#     # (H, ncp_x) @ (ncp_x, ncp_y) -> (H, ncp_y)
#     tmp_x = torch.matmul(Ax, Px.squeeze(0))          # (H, ncp_y)
#     tmp_y = torch.matmul(Ax, Py.squeeze(0))          # (H, ncp_y)

#     # (H, ncp_y) @ (W, ncp_y)^T == (H, ncp_y) @ (ncp_y, W) -> (H, W)
#     Ux = torch.matmul(tmp_x, Ay.transpose(0, 1))     # (H, W)
#     Uy = torch.matmul(tmp_y, Ay.transpose(0, 1))     # (H, W)

#     U = torch.stack([Ux, Uy], dim=0).unsqueeze(0)    # (1,2,H,W)
#     return U
def ffd_eval(P: torch.Tensor, Ax: torch.Tensor, Ay: torch.Tensor):
    """
    P:  (B, 2, ncp_x, ncp_y)  — control-point displacements ([-1,1] units)
    Ax: (H, ncp_x)
    Ay: (W, ncp_y)
    returns: U: (B, 2, H, W)
    """
    if P.dim() != 4 or P.shape[1] != 2:
        raise ValueError(f"P must have shape (B,2,ncp_x,ncp_y), got {tuple(P.shape)}")

    # einsum: H×ncp_x · B×2×ncp_x×ncp_y · W×ncp_y → B×2×H×W
    U = torch.einsum("hi,bcij,wj->bchw", Ax, P, Ay)
    return U

# ----------------------------
# 4) Inverse grid 생성: id - U
# ----------------------------
# def build_inverse_grid(U: torch.Tensor, H: int, W: int, align_corners=False, disp_in_pixels=False):
#     """
#     U: (1,2,H,W) 변위장
#        - disp_in_pixels=False: 이미 [-1,1] 정규화 좌표계 단위의 변위라고 가정
#        - disp_in_pixels=True : 픽셀 단위 변위가 들어오면 내부에서 [-1,1] 단위로 정규화
#     반환: grid: (1,H,W,2)  — grid_sample용 절대좌표
#     """
#     assert U.shape[0] == 1 and U.shape[1] == 2 and U.shape[2] == H and U.shape[3] == W
#     device = U.device
#     dtype = U.dtype

#     # id grid 생성 ([-1,1] 범위)
#     if align_corners:
#         xs = torch.linspace(-1, 1, W, device=device, dtype=dtype)
#         ys = torch.linspace(-1, 1, H, device=device, dtype=dtype)
#         grid_y, grid_x = torch.meshgrid(ys, xs, indexing='ij')  # (H,W)
#     else:
#         # 픽셀 중심 기반으로 [-1,1]에 균등 분포
#         xs = (torch.arange(W, device=device, dtype=dtype) + 0.5) / W * 2 - 1
#         ys = (torch.arange(H, device=device, dtype=dtype) + 0.5) / H * 2 - 1
#         grid_y, grid_x = torch.meshgrid(ys, xs, indexing='ij')

#     id_grid = torch.stack([grid_x, grid_y], dim=-1).unsqueeze(0)  # (1,H,W,2)

#     # U를 [-1,1] 단위로 맞추기 (필요시)
#     if disp_in_pixels:
#         # [-1,1] 범위는 대략 2 픽셀범위가 전체 이미지 크기에 해당 → 스케일
#         # align_corners=False 기준: 한 픽셀 이동 = 2/W (x), 2/H (y)
#         # align_corners=True는 경계 정의가 다르지만 근사적으론 동일 스케일 사용 가능
#         scale_x = 2.0 / W
#         scale_y = 2.0 / H
#         Ux = U[:, 0] * scale_x
#         Uy = U[:, 1] * scale_y
#         U_norm = torch.stack([Ux, Uy], dim=1)  # (1,2,H,W)
#     else:
#         U_norm = U

#     # inverse warping: grid = id - U
#     grid = id_grid - U_norm.permute(0, 2, 3, 1)  # (1,H,W,2)
#     return grid
def build_inverse_grid(
    U: torch.Tensor, H: int, W: int,
    align_corners: bool = False,
    disp_in_pixels: bool = False
):
    """
    U: (B, 2, H, W)  displacement field
       - disp_in_pixels=False: U is already in normalized [-1,1] units
       - disp_in_pixels=True : pixel-unit displacement is converted to [-1,1] internally
    returns: grid: (B, H, W, 2) — absolute coordinates for grid_sample
    """
    if U.dim() != 4 or U.shape[1] != 2 or U.shape[2] != H or U.shape[3] != W:
        raise ValueError(f"U must be (B,2,H,W) with H={H}, W={W}; got {tuple(U.shape)}")

    B = U.shape[0]
    device = U.device
    dtype = U.dtype

    # === Build identity grid in [-1,1] range ===
    if align_corners:
        xs = torch.linspace(-1, 1, W, device=device, dtype=dtype)
        ys = torch.linspace(-1, 1, H, device=device, dtype=dtype)
    else:
        xs = (torch.arange(W, device=device, dtype=dtype) + 0.5) / W * 2 - 1
        ys = (torch.arange(H, device=device, dtype=dtype) + 0.5) / H * 2 - 1

    grid_y, grid_x = torch.meshgrid(ys, xs, indexing='ij')  # (H,W)
    id_grid = torch.stack([grid_x, grid_y], dim=-1)         # (H,W,2)
    id_grid = id_grid.unsqueeze(0).expand(B, -1, -1, -1)    # (B,H,W,2)

    # === Rescale U to [-1,1] units if needed ===
    if disp_in_pixels:
        # align_corners=False scale (standard grid_sample scale):
        #   one pixel shift → x: 2/W, y: 2/H
        # align_corners=True typically uses the same scale
        scale_x = 2.0 / W
        scale_y = 2.0 / H
        Ux = U[:, 0] * scale_x
        Uy = U[:, 1] * scale_y
        U_norm = torch.stack([Ux, Uy], dim=1)  # (B,2,H,W)
    else:
        U_norm = U  # already in [-1,1] units

    # === inverse warping: grid = id - U ===
    grid = id_grid - U_norm.permute(0, 2, 3, 1)  # (B,H,W,2)
    return grid

# ----------------------------
# 5) warp (grid_sample wrapper)
# ----------------------------
def warp(img: torch.Tensor, grid: torch.Tensor, mode='bilinear', align_corners=False, padding_mode='border'):
    """
    img : (N,C,H,W)
    grid: (N,H,W,2)  [-1,1] 좌표
    """
    return F.grid_sample(img, grid, mode=mode, align_corners=align_corners, padding_mode=padding_mode)

def bspline_refine2x(ctrl: torch.Tensor) -> torch.Tensor:
    """
    Exact 2x refinement of a cubic B-spline (open-uniform) control-point grid along each axis.
    Input:
        ctrl: (2, ncp_x, ncp_y)  or  (1, 2, ncp_x, ncp_y)
    Output (same convention):
          - input (2, X, Y)    -> (2, 2X-3, 2Y-3)
          - input (1,2,X,Y)    -> (1, 2, 2X-3, 2Y-3)
    Constraint:
        ncp_x, ncp_y >= 4  (minimum control points for cubic)
    """
    if ctrl.dim() == 3 and ctrl.shape[0] == 2:
        batched = False
        _, X, Y = ctrl.shape
        P = ctrl.unsqueeze(0)  # -> (1,2,X,Y)
    elif ctrl.dim() == 4 and ctrl.shape[0] == 1 and ctrl.shape[1] == 2:
        batched = True
        _, _, X, Y = ctrl.shape
        P = ctrl
    else:
        raise ValueError("ctrl must be (2,ncp_x,ncp_y) or (1,2,ncp_x,ncp_y).")

    if X < 4 or Y < 4:
        raise ValueError("For cubic refinement, each axis must have at least 4 control points.")

    def refine1d_lastdim(T: torch.Tensor) -> torch.Tensor:
        """
        T: (..., N)  ->  (..., 2N-3)
        between  (N-1 points): 0.5*(P_i + P_{i+1})         -> Q[..., 0::2]
        centered (N-2 points): (P_{i-1}+6P_i+P_{i+1})/8   -> Q[..., 1::2]
        """
        N = T.shape[-1]
        if N < 4:
            raise ValueError("Need N>=4 per axis for cubic refinement.")

        # Between adjacent pairs: N-1 points
        between = 0.5 * (T[..., 0:N-1] + T[..., 1:N])                   # (..., N-1)
        # Interior centers: N-2 points
        centered = (T[..., 0:N-2] + 6.0*T[..., 1:N-1] + T[..., 2:N]) / 8.0  # (..., N-2)

        L = 2 * N - 3
        Q = T.new_zeros(T.shape[:-1] + (L,))

        # Correct interleaving:
        # even indices (0,2,4,...) ← between (N-1 entries)
        # odd  indices (1,3,5,...) ← centered (N-2 entries)
        Q[..., 0::2] = between   # length N-1 == ceil(L/2)
        Q[..., 1::2] = centered  # length N-2 == floor(L/2)
        return Q

    # Refine y-axis (last dim) first, then x-axis
    Py  = refine1d_lastdim(P)                      # (1,2,X, 2Y-3)
    PyT = Py.transpose(-2, -1)                     # (1,2, 2Y-3, X)
    PxyT = refine1d_lastdim(PyT)                   # (1,2, 2Y-3, 2X-3)
    Pxy  = PxyT.transpose(-2, -1)                  # (1,2, 2X-3, 2Y-3)

    return Pxy if batched else Pxy.squeeze(0)

def flow_from_ctrl(ctrl, H, W, *, degree=3, align_corners=False, device=None, dtype=None):
    """
    ctrl: (2, ncp_x, ncp_y) or (1, 2, ncp_x, ncp_y)
          (open-uniform cubic FFD control points; displacements assumed in grid_sample [-1,1] units)
    H, W: resolution at which to sample the flow
    return: flow U  (preserves batch dim: (2,H,W) or (1,2,H,W))
    """
    assert degree == 3, "Only cubic is supported here"
    if device is None: device = ctrl.device
    if dtype   is None: dtype   = ctrl.dtype

    # Infer cell count from control points (cubic: ncp = ncell + 3)
    if ctrl.dim() == 3 and ctrl.shape[0] == 2:
        ncp_x, ncp_y = ctrl.shape[1], ctrl.shape[2]
        nx, ny = ncp_x - degree, ncp_y - degree
    elif ctrl.dim() == 4 and ctrl.shape[0] == 1 and ctrl.shape[1] == 2:
        ncp_x, ncp_y = ctrl.shape[2], ctrl.shape[3]
        nx, ny = ncp_x - degree, ncp_y - degree
    else:
        raise ValueError("ctrl must be (2,ncp_x,ncp_y) or (1,2,ncp_x,ncp_y)")

    # Precompute sampling matrices for resolution H×W
    Ax, Ay = precompute_sampling_mats(H, W, nx, ny, degree=degree,
                                      device=device, dtype=dtype, align_corners=align_corners)
    # Control points → dense flow
    U = ffd_eval(ctrl, Ax, Ay)   # (2,H,W) or (1,2,H,W)
    return U


def grid_barrier_energy(flow: torch.Tensor) -> torch.Tensor:
    # Compute the barrier energy to prevent flips in the control grid.
    du = flow[0, 0]  # x displacement
    dv = flow[0, 1]  # y displacement
    du_dx = du[:,1:] - du[:,:-1]
    dv_dy = dv[1:,:] - dv[:-1,:]
    du_dy = du[1:,:] - du[:-1,:]
    dv_dx = dv[:,1:] - dv[:,:-1]
    # J(F) = J(I+dF) = J(I) + J(dF) = I + (u_x, u_y; v_x, v_y)
    # = (1 + du_dx, du_dy; dv_dx, 1 + dv_dy)
    J11 = 1 + du_dx
    J22 = 1 + dv_dy
    J12 = du_dy
    J21 = dv_dx
    J11_cell = J11[:-1,:]
    J22_cell = J22[:,:-1]
    J12_cell = J12[:,:-1]
    J21_cell = J21[:-1,:]
    detJ = J11_cell * J22_cell - J12_cell * J21_cell
    eps = 0#1e-3
    E_barr = torch.clamp(eps - detJ, min=0.0)**2
    E_barr = E_barr.mean()
    return E_barr


# ===== Conv helper: apply the same kernel per channel (depthwise) =====
def _depthwise_conv2d(x, weight_2d: torch.Tensor, padding=0):
    """
    x: (B, 2, H, W)
    weight_2d: (kH, kW)  — same kernel applied to both channels (groups=2)
    """
    B, C, H, W = x.shape
    w = weight_2d.to(dtype=x.dtype, device=x.device).expand(C, 1, *weight_2d.shape)  # (2,1,kH,kW)
    return F.conv2d(x, w, bias=None, stride=1, padding=padding, groups=C)

# ===== 1st-order (gradient) regularizer: membrane energy =====
def reg_membrane(P: torch.Tensor, weight: float = 1.0):
    """
    ∑(||Px||^2 + ||Py||^2)
    P: (B,2,ncp_x,ncp_y)
    """
    # Central-difference (1st-order) kernels
    kx = torch.tensor([[0., 0., 0.],
                       [-0.5, 0., 0.5],
                       [0., 0., 0.]])
    ky = torch.tensor([[0., -0.5, 0.],
                       [0.,   0.,  0.],
                       [0.,  0.5, 0.]])

    # Replicate-pad edges for smooth boundary handling
    Pp = F.pad(P, (1,1,1,1), mode='replicate')
    Px = _depthwise_conv2d(Pp, kx, padding=0)
    Py = _depthwise_conv2d(Pp, ky, padding=0)

    loss = (Px.square() + Py.square()).mean()
    return weight * loss

# ===== 2nd-order (curvature) regularizer: bending energy (Thin-Plate-Spline) =====
def reg_bending(P: torch.Tensor, weight: float = 1.0):
    """
    ∑( ||P_xx||^2 + 2||P_xy||^2 + ||P_yy||^2 )
    P: (B,2,ncp_x,ncp_y)
    """
    # 2nd-order central-difference kernels
    kxx = torch.tensor([[0.,  0., 0.],
                        [1., -2., 1.],
                        [0.,  0., 0.]])
    kyy = torch.tensor([[0., 1., 0.],
                        [0.,-2., 0.],
                        [0., 1., 0.]])
    # 1st-order kernels (mixed partial via sequential convolution)
    kx = torch.tensor([[0., 0., 0.],
                       [-0.5, 0., 0.5],
                       [0., 0., 0.]])
    ky = torch.tensor([[0., -0.5, 0.],
                       [0.,   0.,  0.],
                       [0.,  0.5, 0.]])

    Pp = F.pad(P, (1,1,1,1), mode='replicate')

    Pxx = _depthwise_conv2d(Pp, kxx, padding=0)
    Pyy = _depthwise_conv2d(Pp, kyy, padding=0)
    # Pxy = d/dy(d/dx(P))
    Px  = _depthwise_conv2d(Pp, kx, padding=0)
    Px  = F.pad(Px, (1,1,1,1), mode='replicate')
    Pxy = _depthwise_conv2d(Px, ky, padding=0)

    loss = (Pxx.square() + 2.0 * Pxy.square() + Pyy.square()).mean()
    return weight * loss

# ===== Fold prevention: negative Jacobian penalty (image coordinate system) =====
def reg_jacobian_neg(U: torch.Tensor, weight: float = 1.0, align_corners: bool = False):
    """
    Jacobian det(∇φ) of the deformation φ(x)=x+u(x) in grid_sample normalized [-1,1] coords.
    Only negative (folding) regions are penalized via ReLU.
    U: (B,2,H,W)  — assumed already in [-1,1] units (i.e., disp_in_pixels=False)
    """
    B, C, H, W = U.shape
    assert C == 2
    # Central differences (derivatives in normalized coordinates)
    def grad_xy(t):
        tp = F.pad(t, (1,1,1,1), mode='replicate')
        # d/dx: horizontal (W) direction, d/dy: vertical (H) direction
        dx_k = torch.tensor([[0., 0., 0.],
                             [-0.5, 0., 0.5],
                             [0., 0., 0.]], device=t.device, dtype=t.dtype)
        dy_k = torch.tensor([[0., -0.5, 0.],
                             [0.,   0.,  0.],
                             [0.,  0.5, 0.]], device=t.device, dtype=t.dtype)
        tx = _depthwise_conv2d(tp, dx_k, padding=0)
        ty = _depthwise_conv2d(tp, dy_k, padding=0)
        return tx, ty

    Ux, Uy = U[:,0:1], U[:,1:2]              # (B,1,H,W) each
    dux_dx, dux_dy = grad_xy(Ux)
    duy_dx, duy_dy = grad_xy(Uy)

    # ∇φ = I + ∇u  (normalized coords; align_corners=False convention)
    phi_xx = 1.0 + dux_dx   # ∂φ_x/∂x
    phi_xy =       dux_dy   # ∂φ_x/∂y
    phi_yx =       duy_dx   # ∂φ_y/∂x
    phi_yy = 1.0 + duy_dy   # ∂φ_y/∂y

    detJ = phi_xx * phi_yy - phi_xy * phi_yx
    # Penalize only negative values (suppress folds only). Add small margin near 0 if needed.
    loss = F.relu(-detJ).mean()
    return weight * loss