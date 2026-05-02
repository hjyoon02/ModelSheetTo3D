import torch
import nvdiffrast.torch as dr

from utils.math_util import transform_pos

def render(glctx, mtx, pos, pos_idx, uv, uv_idx, tex, resolution, bg_color=None):
    pos_clip = transform_pos(mtx, pos)
    rast_out, rast_out_db = dr.rasterize(glctx, pos_clip, pos_idx, resolution=[resolution, resolution])

    texc, _ = dr.interpolate(uv[None, ...], rast_out, uv_idx)
    color = dr.texture(tex[None, ...], texc, filter_mode='linear')

    if bg_color is not None: # Set background color
        background = torch.ones_like(color) 
        background *= torch.tensor(bg_color, dtype=color.dtype, device=color.device) # (1, H, W, 3)
        alpha = torch.clamp(rast_out[..., -1:], 0, 1) 
        color = color * alpha + background * (1 - alpha)
    else: # Background is black
        color = color * torch.clamp(rast_out[..., -1:], 0, 1) # Mask out background.
    return rast_out, color

def render_mask(glctx, mtx, pos, pos_idx, resolution):
    pos_clip = transform_pos(mtx, pos)
    rast, _ = dr.rasterize(glctx, pos_clip, pos_idx, resolution=[resolution, resolution])

    v_cols = torch.ones_like(pos)
    color, _ = dr.interpolate(v_cols[None, ...], rast, pos_idx)
    result = dr.antialias(color, rast, pos_clip, pos_idx, pos_gradient_boost=1.0)
    return rast, result

def render_mask_gray(glctx, mtx, pos, pos_idx, resolution):
    pos_clip = transform_pos(mtx, pos)
    rast, _ = dr.rasterize(glctx, pos_clip, pos_idx, resolution=[resolution, resolution])
    v_cols = torch.ones((1, len(pos), 1), dtype=torch.float32, device=pos.device)  # (1,F,1)
    color, _ = dr.interpolate(v_cols, rast, pos_idx)
    result = dr.antialias(color, rast, pos_clip, pos_idx, pos_gradient_boost=1.0)
    return rast, result

def render_cartoon(glctx, mtx, pos, normal, pos_idx, uv, uv_idx, tex, resolution, view_vector, delta = 0.9):
    pos_clip = transform_pos(mtx, pos)
    rast, _ = dr.rasterize(glctx, pos_clip, pos_idx, resolution=[resolution, resolution])

    # Base color (textured)
    if uv is not None and uv_idx is not None:
        texc, _ = dr.interpolate(uv[None, ...], rast, uv_idx)
        color = dr.texture(tex[None, ...], texc, filter_mode='linear')
        color = color * torch.clamp(rast[..., -1:], 0, 1) # Mask out background.
    # If no texture, use simple shading with a light at camera
    else:
        normal_color = dr.interpolate(normal, rast, pos_idx)[0]
        normal_color = dr.antialias(normal_color, rast, pos_clip, pos_idx, pos_gradient_boost=1.0)
        gray = torch.sum(normal_color * (- view_vector), axis=3)
        color = torch.stack([gray, gray, gray], dim=3) # (1, H, W, 3)

    # Sketch contour
    normal_color = dr.interpolate(normal, rast, pos_idx)[0]
    normal_color = dr.antialias(normal_color, rast, pos_clip, pos_idx, pos_gradient_boost=1.0)
    contour = torch.sum(normal_color * (- view_vector), axis=3)
    contour = torch.clamp(torch.clamp(contour, max=delta) / delta, min=0)
    contour = torch.pow(contour, 1/2.2) # Squared to enhance edges
    contour = contour.unsqueeze(-1) # (1, H, W, 1)

    # Alpha blending using inv_contour as alpha
    alpha = 1 - contour # (1, H, W, 3)
    black = torch.zeros_like(color) # (1, H, W, 3)
    cartoon = alpha * black + (1 - alpha) * color

    # Set background to white
    background = torch.ones_like(cartoon) # (1, H, W, 3)
    alpha = torch.clamp(rast[..., -1:], 0, 1) 
    cartoon = cartoon * alpha + background * (1 - alpha)

    return rast, cartoon

def render_depth(glctx, mtx, pos, pos_idx, resolution):
    pos_clip = transform_pos(mtx, pos)
    rast_out, _ = dr.rasterize(glctx, pos_clip, pos_idx, resolution=[resolution, resolution])

    # Extract NDC depth and inverse w
    z_ndc = pos_clip[0, :, 2] / pos_clip[0, :, 3]  # Perspective depth
    inv_w = 1.0 / pos_clip[0, :, 3]  # Inverse w for perspective correction

    # pre-divide
    attr = torch.stack([z_ndc * inv_w, inv_w], dim=1)  # (V, 2)
    attr_interp, _ = dr.interpolate(attr[None, ...], rast_out, pos_idx)

    # post-divide
    a = attr_interp[0, ..., 0, None]  # = Σ b_i (z_i/w_i) / Σ b_i (1/w_i)
    b = attr_interp[0, ..., 1, None]  # = Σ b_i (1/w_i)
    alpha = torch.clamp(rast_out[..., -1:], 0.0, 1.0)  # shape (H,W,1)

    # 6) Divide only where α>0 (triangle region); fill background with bg_depth
    bg_depth=1.0
    z_ndc_interp = torch.where(
        alpha > 0,
        a / (b + 1e-8),               # eps prevents 0/0
        torch.ones_like(a) * bg_depth # background placed far away
    )

    # depth map
    depth01 = (z_ndc_interp * 0.5 + 0.5).clamp(0.0, 1.0)  # [H,W]
    depth_rgb = depth01.repeat(1, 1, 1, 3)
    color = depth_rgb * alpha  # [1, H, W, 3]

    return rast_out, color

def render_face_color(glctx, mtx, pos, pos_idx, face_colors, resolution, bg_color=None):
    verts = pos[pos_idx].view(-1, 3)  # (F, 3, 3) -> (3*F, 3)
    faces = torch.arange(len(pos_idx) * 3, dtype=torch.int32, device=pos.device).view(-1, 3)  # (F, 3)
    vcols = face_colors.repeat_interleave(3, dim=0)  # (3*F, 3)

    v_clip = transform_pos(mtx, verts)
    rast, _ = dr.rasterize(glctx, v_clip, faces, resolution=[resolution, resolution])

    color, _ = dr.interpolate(vcols[None, ...], rast, faces)
    color = dr.antialias(color, rast, v_clip, faces, pos_gradient_boost=1.0)

    if bg_color is not None: # Set background color
        background = torch.ones_like(color)
        background *= torch.tensor(bg_color, dtype=color.dtype, device=color.device) # (1, H, W, 3)
        alpha = torch.clamp(rast[..., -1:], 0, 1)
        result = color * alpha + background * (1 - alpha)
    else: # Background is black
        result = color * torch.clamp(rast[..., -1:], 0, 1) # Mask out background.
    return rast, result

def render_vertex_color(glctx, mtx, pos, pos_idx, vcols_soft, palette, resolution, bg_color=None):
    """
    Render vertex colors using a palette-based soft assignment.

    Args:
        glctx: nvdiffrast context
        mtx: (4, 4) view-projection matrix
        pos: (V, 3) vertex positions
        pos_idx: (F, 3) face indices
        vcols_soft: (V, K) soft color assignments (probabilities)
        palette: (K, 3) palette colors, RGB in [0, 1] (numpy array or tensor)
        resolution: output resolution
        bg_color: background color [R, G, B] or None

    Returns:
        rast: rasterization output
        color: rendered image (1, H, W, 3)
    """
    # Convert palette to tensor if needed
    if not isinstance(palette, torch.Tensor):
        palette_tensor = torch.tensor(palette, dtype=torch.float32, device=pos.device)
    else:
        palette_tensor = palette.to(pos.device)

    # vcols_soft (V, K) × palette (K, 3) -> vertex RGB colors (V, 3)
    # Soft assignment: weighted sum of palette colors
    vertex_rgb = torch.matmul(torch.softmax(vcols_soft, dim=1), palette_tensor)  # (V, 3)

    # Rasterization
    pos_clip = transform_pos(mtx, pos)
    rast, _ = dr.rasterize(glctx, pos_clip, pos_idx, resolution=[resolution, resolution])

    # Interpolate vertex colors
    color, _ = dr.interpolate(vertex_rgb[None, ...], rast, pos_idx)
    color = dr.antialias(color, rast, pos_clip, pos_idx, pos_gradient_boost=1.0)

    # Background handling
    if bg_color is not None:
        background = torch.ones_like(color)
        background *= torch.tensor(bg_color, dtype=color.dtype, device=color.device)
        alpha = torch.clamp(rast[..., -1:], 0, 1)
        result = color * alpha + background * (1 - alpha)
    else:
        result = color * torch.clamp(rast[..., -1:], 0, 1)

    return rast, result




def get_visible_mask_and_proj(vp_mtx, verts, faces, res, glctx=None):
    """
    vp_mtx    : (4,4)   View·Proj (orthographic or perspective)
    verts     : (N,3)   world-space vertices
    faces     : (F,3)   triangle indices
    res       : H = W  output resolution (pixels)
    -> returns
      vis_mask   : (N,) bool tensor, True if visible in this view
      proj_coords: (N,2) float tensor, (u,v) pixel coordinates
    """
    if glctx is None:
        glctx = dr.RasterizeCudaContet()
    pos_clip = transform_pos(vp_mtx, verts)

    H = W = res

    ndc = pos_clip.squeeze(0)[:, :3] / pos_clip.squeeze(0)[:, 3:4]                  # (N,3)

    # Calculate screen coordinates
    proj_coords = ndc[:, :2]

    # Visible triangles
    rast, _ = dr.rasterize(glctx, pos_clip, faces, resolution=(H, W))
    tri_id = (rast[0, ..., 3] - 1).long()                  # (H, W)

    # Visible vertices
    vidx = faces[tri_id]                              # (H, W, 3)
    unique_idx = torch.unique(vidx.reshape(-1).long())
    vis_mask = torch.zeros(verts.shape[0], dtype=torch.bool, device=verts.device)
    vis_mask[unique_idx] = True

    return vis_mask, proj_coords
