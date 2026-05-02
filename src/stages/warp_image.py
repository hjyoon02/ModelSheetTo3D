import logging
from pathlib import Path
from typing import Dict, Any
import numpy as np
from PIL import Image
import cv2
import shutil

import torch
import torch.nn.functional as F
import torch.nn as nn

from scipy.interpolate import RectBivariateSpline
from matplotlib.colors import rgb_to_hsv
import nvdiffrast.torch as dr
import trimesh

from config import dtype, device
from modules.view import View
from utils.log_util import make_logger

from utils.warp_util import warp_image_with_flow
from utils.warp_util import make_boundary_mask_like, precompute_sampling_mats, ffd_eval, build_inverse_grid, warp
from utils.warp_util import flow_from_ctrl
from utils.warp_util import reg_membrane, reg_bending, reg_jacobian_neg

from utils.io_util import read_image_rgb, load_mesh, write_face_color_ply
from utils.img_util import blend_by_alpha
from utils.log_util import visualize_img_difference
from utils.math_util import transform_pos
from utils.render_util import render_mask_gray

def integrate_face_colors(vertices_t, faces_t, views, palette_t, glctx):
    num_faces  = faces_t.shape[0]
    num_labels = palette_t.shape[0]
    
    # Initialize graph-cut data term
    D_torch = torch.zeros((num_faces, num_labels), dtype=dtype, device=device)
    RGB = torch.zeros((num_faces, 3), dtype=dtype, device=device)
    view_counts = torch.zeros((num_faces,), dtype=torch.int32, device=device)
    H, W = views[0].H, views[0].W
    for view in views:
        img = view.warp(view.color, view.flow).permute(1,2,0)  # [H,W,3]
        mask = view.warp(view.mask, view.flow) > 0.5  # [H,W]

        # (a) rasterization: [1,H,W,4] →_[0]→[H,W,4]
        pos_clip = transform_pos(view.vp_mtx, vertices_t)               # (V,4) in clip space
        rast, _   = dr.rasterize(glctx, pos_clip, faces_t, resolution=[W, H])
        rast      = rast.squeeze(0)                            # [H,W,4]

        # (b) face ID, barycentric coords
        tri_ids  = (rast[..., 3] - 1).long()                    # [H,W], -1 = background
        valid    = tri_ids >= 0
        valid = valid & mask #& ~line
        valid_faces = torch.zeros((num_faces,), dtype=torch.bool, device=device)
        valid_faces.index_fill_(0, tri_ids[valid].unique(), 1)

        # (d) Accumulate pixel color sum and count per face
        tri_flat   = tri_ids[valid]                              # [N_valid]
        cols_flat  = img[valid]                                # [N_valid,3]
        sum_rgb    = torch.zeros((num_faces,3), dtype=dtype, device=device)
        cnt_pixels = torch.zeros((num_faces,),   dtype=dtype, device=device)

        sum_rgb    = sum_rgb.index_add_(0, tri_flat, cols_flat)
        cnt_pixels = cnt_pixels.index_add_(0, tri_flat,
                        torch.ones_like(tri_flat, dtype=dtype, device=device))

        # (e) Per-face mean color (clamp to avoid zero-division)
        cnt = cnt_pixels.unsqueeze(-1).clamp(min=1e-6)           # [F,1]
        mean_rgb = sum_rgb / cnt                                 # [F,3]

        # (f) Accumulate squared distance between mean color and each palette color
        diff      = mean_rgb.unsqueeze(1) - palette_t.unsqueeze(0)            # [F,L,3]
        D_torch_ = diff.norm(dim=-1) # [F,L]
        D_torch_[~valid_faces] = 0.0
        D_torch  += D_torch_                               # [F,L]
        RGB[valid_faces] += mean_rgb[valid_faces]  # [F, 3]
        view_counts += valid_faces.to(torch.int32)              # Accumulate view count per face

    face_mask = view_counts > 0
    D_torch[view_counts >= 1] /= view_counts[view_counts >= 1].unsqueeze(1)  # [F,L] normalize
    RGB[view_counts >= 1] /= view_counts[view_counts >= 1].unsqueeze(1)

    return RGB, face_mask


def run_warp_image(
        path_dict: Dict[str, Path],
        params: Dict[str, Any],
        seed: int | None = None,
        log_level: int = logging.INFO,
) -> bool:
    # Params
    res = params.get('res', 1024)
    n_iter = params.get('n_iter', 500)
    lr = params.get('lr', 1e-4)
    
    # Log setup
    log_dir = path_dict['log_dir'] / "img_warp"
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = make_logger(log_dir / "log.txt", level=log_level)
    logger.info(f"Stage: Warp image")

    path_dict['flow_dir'].mkdir(parents=True, exist_ok=True)
    
    # Load views
    view_angles = np.loadtxt(path_dict['view_txt'].as_posix())
    src_np_list, tgt_np_list = [], []
    src_hsv_list, tgt_hsv_list = [], []
    src_mask_list, tgt_mask_list = [], []
    src_grad_list, tgt_grad_list = [], []
    src_render_list, tgt_render_list = [], []

    views = []
    tgt_img_list = []
    tgt_mask_list = []
    for i, ang in enumerate(view_angles):
        view = View(angle=ang,
                    img_path   = path_dict['resized_img_dir'] / f'{i:03d}.png',
                    line_path  = None,
                    color_path = path_dict['resized_color_dir'] / f'{i:03d}.png',
                    palette_path = path_dict["palette_dir"] / "palette.npy",
                    flow_path  = None,
                    cam_param_path = path_dict["cam_param_dir"] / f"{i:03d}.txt",
                    res=res,
                    device=device)

        views.append(view)

        # src_path = path_dict['color_dir'] / f'{i:03d}_color.png'
        src_path = path_dict['resized_color_dir'] / f'{i:03d}.png'
        tgt_path = path_dict['rendering_dir'] / f'{i:03d}.png'
        log_dir_i = log_dir / f'{i:03d}'
        log_dir_i.mkdir(parents=True, exist_ok=True)

        # Move src and tgt images to log directory
        shutil.copy2(src_path, log_dir_i / "src.png")
        shutil.copy2(tgt_path, log_dir_i / "tgt.png")

        # Load images
        src_img = np.array(Image.open(src_path), dtype=np.float32) / 255.0
        tgt_img = np.array(Image.open(tgt_path), dtype=np.float32) / 255.0
        H, W = src_img.shape[:2]
        src_np_list.append(src_img)
        tgt_np_list.append(tgt_img)
        src_mask_list.append(src_img[:,:,3])
        tgt_mask_list.append(tgt_img[:,:,3])
        visualize_img_difference(src_img, tgt_img, log_dir_i / "img_diff_init.png")

        # Gradient images pre-computation
        def rgba_to_grad(img):
            color_grad = (cv2.Laplacian(img[:,:,:3], cv2.CV_32F)).mean(axis=2)
            mask_grad = (cv2.Laplacian(img[:,:,3], cv2.CV_32F))
            grad = np.clip(np.maximum(color_grad, mask_grad), 0.0, 1.0)
            grad = cv2.GaussianBlur(grad, (15,15), 0)
            return grad
        src_hsv = blend_by_alpha(rgb_to_hsv(src_img[:,:,:3]), np.ones((H,W,3), dtype=np.float32), 
                                 src_img[:,:,3:])
        src_grad = rgba_to_grad(src_img)

        tgt_hsv = blend_by_alpha(rgb_to_hsv(tgt_img[:,:,:3]), np.ones((H,W,3), dtype=np.float32), 
                                 tgt_img[:,:,3:])
        tgt_grad = rgba_to_grad(tgt_img)
        Image.fromarray((src_grad * 255).astype(np.uint8)).save((log_dir_i / f"src_grad.png").as_posix())
        Image.fromarray((tgt_grad * 255).astype(np.uint8)).save((log_dir_i / f"tgt_grad.png").as_posix())

        src_hsv_list.append(np.concatenate([src_hsv, src_img[:,:,3:]], axis=2))
        src_grad_list.append(src_grad)
        tgt_hsv_list.append(np.concatenate([tgt_hsv, tgt_img[:,:,3:]], axis=2))
        tgt_grad_list.append(tgt_grad)

        # Rendered images
        src_render_img = np.array(Image.open(path_dict['rendering_dir'] / f'{i:03d}.png'), 
                                  dtype=np.float32) / 255.0
        tgt_render_img = np.array(Image.open(path_dict['rendering_dir'] / f'{i:03d}.png'), 
                                  dtype=np.float32) / 255.0
        src_render_list.append(src_render_img)
        tgt_render_list.append(tgt_render_img)

    # To tensor
    src_img_t = torch.from_numpy(np.stack(src_hsv_list, axis=0)
                                 ).to(dtype=torch.float32, device=device).permute(0, 3, 1, 2)  # (V, C, H, W)
    tgt_img_t = torch.from_numpy(np.stack(tgt_hsv_list, axis=0)
                                 ).to(dtype=torch.float32, device=device).permute(0, 3, 1, 2)  # (V, C, H, W)
    # src_mask_t = torch.stack([v.mask for v in views], dim=0).unsqueeze(1)  # (V, 1, H, W)
    src_mask_t = torch.from_numpy(np.stack(src_mask_list, axis=0)
                                 ).to(dtype=torch.float32, device=device).unsqueeze(1)  # (V, 1, H, W)
    tgt_mask_t = torch.from_numpy(np.stack(tgt_mask_list, axis=0)
                                 ).to(dtype=torch.float32, device=device).unsqueeze(1)  # (V, 1, H, W)
    src_grad_t = torch.from_numpy(np.stack(src_grad_list, axis=0)
                                 ).to(dtype=torch.float32, device=device).unsqueeze(1)  # (V, 1, H, W)
    tgt_grad_t = torch.from_numpy(np.stack(tgt_grad_list, axis=0)
                                 ).to(dtype=torch.float32, device=device).unsqueeze(1)  # (V, 1, H, W)
    src_render_t = torch.from_numpy(np.stack(src_render_list, axis=0)
                                 ).to(dtype=torch.float32, device=device).permute(0, 3, 1, 2)  # (V, 3, H, W)
    tgt_render_t = torch.from_numpy(np.stack(tgt_render_list, axis=0)
                                 ).to(dtype=torch.float32, device=device).permute(0, 3, 1, 2)  # (V, 3, H, W)

    # Load mesh
    mesh_path = path_dict['deformed_subdiv_mesh_path'] if path_dict['deformed_subdiv_mesh_path'].exists() \
                else path_dict['deformed_mesh_path']
    verts_np, faces_np, uv, fuv, has_texture, tex = load_mesh(mesh_path)
    verts = torch.tensor(verts_np, dtype=torch.float32, device=device, requires_grad=False)  # (V,3)
    faces = torch.tensor(faces_np, dtype=torch.int32, device=device)                       # (F,3)
    F_cnt = faces.shape[0]

    #======================================================
    # Warping
    #======================================================
    # Warping setting
    n_iter = n_iter
    lr = lr
    nx = ny = 32
    grid = (nx, ny)
    V, C, H, W = src_img_t.shape

    # FFD control grid initialization
    P = torch.zeros(V,2,nx+3,ny+3, device=device, requires_grad=True)
    P = nn.Parameter(P)
    boundary_mask = make_boundary_mask_like(P, clamp_edges=True)

    # Precomputation for warping
    Ax, Ay = precompute_sampling_mats(H, W, nx, ny, degree=3, device=device)

    # Points on surface
    bary = torch.tensor([1.0, 1.0, 1.0], device=device) / 3.0  # (3,)
    bary = bary.unsqueeze(0).unsqueeze(0).expand(F_cnt, -1, -1)     # (F, 1, 3)
    face_verts = verts[faces]                         # (F, 3, 3)
    pts = torch.matmul(bary, face_verts)              # (F, 1, 3)
    pts = pts.view(-1, 3)                             # (F, 3)

    ## Preparing for consistency loss
    glctx = dr.RasterizeCudaContext()
    # NDC coords and faces visibility for all view
    ndc_list, vis_list, mask_render_list = [], [], []
    for view in views:
        # NDC coordinates
        clip = transform_pos(view.vp_mtx, pts).squeeze(0)    # (P,4)
        ndc  = clip[:, :2] / clip[:, 3:4]                  # (P,2)
        ndc_list.append(ndc)
        # Face visibilities
        vis_list.append(
            view.visible_faces(verts, faces, res=res, glctx=glctx).to(torch.bool)
        )
        # Mask rendering
        _, col = render_mask_gray(glctx, view.vp_mtx, verts, faces, res)  # (1,H,W,1)
        m = col.permute(0,3,1,2)     # (1,1,H,W)
        mask_render_list.append(m)

    ndc_all = torch.stack(ndc_list, dim=0)   # (N, P, 2)
    vis_all = torch.stack(vis_list, dim=0).float()  # (N,  P)
    mask_render_all = torch.cat(mask_render_list, dim=0).to(device)  # → (V,1,H,W)
    
    label_dt_all = torch.stack(
        [v.warp(v.label_dt.permute(2,0,1), v.flow) for v in views],
        dim=0
    ) # (V, L, H, W)

    # 3) Extend palette: prepend background color [0,0,0] at index 0
    palette = views[0].palette  # (L, 3)
    palette_extended = torch.cat([
        torch.zeros((1,3), device=device),  # background
        views[0].palette                   # (L, 3)
    ], dim=0)                               # (L+1, 3)

    # Optimizer
    optimizer = torch.optim.Adam([P], lr=lr)
    scaler = torch.amp.GradScaler('cuda', enabled=True)
    w_bend, w_jac = 1e-3, 0.0
    
    # Main optimization loop
    for it in range(n_iter * 2):
        optimizer.zero_grad()

        with torch.amp.autocast('cuda',enabled=True):
            P_used = P * boundary_mask if 'boundary_mask' in locals() else P
            U = ffd_eval(P_used, Ax, Ay)                      # (B, 2, H, W)
            grid = build_inverse_grid(U, H, W)                # (B,H,W,2), [-1,1]

            #--- Image loss
            warped = warp(src_img_t, grid, mode='bilinear')
            img_loss = F.mse_loss(warped, tgt_img_t)

            #--- Gradient loss
            warped_grad = warp(src_grad_t, grid, mode='bilinear')
            grad_loss = F.huber_loss(warped_grad, tgt_grad_t)

            #--- Consistency loss
            if it < n_iter:     # View-wise 
                consis_loss = torch.tensor(0.0, device=device)
            else:               # Integrated
                grid_pts = ndc_all.unsqueeze(2)     # (N, P, 1, 2)
                disp = F.grid_sample(
                    U,
                    grid_pts,
                    mode='bilinear',
                    align_corners=False
                )
                disp = disp.permute(0, 2, 3, 1)           # -> (N, P, 1, 2)
                pts_w = grid_pts - disp                  # -> (N, P, 1, 2)

                # Sample all
                out = F.grid_sample(
                    label_dt_all,  # (N, L, H, W)
                    pts_w,         # (N, P, 1, 2)
                    mode='bilinear',
                    padding_mode='border',
                    align_corners=True
                )                                        # -> (N, L, P, 1)

                dt_all = out.squeeze(-1)                 # -> (N, L, P)

                # DT and visibility of the next views (for batch computation)
                dt_next   = dt_all.roll(-1, dims=0)      # (N, L, P)
                vis_next  = vis_all.roll(-1, dims=0)     # (N, P)

                # Common face visibility masks
                common    = (vis_all * vis_next)         # (N, P)
                common    = common.unsqueeze(1)          # (N, 1, P) prepare broadcasting

                # --- 6) Per-channel per-point squared error & mean ---
                # sq       = (dt_all - dt_next).pow(2)     # (N, L, P)
                sq       = (dt_all - dt_next).abs()     # (N, L, P)
                # sq       = ((dt_all - dt_next) * dt_all * dt_next).abs()     # (N, L, P)
                numer    = (sq * common).sum(dim=2)  # (N, L)  sum over P
                den      = common.sum(dim=2).clamp(min=1)  # (N, 1) sum over P
                loss_pair= numer / den             # (N, L) per-pair loss
                consis_loss  = loss_pair.mean()       # scalar, average over N and L

            #--- Regularization
            w_mem = 1
            w_bend = 1
            w_jac = 1
            reg_loss = reg_membrane(P, w_mem) + \
                        reg_bending(P, w_bend) + \
                        reg_jacobian_neg(U, w_jac)

            #--- Final loss
            if it < n_iter:
                # loss  = img_loss + grad_loss + 10 * reg_loss
                loss  = img_loss + 10 * reg_loss
            else:
                # loss  = img_loss + grad_loss + consis_loss * 0.1 + reg_loss
                loss  = img_loss + consis_loss * 0.1 + reg_loss

        scaler.scale(loss).backward()
        torch.nn.utils.clip_grad_norm_([P], max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()

        if it % 20 == 0:
            logger.debug(f"Iter {it:4d} | img loss: {img_loss.item():.4f}" \
                    + f" | grad loss: {grad_loss.item():.4f}" \
                    + f" | consis loss: {consis_loss.item():.4f}" \
                  + f" | reg_loss: {reg_loss.item():.4f}" \
                #   + f" | membrane: {E_memb.item():.4f} | bending: {E_bend.item():.4f} | barrier: {E_barr.item():.4f}"
                )
            
        if it == 0 or it == n_iter - 1 or it == n_iter * 2 - 1:
            if it == 0:
                dt_all = F.grid_sample(
                    label_dt_all,  # (N, L, H, W)
                    ndc_all.unsqueeze(2),         # (N, P, 1, 2)
                    mode='bilinear',
                    padding_mode='border',
                    align_corners=True
                ).squeeze(-1)

            # Update view flow
            for i in range(len(view_angles)):
                views[i].flow = U[i]
            face_colors, _ = integrate_face_colors(verts, faces, views, palette, glctx)
            # Write colored mesh
            mesh = trimesh.Trimesh(vertices=verts_np, faces=faces_np,
                    face_colors=face_colors.detach().cpu().numpy())
            mesh.export(log_dir / f'colored_mesh_iter{it:04d}.ply')

    # Calculate full flow
    P_used = P * boundary_mask if 'boundary_mask' in locals() else P
    U = ffd_eval(P_used, Ax, Ay)
    grid = build_inverse_grid(U, H, W)                # (1,H,W,2), [-1,1]
    warped = warp(src_img_t, grid, mode='bilinear') 
    flow = U

    #======================================================
    # Log
    #======================================================
    # Import checker image for warpping field visualization
    from config import DATA_ROOT
    test_img_path = str(DATA_ROOT / 'test/checker.png')
    test_img = read_image_rgb(test_img_path, resize=(src_img.shape[1], src_img.shape[0]))
    test_img_t = torch.from_numpy(test_img).permute(2,0,1).float().to(device)  # (3, H, W)

    for i, view in enumerate(views):
        log_dir_i = log_dir / f'{i:03d}'

        # Log
        rgba = torch.cat([view.color, view.mask.unsqueeze(0)], dim=0)
        warped_img_t = warp_image_with_flow(rgba, flow[i])
        warped_np = warped_img_t.clamp(0,1).permute(1,2,0).detach().cpu().numpy()
        visualize_img_difference(warped_np, tgt_np_list[i],
                                log_dir_i / "img_diff_viewwise.png")
        warped_img = Image.fromarray((warped_np * 255).astype(np.uint8))
        warped_img.save(log_dir_i / src_path.name)

        # Vis (test)
        # flow = flow_from_ctrl(ctrl, H, W, device=device)
        warped_img_t = warp_image_with_flow(test_img_t, flow[i])    # (3, H, W)
        warped_np = (warped_img_t.clamp(0,1).permute(1,2,0).detach().cpu().numpy()*255).astype(np.uint8)
        warped_img = Image.fromarray(warped_np)
        warped_img.save(log_dir_i / "warped_checker_viewwise.png")

        # Input original warp (test)
        # flow = flow_from_ctrl(ctrl, H, W, device=device)
        rgba = torch.cat([view.rgb, view.mask.unsqueeze(0)], dim=0)
        warped_img_t = warp_image_with_flow(rgba, flow[i])    # (4, H, W)
        warped_np = (warped_img_t.clamp(0,1).permute(1,2,0).detach().cpu().numpy()*255).astype(np.uint8)
        warped_img = Image.fromarray(warped_np)
        warped_img.save(log_dir_i / "warped_original.png")

        # # Final warping with original source image (possibly RGBA)
        # warped_img_t = warp_image_with_flow(
        #     view.color, flow[i])
        # warped_np = (warped_img_t.clamp(0,1).permute(1,2,0).detach().cpu().numpy()*255).astype(np.uint8)
        # warped_img = Image.fromarray(warped_np)
        # warped_img.save(log_dir_i / src_path.name)

        # Vis: flow
        flow_np = flow[i].squeeze().permute(1,2,0).detach().cpu().numpy()  # (H,W,2)
        flow_norm = (flow_np - flow_np.min()) / (flow_np.max() - flow_np.min())
        flow_img = np.zeros((H, W, 3), dtype=np.float32)
        flow_img[:,:,:2] = flow_norm[:,:,:2]
        img = Image.fromarray((flow_img * 255).astype(np.uint8))
        img.save(log_dir_i / "flow.png")
        np.save(log_dir_i / "flow.npy", flow_np)

        logger.info(f"Saved image {i:03d}")
        np.save(path_dict['flow_dir'] / f'{i:03d}.npy', flow_np)

    return True