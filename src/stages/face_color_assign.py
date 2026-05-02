import logging
from pathlib import Path
from typing import Dict, Any
import numpy as np
import torch
import cv2

import igl
import nvdiffrast.torch as dr
import trimesh
import gco
import pymeshlab as ml

from config import dtype, device
from modules.view import View
from utils.log_util import make_logger
from utils.math_util import compute_adjacency_and_geo_weights
from utils.render_util import transform_pos

def visualize_face_colors(valid, tri_flat, colors, H, W, filepath):
    # Visualize color for each face
    color_img = torch.zeros((H, W, 3), dtype=dtype, device=device)
    color_img[valid] = colors[tri_flat]
    color_img_np = (color_img.detach().cpu().numpy() * 255).astype(np.uint8)
    cv2.imwrite(filepath, color_img_np[:, :, ::-1])

def compute_data_term(vertices_t, faces_t, views, palette_t, glctx, result_dir=""):
    num_faces  = faces_t.shape[0]
    num_labels = palette_t.shape[0]
    
    # Initialize graph-cut data term
    D_torch = torch.zeros((num_faces, num_labels), dtype=dtype, device=device)
    RGB = torch.zeros((num_faces, 3), dtype=dtype, device=device)
    view_counts = torch.zeros((num_faces,), dtype=torch.int32, device=device)
    H, W = views[0].H, views[0].W
    for view in views:
        img = view.warp(view.color, view.flow).permute(1,2,0)  # [H,W,3]
        mask = view.warp(view.mask, view.flow) > 0.8  # [H,W]
        # line = view.warp(view.line, view.flow) > 0.5  # [H,W]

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
        np.savetxt(result_dir / f"cnt_pixels_{view.id}.txt", cnt_pixels.cpu().numpy(), fmt='%.4f')

        # (e) Per-face mean color (clamp to avoid zero-division)
        cnt = cnt_pixels.unsqueeze(-1).clamp(min=1e-6)           # [F,1]
        mean_rgb = sum_rgb / cnt                                 # [F,3]

        visualize_face_colors(valid, tri_flat, mean_rgb, H, W,
                            result_dir / f'mean_rgb_{view.id}.png')

        # (f) Accumulate squared distance between mean color and each palette color
        diff      = mean_rgb.unsqueeze(1) - palette_t.unsqueeze(0)            # [F,L,3]
        D_torch_ = diff.norm(dim=-1) # [F,L]
        D_torch_[~valid_faces] = 0.0
        D_torch  += D_torch_                               # [F,L]
        RGB[valid_faces] += mean_rgb[valid_faces]  # [F, 3]
        view_counts += valid_faces.to(torch.int32)              # Accumulate view count per face

        # diff_intensity = torch.stack([D_torch_, D_torch_, D_torch_], dim=2)  # [F,L,3]
        # for l in range(num_labels):
        #     visualize_face_colors(valid, tri_flat, torch.abs(diff[:, l, :]), H, W, 
        #                         result_dir / f'diff_view_{view.id}_label_{l}.png')
        #     visualize_face_colors(valid, tri_flat, diff_intensity[:, l, :], H, W, 
        #                         result_dir / f'diff_view_{view.id}_label_{l}_i.png')


    face_mask = view_counts > 0
    D_torch[view_counts >= 1] /= view_counts[view_counts >= 1].unsqueeze(1)  # [F,L] normalize
    RGB[view_counts >= 1] /= view_counts[view_counts >= 1].unsqueeze(1)

    # Unseen faces are not biased
    D_torch[~face_mask, :] = 0  

    # # If face color is very confident, set the other term as infinity
    # threshold = 0.05
    # big_float = 1000.0  # Before then, the maximum value of Unary term is 1.0

    # best_labels = torch.argmin(D_torch, dim=1)  # (F, )
    # seq = torch.arange(0, num_faces, dtype=torch.int32)
    # seed = torch.where(face_mask & (D_torch[seq, best_labels] < threshold))[0] # Error..
    # D_torch[seed, :] = big_float
    # D_torch[seed, best_labels[seed]] = 0.0  # Strong bias to the best label


    return D_torch, RGB, face_mask

def refine_labels_graph_cut(vertices_t, faces_t, views, D_torch, 
                            face_mask, glctx, result_dir="",
                            lambda_val=5, sigma_curv=np.deg2rad(30.0)):
    """
    lambda_val: smoothness term weight (e.g. 5)
    sigma_curv: curvature sensitivity constant (e.g. 30 degrees)
    """
    num_faces  = faces_t.shape[0]
    num_labels = D_torch.shape[1]
    vertices_np = vertices_t.detach().cpu().numpy()  # [V,3]
    faces_np    = faces_t.detach().cpu().numpy()     # [F,3]

    # (h) numpy int32 unary term
    unary = (D_torch * 100).to(torch.int32).cpu().numpy()  # [F,L]
    face_mask_np = face_mask.detach().cpu().numpy()  # [F]
    np.savetxt(result_dir / 'unary.txt', unary, fmt='%d')

    # Build adjacency via compute_adjacency_and_geo_weights
    adjacency = compute_adjacency_and_geo_weights(vertices_np, faces_np)

    H, W = views[0].H, views[0].W

    # Find valid faces in each view
    rast_triids = []
    for view in views:
        # pos_clip: (V,4) → rast: [1,H,W,4]
        pos_clip = transform_pos(view.vp_mtx, vertices_t)
        rast, _  = dr.rasterize(glctx, pos_clip, faces_t, resolution=[W, H])
        rast      = rast.squeeze(0)                           # [H,W,4]
        # Extract face index channel and convert to 0-based indexing
        tri_ids   = (rast[..., 3] - 1).long().cpu().numpy()    # [H,W]
        rast_triids.append(tri_ids)

    # ————————————————————————————————————————
    # (A) Pre-compute per-face normals
    # ————————————————————————————————————————
    # faces_np: (F,3), vertices_np: (V,3)
    # Cross product of two edge vectors, then normalize
    face_normals = np.cross(
        vertices_np[faces_np[:,1]] - vertices_np[faces_np[:,0]],
        vertices_np[faces_np[:,2]] - vertices_np[faces_np[:,0]]
    )
    face_normals /= np.linalg.norm(face_normals, axis=1, keepdims=True)

    # Edge array & weights
    edges, weights = [], []
    line_mask_np_list = [view.line.cpu().numpy() > 0.5 for view in views] # (H,W) boolean
    vp_mtx_np_list = [view.vp_mtx.detach().cpu().numpy() for view in views] # (4,4)
    for (i, j, w_geo, edge) in adjacency:
        has_line = False

        # For each view
        for tri_ids, line_mask_np, vp_mtx_np in zip(rast_triids, line_mask_np_list, vp_mtx_np_list):
            # ① Edge midpoint: world → clip → NDC → pixel
            v0, v1 = vertices_np[edge[0]], vertices_np[edge[1]]
            mid     = (v0 + v1) * 0.5
            ph      = np.concatenate([mid, [1.0]])
            clip    = vp_mtx_np @ ph
            ndc     = clip[:3] / clip[3]
            x = int((ndc[0]*0.5 + 0.5) * (W - 1))
            y = int((1 - (ndc[1]*0.5 + 0.5)) * (H - 1))

            # ② Check pixel is on-screen and rasterized face is i or j
            if 0 <= x < W and 0 <= y < H and tri_ids[y, x] in (i, j):
                # ③ If the pixel lies on a line (mask), suppress smoothing
                if line_mask_np[y, x]:
                    has_line = True
                break  # Decision made for at least one view; no need to check further

        # Edge with a line → w_img=0.5, otherwise w_img=1
        w_img = 0.5 if has_line else 1.0

        # (C) Curvature weight based on dihedral angle
        ni = face_normals[i]
        nj = face_normals[j]
        dot = np.clip(np.dot(ni, nj), -1.0, 1.0)
        angle = np.arccos(dot)                        # Dihedral angle between the two faces
        w_curv = np.exp(- (angle**2) / (2 * sigma_curv**2))

        # (D) Multiply final weight by curvature term
        # w = np.clip(w_geo * w_img * w_curv, a_min=0.0, a_max=1.0)
        # w = min(w_geo, w_img, w_curv)
        w = w_geo * w_curv * w_img
        w = np.clip(w, a_min=0.5, a_max=1.0)
        edges.append((i, j))
        weights.append(int(w * lambda_val))  # TODO: remove lambda_val and integer cast


        # edges.append((i, j))
        # weights.append(w)


    edges_arr   = np.array(edges,   dtype=np.int32)
    weights_arr = np.array(weights, dtype=np.int32)

    # smoothness matrix
    smooth = (np.ones((num_labels, num_labels), dtype=np.int32)
            - np.eye(num_labels, dtype=np.int32)) * lambda_val

    # α-expansion
    labels = gco.cut_general_graph(
        edges_arr,
        weights_arr,
        unary,
        smooth,
        n_iter=-1,
        algorithm='expansion',
        down_weight_factor=1
    )

    return labels


def run_face_color_assign(
        path_dict: Dict[str, Path],
        params: Dict[str, Any],
        seed: int | None = None,
        log_level: int = logging.INFO,
) -> bool:
    # Params
    res = params.get('res')

    # Log setup
    log_dir = path_dict['log_dir'] / "face_color_assign"
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = make_logger(log_dir / "log.txt", level=log_level)
    logger.info(f"Stage: Face color assign")

    path_dict['colored_mesh_dir'].mkdir(parents=True, exist_ok=True)

    # Load views
    view_angles = np.loadtxt(path_dict['view_txt'])
    views = []
    for i, ang in enumerate(view_angles):
        view = View(angle=ang,
                    img_path   = path_dict["resized_img_dir"] / f"{i:03d}.png",
                    line_path = path_dict["resized_line_dir"] / f"{i:03d}.png",
                    color_path = path_dict["resized_color_dir"] / f"{i:03d}.png",
                    flow_path  = path_dict["flow_dir"] / f"{i:03d}.npy",
                    cam_param_path = path_dict["cam_param_dir"] / f"{i:03d}.txt",
                    res=res)
        views.append(view)
        views.sort(key=lambda v: v.angle)  # Sort views by angle

    palette_t = torch.tensor(np.load(path_dict['palette_dir'] / "palette.npy") / 255.0, 
                             dtype=dtype, device=device)

    # Load deformed & subdivided mesh
    m = ml.MeshSet()
    m.load_new_mesh(path_dict['deformed_mesh_path'].as_posix())
    try:
        m.apply_filter('meshing_surface_subdivision_butterfly',
                       iterations=2)
    except Exception as e:
        logger.error(f"Error during mesh subdivision: {e}")
    m.save_current_mesh(path_dict['deformed_subdiv_mesh_path'].as_posix(),
                         save_textures=False)
    
    if path_dict['deformed_subdiv_mesh_path'].exists():
        vertices_np, faces_np = igl.read_triangle_mesh(path_dict['deformed_subdiv_mesh_path'].as_posix())
    else:
        vertices_np, faces_np = igl.read_triangle_mesh(path_dict['deformed_mesh_path'].as_posix())
    vertices_t = torch.from_numpy(vertices_np).to(device=device, dtype=dtype)
    faces_t = torch.from_numpy(faces_np).to(device=device, dtype=torch.int32)
    glctx = dr.RasterizeCudaContext()

    # ————————————————————————————————————————
    # 1) Find initial color lables
    # ————————————————————————————————————————
    # Find initial color lables
    D_torch, RGB_t, face_mask = compute_data_term(vertices_t, faces_t, views, palette_t,
                                           glctx, result_dir=log_dir)
    D = D_torch.detach().cpu().numpy()
    RGB = RGB_t.detach().cpu().numpy()
    RGB[~face_mask.detach().cpu().numpy(), :] = np.array([1., 0., 1.])

    # Save results
    labels = np.argmin(D, axis=1)
    n_colors = len(palette_t)
    # palette = np.concatenate([palette, np.array([[0,0,0]])], axis=0)  # [L+1,3]
    labels[face_mask.detach().cpu().numpy() == 0] = n_colors

    np.savetxt(log_dir / 'face_labels.txt', labels, fmt='%d')
    # face_colors = (palette[labels] * 255).astype(np.uint8)
    face_colors = (RGB * 255).astype(np.uint8)
    np.savetxt(log_dir / 'face_colors.txt', face_colors, fmt='%d')
    mesh = trimesh.Trimesh(vertices=vertices_np, faces=faces_np,
                        face_colors=face_colors)
    mesh.export(log_dir / 'colored_mesh.ply')
    logger.debug(f"best label counts: {np.bincount(np.argmin(D, axis=1))}")

    logger.debug("Brute-force: done.")

    # ————————————————————————————————————————
    # 2) Pairwise term & Graph-cut
    # ————————————————————————————————————————
    labels_refined = refine_labels_graph_cut(vertices_t, faces_t, views, 
                                             D_torch, face_mask,
                                             glctx, result_dir=log_dir,
                                             lambda_val=6, sigma_curv=np.deg2rad(30.0))
    logger.debug(f"best label counts: {np.bincount(labels_refined)}")


    # Save log
    np.savetxt(log_dir / 'face_labels_refine.txt', labels_refined, fmt='%d')
    face_colors = (palette_t.detach().cpu().numpy()[labels_refined] * 255).astype(np.uint8)
    np.savetxt(log_dir / 'face_colors_refine.txt', face_colors, fmt='%d')
    mesh = trimesh.Trimesh(vertices=vertices_np, faces=faces_np,
                        face_colors=face_colors)
    mesh.export(log_dir / 'colored_mesh_refine.ply')
    logger.debug("Graph cut: done.")

    # Save result
    np.save(path_dict['colored_mesh_dir'] / "fcol_labels.npy", labels_refined)
    save_path = path_dict['colored_mesh_path']
    mesh.export(save_path)
    logger.info(f"Saved colored mesh to {save_path}")

    return True
    