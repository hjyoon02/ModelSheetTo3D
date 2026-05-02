import logging
from pathlib import Path
from typing import Dict, Any

import numpy as np
import torch
from PIL import Image

import trimesh
import nvdiffrast.torch as dr


from config import device, dtype
from modules.view import View
from utils.log_util import make_logger
from utils.render_util import render_depth
from utils.img_util import extend_color
from utils.math_util import unproject_ndc, transform_pos


def run_lift_decal(
        path_dict: Dict[str, Path],
        params: Dict[str, Any],
        seed: int | None = None,
        log_level: int = logging.INFO,
) -> bool:
    # Params
    res = params.get('res', 1024)
    
    # Log setup
    log_dir = path_dict['log_dir'] / "lift_decal"
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = make_logger(log_dir / "log.txt", level=log_level)
    logger.info(f"Stage: Lift decal")

    decal_dir = path_dict['decal_dir']
    decal_dir.mkdir(parents=True, exist_ok=True)

    # Check decal existence 
    view_angles = np.loadtxt(path_dict['view_txt'])
    views = []
    for i, ang in enumerate(view_angles):
        view = View(angle=ang,
                    img_path   = path_dict["resized_img_dir"] / f"{i:03d}.png",
                    # line_path = path_dict["resized_line_dir"] / f"{i:03d}.png",
                    color_path = path_dict["resized_color_dir"] / f"{i:03d}.png",
                    flow_path  = path_dict["flow_dir"] / f"{i:03d}.npy",
                    cam_param_path = path_dict["cam_param_dir"] / f"{i:03d}.txt",
                    res=res)
        views.append(view)
        views.sort(key=lambda v: v.angle)  # Sort views by angle
    view = views[0] # front view
    decal_path = path_dict['layer_dir'] / f"{view.id}_00.png"
    decal_exists = decal_path.exists()
    if not decal_exists: return True

    
    # Load mesh and face colors
    # mesh = trimesh.load(path_dict['colored_mesh_refine_path'], process=False)
    mesh = trimesh.load(path_dict['colored_mesh_path'], process=False)
    vertices = np.asarray(mesh.vertices).astype(np.float32)
    faces = np.asarray(mesh.faces).astype(np.int32)
    fcols = np.asarray(mesh.visual.face_colors[:, :3]).astype(np.float32) / 255.0
    logger.debug(f"Loaded mesh: {len(vertices)} vertices, {len(faces)} faces, and {len(fcols)} face colors.")
    np.savetxt(log_dir / "fcols.txt", fcols)

    line_color = np.load(path_dict['palette_dir'] / "line_color.npy") / 255.0
    fcol_labels = np.load(path_dict['colored_mesh_dir'] / "fcol_labels.npy").astype(np.int32)
    logger.debug(f"Loaded face color labels: {len(fcol_labels)} labels.") 

    # Setup
    glctx = dr.RasterizeCudaContext(device=device)
    verts_t = torch.tensor(vertices, dtype=dtype, device=device)
    faces_t = torch.tensor(faces, dtype=torch.int32, device=device)
    fcols_t = torch.tensor(fcols, dtype=dtype, device=device)
    line_color_tuple = tuple(line_color.tolist())


    # Make decal point cloud
    decal_img = np.asarray(Image.open(decal_path)) # RGBA
    decal_img_t = torch.tensor(decal_img / 255.0, dtype=dtype, device=device)
    # decal_img_t = decal_img_t.permute(2,0,1)
    # decal_img_t = view.warp(decal_img_t, view.flow).permute(1,2,0)
    
    mask = decal_img_t[...,3] > 0.5
    trans = view.flow[0,:,mask].mean(1)  # (2,)
    trans = (trans * torch.tensor([view.W, view.H], device=device)).round().to(torch.int32)
    print(trans)
    H,W = decal_img_t.shape[:2]
    yy,xx = torch.meshgrid(torch.arange(H,device=device), torch.arange(W,device=device), indexing='ij')
    yy,xx = (yy+trans[1]).clamp(0,H-1), (xx+trans[0]).clamp(0,W-1)
    decal_img_t_shifted = torch.zeros_like(decal_img_t)
    decal_img_t_shifted[yy,xx] = decal_img_t[yy,xx]
    decal_img_t = decal_img_t_shifted




    rast, color = render_depth(glctx, view.vp_mtx, verts_t, faces_t, resolution=res)
    mask = rast[..., -1] > 0
    depth_map = extend_color(color[..., 0], mask)
    # Save depth map
    depth_img = (depth_map.cpu().numpy() * 255).astype(np.uint8)
    Image.fromarray(depth_img).save(log_dir / "decal_depth.png")
    # Save detph as npy
    np.save(log_dir / "decal_depth.npy", depth_map.cpu().numpy())

    ys, xs = torch.where(decal_img_t[:,:,3] > 0.0)
    pts2d = torch.stack([xs, ys], dim=1)  # (num_mask_pixels, 2)
    # pts2d = view.warp_pts(pts2d).round().long().clamp(0, res-1) # no warping is visually better
    z = depth_map[pts2d[:, 1], pts2d[:, 0]].unsqueeze(1)  # (N,1)
    z = z * 2.0 - 1.0 # [0, 1] → [-1, 1]
    pts_norm = pts2d / res * 2.0 - 1.0
    pts_homo = torch.cat([pts_norm, z,
                            torch.ones_like(z)], dim=1)

    decal_points = unproject_ndc(pts_homo, view.vp_mtx.inverse()).detach().cpu().numpy()
    decal_colors = decal_img_t[pts2d[:, 1], pts2d[:, 0], :].detach().cpu().numpy()
    # _, face_idx = trimesh.proximity.closest_point(mesh, decal_points)
    _, _, decal_face_idx = mesh.nearest.on_surface(decal_points)

    # Save decal point cloud
    mask_visible_pts = (decal_img_t[ys, xs, 3] > 0.9).detach().cpu().numpy()
    pcd = trimesh.points.PointCloud(vertices=decal_points[mask_visible_pts],
                                    colors=(decal_colors[mask_visible_pts] * 255).astype(np.uint8))
    pcd.export(path_dict['decal_pcd_path'])

    np.save(decal_dir / "decal_points.npy", decal_points)
    np.save(decal_dir / "decal_colors.npy", decal_colors)
    np.save(decal_dir / "decal_face_idx.npy", decal_face_idx)

    # Modify base color images
    # with open(path_dict['decal_dir'] / "decal_label.txt", "r") as f:
    #     fidx = f.read().strip()
    # for view in views:
    #     pts2d = transform_pos(torch.tensor(decal_points[mask_visible_pts], device=device), view.vp_mtx)
    #     warped_pts2d = view.warp_pts(pts2d,
    #                                  flow=-view.flow).round().long()
    #     seg_img = path_dict["resized_color_dir"] / f

    return True