import logging
from pathlib import Path
from typing import Dict, Any

import numpy as np
from PIL import Image
import cv2
import torch

import trimesh
from collections import defaultdict
import pyrender
from pyrender import Primitive
import nvdiffrast.torch as dr

import subprocess
import tempfile

from config import dtype, device
from modules.view import View
from utils.log_util import make_logger
from utils.render_util import transform_pos, render_face_color, render_depth
from utils.img_util import extend_color, blend_by_alpha
from utils.math_util import unproject_ndc

def render_freestyle_with_view(
    view,
    blender_exe: Path,
    blender_script: Path,
    ply_path: Path,
    edges_path: Path,
    out_path: Path,
    line_color_path: Path,
    res: int = 1024,
    thickness: int = 4,
):
    """
    Render freestyle lines in Blender with given View and mesh data.

    Args:
        view: View object (has .view_mtx, .scale, .cx, .cy)
        blender_exe: Path to Blender executable
        blender_script: Path to Blender Python script
        ply_path: Path to mesh PLY file
        edges_path: Path to precomputed color_boundary_edges.npy
        out_path: Path where output image will be saved
        res: Render resolution
        line_color: Line color (string "r,g,b")
        thickness: Line thickness
    """
    # --- Load line color from npy file ---
    color = np.load(line_color_path)
    color = np.array(color, dtype=float).flatten()

    if color.max() <= 1.0:
        color = (color * 255.0).astype(int)
    else:
        color = color.astype(int)
    line_color_str = f"{color[0]},{color[1]},{color[2]}"

    # --- Create temporary files for view matrix & camera params ---
    tmpdir = tempfile.TemporaryDirectory()
    tmpdir_path = Path(tmpdir.name)

    viewmtx_path = tmpdir_path / "view_mtx.npy"
    cam_param_path = tmpdir_path / "cam_param.txt"

    # Save view_mtx
    np.save(viewmtx_path, view.view_mtx.detach().cpu().numpy())

    # Save cam params: (scale, cx, cy)
    cam_params = np.array([view.scale, view.cx, view.cy], dtype=np.float32)
    np.savetxt(cam_param_path, cam_params)

    # --- Blender command ---
    cmd = [
        str(blender_exe.as_posix()), "--background",
        "--python", str(blender_script.as_posix()),
        "--",
        "--ply", str(ply_path.as_posix()),
        "--edges-file", str(edges_path.as_posix()),
        "--view-mtx", str(viewmtx_path.as_posix()),
        "--cam-param-path", str(cam_param_path.as_posix()),
        "--res", str(res),
        "--line-color", line_color_str,
        "--thickness", str(thickness),
        "--out", str(out_path.as_posix())
    ]

    print(f"[Render] Running Blender with command:\n{' '.join(cmd)}")
    subprocess.run(cmd, check=True,
                #    stdout=subprocess.DEVNULL,# if logging.getLogger().level > logging.INFO else None,
                #    stderr=subprocess.STDOUT
                   )

    # Clean up tmpdir (automatically when object is deleted)
    tmpdir.cleanup()

def run_stylized_render(
        path_dict: Dict[str, Path],
        params: Dict[str, Any],
        seed: int | None = None,
        log_level: int = logging.INFO,
) -> bool:
    # Params
    res = params.get('res')
    line_thickness = params.get('line_thickness', 1)
    line_color = np.load(path_dict['palette_dir'] / "line_color.npy") / 255.0

    # Log setup
    log_dir = path_dict['log_dir'] / "stylized_render"
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = make_logger(log_dir / "log.txt", level=log_level)
    logger.info(f"Stage: stylized render")

    render_dir = path_dict['stylized_rendering_dir']
    render_dir.mkdir(parents=True, exist_ok=True)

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

    # Add render views
    rotate_views = [View(angle=ang, res=res, ortho_trans=(0, 0)) for ang in np.linspace(0, 360, num=8, endpoint=False)]
    # rotate_views = [View(angle=ang, res=res, ortho_trans=(0, -0.05)) for ang in np.linspace(0, 360, num=8, endpoint=False)]
    all_views = views + rotate_views

    # Load mesh and face colors
    mesh = trimesh.load(path_dict['colored_mesh_refine_path'], process=False)
    vertices = np.asarray(mesh.vertices).astype(np.float32)
    faces = np.asarray(mesh.faces).astype(np.int32)
    fcols = np.asarray(mesh.visual.face_colors[:, :3]).astype(np.float32) / 255.0
    logger.debug(f"Loaded mesh: {len(vertices)} vertices, {len(faces)} faces, and {len(fcols)} face colors.")
    np.savetxt(log_dir / "fcols.txt", fcols)

    fcol_labels = np.load(path_dict['colored_mesh_dir'] / "fcol_labels.npy").astype(np.int32)
    logger.debug(f"Loaded face color labels: {len(fcol_labels)} labels.") 

    # Find edge set from color boundaries
    adj = mesh.face_adjacency                 # (E,2) face indices
    adj_edges = mesh.face_adjacency_edges     # (E,2) vertex indices of that adjacency edge
    color_boundary_mask = fcol_labels[adj[:,0]] != fcol_labels[adj[:,1]] # (E,)

    # Setup
    glctx = dr.RasterizeCudaContext(device=device)
    verts_t = torch.tensor(vertices, dtype=dtype, device=device)
    faces_t = torch.tensor(faces, dtype=torch.int32, device=device)
    fcols_t = torch.tensor(fcols, dtype=dtype, device=device)
    line_color_tuple = tuple(line_color.tolist())

    # Make decal point cloud
    view = views[0] # front view
    decal_path = path_dict['decal_pcd_path']
    decal_exists = decal_path.exists()
    if decal_exists:
        decal_pcd = trimesh.load(decal_path, process=False)
        decal_points = np.load(path_dict["decal_dir"] / "decal_points.npy")
        decal_colors = np.load(path_dict["decal_dir"] / "decal_colors.npy")
        # decal_face_idx = np.load(path_dict["decal_dir"] / "decal_face_idx.npy")
        _, _, decal_face_idx = mesh.nearest.on_surface(decal_points)
    # if decal_exists:
    #     decal_img = np.asarray(Image.open(decal_path))
    #     decal_img_t = torch.tensor(decal_img / 255.0, dtype=dtype, device=device)#.permute(2,0,1)
    #     # decal_warped_t = view.warp(decal_img_t, view.flow).permute(1,2,0)

    #     rast, color = render_depth(glctx, view.vp_mtx, verts_t, faces_t, resolution=res)
    #     mask = rast[..., -1] > 0
    #     depth_map = extend_color(color[..., 0], mask)

    #     ys, xs = torch.where(decal_img_t[:,:,3] > 0.0)
    #     pts2d = torch.stack([xs, ys], dim=1)  # (num_mask_pixels, 2)
    #     # pts2d = view.warp_pts(pts2d).round().long().clamp(0, res-1) # no warping is visually better
    #     z = depth_map[pts2d[:, 1], pts2d[:, 0]].unsqueeze(1)  # (N,1)
    #     z = z * 2.0 - 1.0 # [0, 1] → [-1, 1]
    #     pts_norm = pts2d / res * 2.0 - 1.0
    #     pts_homo = torch.cat([pts_norm, z,
    #                             torch.ones_like(z)], dim=1)

    #     decal_points = unproject_ndc(pts_homo, view.vp_mtx.inverse()).detach().cpu().numpy()
    #     decal_colors = decal_img_t[pts2d[:, 1], pts2d[:, 0], :].detach().cpu().numpy()
    #     # _, face_idx = trimesh.proximity.closest_point(mesh, decal_points)
    #     _, _, decal_face_idx = mesh.nearest.on_surface(decal_points)

    #     # Save decal point cloud
    #     mask_visible_pts = (decal_img_t[ys, xs, 3] > 0.9).detach().cpu().numpy()
    #     pcd = trimesh.points.PointCloud(vertices=decal_points[mask_visible_pts],
    #                                     colors=(decal_colors[mask_visible_pts] * 255).astype(np.uint8))
    #     pcd.export(path_dict['decal_pcd_path'])

    #     if log_level == logger.debug:
    #         np.savetxt(log_dir / "decal_face_idx.txt", decal_face_idx)

    # Render
    for view in all_views:
        logger.debug(f"Rendering view angle {view.angle} (id={view.id})")
        vp_mtx = view.vp_mtx

        # # Find edge set from geometric features
        # face_normals = np.asarray(mesh.face_normals, dtype=np.float32)  # (F,3)
        # view_dir = view.direction.detach().cpu().numpy().astype(np.float32)
        # front_facing = (face_normals @ view_dir) < 0.0  # (F,)
        # sil_mask = np.logical_xor(front_facing[adj[:, 0]], front_facing[adj[:, 1]])

        # # Final edge set to render
        # edge_mask = np.logical_or(sil_mask, color_boundary_mask)
        # render_edges = adj_edges[edge_mask]           # (M,2)
        # logger.debug(
        #     f"Silhouette edges: {len(np.nonzero(sil_mask)[0])}, "
        #     f"Color edges: {len(np.nonzero(color_boundary_mask)[0])}, Merged unique: {len(render_edges)}"
        # )
        # np.savetxt(log_dir / "edges.txt", render_edges, fmt="%d")

        # Visibility check for all edges
        pos_clip = transform_pos(vp_mtx, verts_t)
        rast, _  = dr.rasterize(glctx, pos_clip, faces_t, resolution=[res, res])
        valid_face_idx = np.unique((rast[rast[..., 3] > 0][..., 3].squeeze(0) - 1).long().cpu().numpy())
        # #-- Expand visibility using one-ring neighborhood
        # for i in range(2):
        #     touch_rows = np.isin(adj, valid_face_idx).any(axis=1)
        #     neighbors = adj[touch_rows].ravel()
        #     valid_face_idx = np.unique(np.concatenate([valid_face_idx, neighbors]))
        # valid_edge_mask = np.isin(adj[edge_mask], valid_face_idx).any(axis=1)
        # render_edges = render_edges[valid_edge_mask]
        
        def verts_3d_to_screen(verts3d):   
            homo3d = np.concatenate([verts3d, np.ones((*verts3d.shape[:-1], 1), dtype=np.float32)], axis=-1) # (E, 2, 4)
            homo2d = homo3d @ vp_mtx.T.detach().cpu().numpy() # (E, 2, 4) [-1, 1]
            verts2d = homo2d[..., :2] / homo2d[..., 3:] * 0.5 + 0.5 # (E, 2, 2) [-1, 1]
            screen = np.clip((verts2d * res).astype(np.int32), 0, res-1) # (E, 2, 2) [0, res)
            return screen
        
        # line_verts3d = vertices[render_edges] # (E, 2, 3) [-1, 1]
        # line_verts_screen = verts_3d_to_screen(line_verts3d)
        # # line_verts3d_homo = np.concatenate([line_verts3d, np.ones((*line_verts3d.shape[:-1], 1), dtype=np.float32)], axis=-1) # (E, 2, 4)
        # # line_verts2d_homo = line_verts3d_homo @ vp_mtx.T.detach().cpu().numpy() # (E, 2, 4) [-1, 1]
        # # line_verts2d = line_verts2d_homo[..., :2] / line_verts2d_homo[..., 3:] * 0.5 + 0.5 # (E, 2, 2) [-1, 1]
        # # line_verts_screen = np.clip((line_verts2d * res).astype(np.int32), 0, res-1) # (E, 2, 2) [0, res)
        
        # Save name
        if view.id != "":
            save_name = f"{view.id}.png"
        else:
            save_name = f"rotate_{int(view.angle):03d}.png"

        # Render color
        _, color_img = render_face_color(glctx, vp_mtx, verts_t, faces_t, fcols_t,
                        resolution=res, bg_color=(1.0, 1.0, 1.0))
        canvas = color_img.detach().cpu().numpy().squeeze(0)
        Image.fromarray((canvas * 255).astype(np.uint8)
                        ).save(render_dir / (save_name[:-4] + "_color.png"))

        # # Add lines
        # for line in line_verts_screen:
        #     v0, v1 = line[0], line[1]
        #     cv2.line(canvas, (v0[0], v0[1]), (v1[0], v1[1]), color=line_color_tuple, thickness=line_thickness)

        # Render lines
        line_img_path = render_dir / (save_name[:-4] + "_line.png")
        render_freestyle_with_view(
            view,
            blender_exe = path_dict["blender_exe_path"],
            blender_script = path_dict["blender_script_path"],
            ply_path = path_dict["colored_mesh_refine_path"],
            edges_path = path_dict["color_boundary_edges_path"],
            out_path = line_img_path,
            line_color_path = path_dict["palette_dir"] / "line_color.npy",
            res = res,
            thickness = line_thickness,
        )
        line_img = np.asarray(Image.open(line_img_path)) / 255.0
        canvas = blend_by_alpha(line_img[..., :3], canvas, line_img[..., 3:])

        # Add decal points
        if decal_exists:
            decal_points_2d = verts_3d_to_screen(decal_points)
            points_visibility = np.isin(decal_face_idx, valid_face_idx)
            valid_decal_points_2d = decal_points_2d[points_visibility]
            valid_decal_colors = decal_colors[points_visibility] # [0.0, 1.0] np.float32
            decal_layer = np.zeros((res, res, 4), dtype=np.float32)
            r = 2
            for pt, col in zip(valid_decal_points_2d, valid_decal_colors):
                decal_layer[pt[1]:pt[1]+r, pt[0]:pt[0]+r, :] = col
                # cv2.circle(decal_layer, (pt[0], pt[1]), radius=line_thickness//2, 
                #            color=tuple(col.tolist()), thickness=-1)
            canvas = blend_by_alpha(decal_layer[:,:,:3], canvas, decal_layer[:,:,3:])

        # Save final canvas
        canvas_uint8 = (canvas * 255).astype(np.uint8)
        Image.fromarray(canvas_uint8).save(render_dir / save_name)
        
        # # Line canvas (temp)
        # line_canvas = np.ones_like(canvas)
        # for line in line_verts_screen:
        #     v0, v1 = line[0], line[1]
        #     cv2.line(line_canvas, (v0[0], v0[1]), (v1[0], v1[1]), color=line_color_tuple, thickness=line_thickness)
        # Image.fromarray((line_canvas * 255).astype(np.uint8)
        #                 ).save(render_dir / (save_name[:-4] + "_line.png"))

        # Decal canvas (temp)
        if decal_exists:
            decal_canvas = np.ones_like(canvas)
            decal_points_2d = verts_3d_to_screen(decal_points)
            points_visibility = np.isin(decal_face_idx, valid_face_idx)
            valid_decal_points_2d = decal_points_2d[points_visibility]
            valid_decal_colors = decal_colors[points_visibility] # [0.0, 1.0] np.float32
            decal_layer = np.zeros((res, res, 4), dtype=np.float32)
            r = 2
            for pt, col in zip(valid_decal_points_2d, valid_decal_colors):
                decal_layer[pt[1]:pt[1]+r, pt[0]:pt[0]+r, :] = col
                # cv2.circle(decal_layer, (pt[0], pt[1]), radius=line_thickness//2, 
                #            color=tuple(col.tolist()), thickness=-1)
            decal_canvas = blend_by_alpha(decal_layer[:,:,:3], decal_canvas, decal_layer[:,:,3:])
            Image.fromarray((decal_canvas * 255).astype(np.uint8)
                            ).save(render_dir / (save_name[:-4] + "_decal.png"))

        # Color canvas (tmp)
        color_canvas = color_img.detach().cpu().numpy().squeeze(0)
        Image.fromarray((color_canvas * 255).astype(np.uint8)
                        ).save(render_dir / (save_name[:-4] + "_color.png"))

    return True