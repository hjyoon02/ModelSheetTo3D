
import numpy as np
import os
import shutil
import cv2
import torch
import json
from pathlib import Path
from typing import Dict, Any

import igl
from PIL import Image

import matplotlib.pyplot as plt
import trimesh
import imageio

def save_image(fn, x):
    if isinstance(x, torch.Tensor):
        x = x.squeeze().detach().cpu().numpy()
    x = np.rint(x * 255.0)
    x = np.clip(x, 0, 255).astype(np.uint8)
    imageio.imsave(fn, x)

#----------------------------------------------------------------------------


def write_obj_full(filename, v, f, vt=None, fvt=None, vn=None, fvn=None, mtl_filename=None, material_name=None):
    """
    Write vertex positions, texture coordinates, vertex normals, and face data to an OBJ file.

    Parameters:
      filename : path to the output OBJ file
      v : (num_v, 3) vertex positions array
      f : (num_f, n) face indices (0-based) for vertices
      vt : (num_vt, 2) texture coordinates (optional)
      fvt : (num_f, n) face indices (0-based) for texture coordinates (optional)
      vn : (num_vn, 3) vertex normals (optional)
      fvn : (num_f, n) face indices (0-based) for normals (optional)
      mtl_filename : (str) MTL filename (e.g. "material_0.mtl"), omitted if None
      material_name : (str) material name to use; only applied when mtl_filename is set
    """
    with open(filename, 'w') as f_out:
        # Write mtl reference at the top of the file if provided
        if mtl_filename is not None:
            f_out.write("mtllib " + mtl_filename + "\n")

        # Write vertex positions
        for vi in v:
            f_out.write("v {:.6f} {:.6f} {:.6f}\n".format(vi[0], vi[1], vi[2]))

        # Write texture coordinates (vt)
        if vt is not None:
            for vti in vt:
                # OBJ stores UV as u, v
                f_out.write("vt {:.6f} {:.6f}\n".format(vti[0], vti[1]))

        # Write vertex normals (vn)
        if vn is not None:
            for vni in vn:
                f_out.write("vn {:.6f} {:.6f} {:.6f}\n".format(vni[0], vni[1], vni[2]))

        # Specify material before face data
        if material_name is not None:
            f_out.write("usemtl " + material_name + "\n")

        # Write faces; standard format: "f v1/vt1/vn1 v2/vt2/vn2 v3/vt3/vn3"
        num_faces = f.shape[0]
        for i in range(num_faces):
            face_line = "f"
            # Per-vertex indices for this face
            for j in range(f.shape[1]):
                # vertex index (1-based)
                vi = int(f[i, j]) + 1
                
                # texture coordinate index (optional)
                vt_str = ""
                if vt is not None and fvt is not None:
                    vt_idx = int(fvt[i, j]) + 1
                    vt_str = str(vt_idx)
                else:
                    vt_str = ""
                
                # normal index (optional)
                vn_str = ""
                if vn is not None and fvn is not None:
                    vn_idx = int(fvn[i, j]) + 1
                    vn_str = str(vn_idx)
                else:
                    vn_str = ""
                
                # Build face element string:
                # all three present: "v/vt/vn"
                # vt only: "v/vt"
                # vn only: "v//vn"
                # neither: "v"
                if vt_str and vn_str:
                    face_line += " {}/{}/{}".format(vi, vt_str, vn_str)
                elif vt_str:
                    face_line += " {}/{}".format(vi, vt_str)
                elif vn_str:
                    face_line += " {0}//{1}".format(vi, vn_str)
                else:
                    face_line += " {}".format(vi)
            face_line += "\n"
            f_out.write(face_line)

def write_obj(V, F, UV, N, FUV, FN, dst_mesh_path, mtl_file_path, img_file_path):
    obj_save_path = dst_mesh_path

    if mtl_file_path is not None and img_file_path is not None:
        mtl_filename = os.path.basename(dst_mesh_path)[:-4] + ".mtl"
        material_name = os.path.basename(img_file_path).split('.')[0]
    else:
        mtl_filename = None
        material_name = None
    write_obj_full(obj_save_path, V, F, vt=UV, fvt=FUV, vn=N, fvn=FN,
                    mtl_filename=mtl_filename, material_name=material_name)
    print("OBJ saved:", dst_mesh_path)

    if mtl_file_path is not None and img_file_path is not None:
        mtl_save_path = os.path.join(os.path.dirname(dst_mesh_path), mtl_filename)
        img_save_path = os.path.join(os.path.dirname(dst_mesh_path), os.path.basename(img_file_path))
        shutil.copy2(mtl_file_path, mtl_save_path)
        print("MTL saved:", mtl_save_path)
        shutil.copy2(img_file_path, img_save_path)
        print("IMG saved:", img_save_path)

def load_mesh(mesh_path, mtl_path=None, tex_path=None):
    try:
        if mesh_path.suffix == ".obj":
        # if mesh_path.endswith(".obj"):
            v, uv, n, f, fuv, fn = igl.read_obj(str(mesh_path))
        elif mesh_path.suffix == ".ply":
        # elif mesh_path.endswith(".ply"):
            v, f = igl.read_triangle_mesh(str(mesh_path))
            uv = None
            fuv = None
    except Exception as e:
        raise RuntimeError(f"{e}")
    if v is None: RuntimeError("V is None")
    if f is None: RuntimeError("F is None")
    if uv is None or fuv is None: has_texture = False
    elif mtl_path is None or tex_path is None: has_texture = False
    else: has_texture = True

    if has_texture:
        try:
            texture_image = Image.open(tex_path)
            texture_image_np = np.array(texture_image) / 255.0
            texture_image_np = np.flipud(texture_image_np)
        except Exception as e:
            raise RuntimeError(f"Failed to load texture image: {e}")
    else: texture_image_np = None
    
    return v, f, uv, fuv, has_texture, texture_image_np
        
def read_image_rgb(file_path, bg_color=(1, 1, 1), resize=None):
    # Load image unchanged (will have shape H×W, H×W×3, or H×W×4)
    img = cv2.imread(file_path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(f"Could not load image: {file_path}")
    
    if resize is not None:
        img = cv2.resize(img, resize, interpolation=cv2.INTER_LINEAR)

    # Convert to float32 in [0,1]
    img = img.astype(np.float32) / 255.0

    h, w = img.shape[:2]
    # Prepare background
    bg = np.ones((h, w, 3), dtype=np.float32)
    bg[..., 0] *= bg_color[0]
    bg[..., 1] *= bg_color[1]
    bg[..., 2] *= bg_color[2]

    if img.ndim == 2:
        # Grayscale → replicate to 3 channels
        img_rgb = np.stack([img, img, img], axis=-1)
    else:
        c = img.shape[2]
        if c == 3:
            # BGR → RGB
            img_rgb = img[..., ::-1]
        elif c == 4:
            # BGRA → split channels
            b, g, r, a = cv2.split(img)
            rgb = np.stack([r, g, b], axis=-1)       # H×W×3
            alpha = a[..., np.newaxis]               # H×W×1
            # Alpha blend over background
            img_rgb = alpha * rgb + (1 - alpha) * bg
        else:
            raise ValueError(f"Unsupported number of channels: {c}")

    # Ensure float32 dtype and clamp to [0,1]
    img_rgb = np.clip(img_rgb, 0.0, 1.0).astype(np.float32)
    return img_rgb

def write_face_color_ply(filename, verts, faces, face_colors):
    verts_np = verts if isinstance(verts, np.ndarray) else verts.squeeze().detach().cpu().numpy()
    faces_np = faces if isinstance(faces, np.ndarray) else faces.squeeze().detach().cpu().numpy()
    face_colors_np = face_colors if isinstance(face_colors, np.ndarray) else face_colors.squeeze().detach().cpu().numpy()
    
    if len(face_colors.shape) == 1:
        # Map scalar function to RGB colors
        cmap = plt.get_cmap('viridis')
        face_colors_norm = (face_colors_np - face_colors_np.min()) / (face_colors_np.max() - face_colors_np.min())
        rgba = cmap(face_colors_norm)                        # shape (F,4)
        face_colors_np = rgba[:, :3]

    face_colors_np = np.clip(face_colors_np, 0.0, 1.0)  # Ensure colors are in [0,1]

    # Log means as face colors
    mesh_mean = trimesh.Trimesh(
        vertices=verts_np,        # (V,3) float
        faces=faces_np,           # (F,3) int
        face_colors=(face_colors_np*255).astype(np.uint8),  # (F,3) or (F,4) uint8
        process=False
    )

    ## N-gon -> triangles
    # from trimesh.remesh import subdivide_to_size

    # # 2) Triangulate and return original face indices
    # verts, faces, face_index = subdivide_to_size(
    #     mesh_mean.vertices,
    #     mesh_mean.faces,
    #     max_edge=0.1,
    #     max_iter=10,
    #     return_index=True
    # )

    # # 3) Build new face_colors array
    # #    mesh.visual.face_colors is an (m,4) RGBA array
    # new_face_colors = mesh_mean.visual.face_colors[face_index]

    # # 4) Create fully triangulated PLY mesh
    # mesh_mean = trimesh.Trimesh(
    #     vertices=verts,
    #     faces=faces,
    #     face_colors=new_face_colors,
    #     process=False
    # )

    mesh_mean.export(filename)

def write_vertex_color_ply(filename, verts, faces, vertex_colors):
    verts_np = verts if isinstance(verts, np.ndarray) else verts.squeeze().detach().cpu().numpy()
    faces_np = faces if isinstance(faces, np.ndarray) else faces.squeeze().detach().cpu().numpy()
    vertex_colors_np = vertex_colors if isinstance(vertex_colors, np.ndarray) else vertex_colors.squeeze().detach().cpu().numpy()
    
    if len(vertex_colors_np.shape) == 1:
        # Map scalar function to RGB colors
        cmap = plt.get_cmap('viridis')
        vertex_colors_norm = (vertex_colors_np - vertex_colors_np.min()) / (vertex_colors_np.max() - vertex_colors_np.min())
        rgba = cmap(vertex_colors_norm)                        # shape (V,4)
        vertex_colors_np = rgba[:, :3]

    vertex_colors_np = np.clip(vertex_colors_np, 0.0, 1.0)  # Ensure colors are in [0,1]

    # Log means as vertex colors
    mesh_mean = trimesh.Trimesh(
        vertices=verts_np,        # (V,3) float
        faces=faces_np,           # (F,3) int
        vertex_colors=(vertex_colors_np*255).astype(np.uint8),  # (V,3) or (V,4) uint8
        process=False
    )
    mesh_mean.export(filename)


def write_json(path: Path, obj: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)