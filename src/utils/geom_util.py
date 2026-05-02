from pathlib import Path
import pymeshlab as ml
import os
import trimesh
import numpy as np

def mesh_cleanup(in_obj_path, out_obj_path, out_mtl_path):
    ms = ml.MeshSet()
    ms.load_new_mesh(in_obj_path)
    
    # Merge close vertices and triangulate
    ms.apply_filter('meshing_merge_close_vertices')
    ms.apply_filter('meshing_poly_to_tri')

    # Degenerate dissolve
    ms.apply_filter('meshing_remove_null_faces')              # zero-area faces
    ms.apply_filter('meshing_remove_t_vertices',
                    method='Edge Collapse', threshold=40, repeat=True)
    ms.apply_filter('meshing_remove_duplicate_faces')
    ms.apply_filter('meshing_remove_unreferenced_vertices')
    ms.apply_filter('meshing_poly_to_tri')

    # Rewrite obj and mtl
    ms.save_current_mesh(out_obj_path)
    default_mtl_name = os.path.basename(out_obj_path) + ".mtl" # default: "{name}.obj.mtl"
    if os.path.basename(out_mtl_path)[:-3] != default_mtl_name:
        # Modify obj file
        with open(out_obj_path, "r") as f:
            lines = f.readlines()
        with open(out_obj_path, "w") as f:
            for line in lines:
                if line.strip().startswith("mtllib "):
                    f.write(f"mtllib {default_mtl_name}\n")
                else:
                    f.write(line)

        # Rename mtl file
        if os.path.exists(out_mtl_path):
            os.remove(out_mtl_path)
        default_mtl_path = os.path.join(os.path.dirname(out_mtl_path), default_mtl_name)
        os.rename(default_mtl_path, out_mtl_path)

def mesh_to_triangle_soup(in_path, out_path):
    mesh = trimesh.load(str(in_path), process=False)

    faces = mesh.faces          # (F, 3)
    verts = mesh.vertices       # (V, 3)
    fcolors = mesh.visual.face_colors[:, :3]  # (F, 3)

    new_vertices = []
    new_faces = []
    new_colors = []

    for f_idx, face in enumerate(faces):
        color = fcolors[f_idx]
        v_indices = []
        for vi in face:
            new_vertices.append(verts[vi])
            new_colors.append(color)
            v_indices.append(len(new_vertices) - 1)
        new_faces.append(v_indices)

    new_vertices = np.array(new_vertices)
    new_faces = np.array(new_faces)
    new_colors = np.array(new_colors)

    new_mesh = trimesh.Trimesh(vertices=new_vertices, faces=new_faces, process=False)
    new_mesh.visual.vertex_colors = new_colors

    new_mesh.export(str(out_path))
    print(f"Exported to {out_path}")