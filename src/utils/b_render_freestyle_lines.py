import bpy
import sys
import math
import argparse
from mathutils import Vector, Matrix
import numpy as np
import os

# -------------------------
# Arg parsing
# -------------------------
def parse_args():
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1:]
    else:
        argv = []

    p = argparse.ArgumentParser(description="Freestyle edge-only render with transparent background (orthographic camera).")
    p.add_argument("--ply", required=True, help="Input PLY mesh path")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--edge-indices", help="Comma-separated edge indices (0-based)")
    g.add_argument("--edges-file", help="NPY file listing edge indices")
    p.add_argument("--view-mtx", required=True, help="Path to NPY file containing 4x4 view-projection matrix")
    p.add_argument("--cam-param-path", required=True, help="Path to text file containing camera parameters")
    p.add_argument("--res", type=int, required=True, help="Square resolution (res x res)")
    p.add_argument("--line-color", required=True, help="RGB uint8, e.g., 0,0,0")
    p.add_argument("--thickness", type=float, required=True, help="Line thickness in pixels (Freestyle)")
    p.add_argument("--out", required=True, help="Output PNG path")
    args = p.parse_args(argv)

    # parse edge pairs
    arr = np.load(args.edges_file)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError("edge-verts-npy must be a (N,2) array of int vertex indices")
    edge_pairs = [(int(u), int(v)) for u, v in arr.tolist()]

    # parse line color
    line_rgb = tuple(int(c) for c in args.line_color.replace(" ", "").split(","))
    if len(line_rgb) != 3 or any((c < 0 or c > 255) for c in line_rgb):
        raise ValueError("line-color must be 'r,g,b' with 0-255 each")
    def srgb_to_linear(c):
        return c/12.92 if c <= 0.04045 else ((c+0.055)/1.055) ** 2.4
    line_rgb = tuple([srgb_to_linear(c/255.0) for c in line_rgb])

    # load view-projection matrix
    view_mtx = np.load(args.view_mtx)
    if view_mtx.shape != (4,4):
        raise ValueError("--viewproj must be a (4,4) matrix")
    
    scale, cx, cy = np.loadtxt(args.cam_param_path, dtype=np.float32)

    params = {
        "ply": args.ply,
        "edge_pairs": edge_pairs,
        "res": args.res,
        "line_color": line_rgb,
        "thickness": args.thickness,
        "out": args.out,
        "view_mtx": view_mtx,
        "ortho_scale": scale,
    }
    return params

# -------------------------
# Utility
# -------------------------
def clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    # Ensure at least one collection
    if not bpy.data.collections:
        bpy.data.collections.new("Collection")
    # Set engine to EEVEE (Freestyle works with EEVEE/Cycles via View Layer)
    # bpy.context.scene.render.engine = 'BLENDER_EEVEE_NEXT'
    bpy.context.scene.render.engine = 'CYCLES'

def import_ply(path):
    bpy.ops.wm.ply_import(filepath=path)
    # Assume the last imported object is our mesh
    obj = bpy.context.selected_objects[-1]
    # # Y-up to Z-up
    # obj.rotation_euler[0] = math.radians(90)
    # obj.rotation_euler[2] = math.radians(-90)
    return obj

def look_at_rotation(from_loc: Vector, to_loc: Vector, up: Vector = Vector((0,0,1))) -> Matrix:
    # Build rotation matrix so camera -Z looks at target (Blender camera looks along -Z)
    forward = (to_loc - from_loc).normalized()
    # Camera local -Z aims at forward -> so camera's Z axis points opposite
    z_axis = -forward
    x_axis = up.cross(z_axis)
    if x_axis.length < 1e-6:
        # up parallel to viewing dir; pick different up
        up = Vector((0,1,0))
        x_axis = up.cross(z_axis)
    x_axis.normalize()
    y_axis = z_axis.cross(x_axis).normalized()
    rot = Matrix((
        (x_axis.x, y_axis.x, z_axis.x, 0.0),
        (x_axis.y, y_axis.y, z_axis.y, 0.0),
        (x_axis.z, y_axis.z, z_axis.z, 0.0),
        (0.0,      0.0,      0.0,      1.0)
    ))
    return rot

def setup_camera(params):
    """
    Setup a Blender orthographic camera from OpenGL-style view matrix.

    Args:
        params (dict): {
            "ortho_scale": float,
            "view_mtx": np.ndarray (4x4, world→camera in OpenGL coords),
            "cx": float (optional),
            "cy": float (optional),
        }
    """
    # --- 1. Create camera data ---
    cam_data = bpy.data.cameras.new("OrthoCamera")
    cam_data.type = 'ORTHO'
    cam_data.ortho_scale = float(params["ortho_scale"])
    cam_data.clip_start = 0.1
    cam_data.clip_end   = 2.0

    # --- 2. Create object ---
    cam_obj = bpy.data.objects.new("OrthoCamera", cam_data)
    bpy.context.scene.collection.objects.link(cam_obj)

    # --- 3. Load view matrix (OpenGL world→camera) ---
    view_np = params["view_mtx"]
    if not (isinstance(view_np, np.ndarray) and view_np.shape == (4,4)):
        raise ValueError("params['view_mtx'] must be a numpy array of shape (4,4)")
    view_mat = Matrix(view_np.tolist())

    # --- 4. Convert to Blender world matrix ---
    # Blender wants camera→world, so invert
    world_mat = view_mat.inverted()

    # --- 5. Assign transform ---
    cam_obj.matrix_world = world_mat
    bpy.context.scene.camera = cam_obj

    # --- 6. Debug print ---
    loc = cam_obj.matrix_world.to_translation()
    eul = cam_obj.matrix_world.to_euler('XYZ')
    rot_deg = tuple(round(math.degrees(a), 6) for a in eul)
    print(f"[Camera] location (world): ({loc.x:.6f}, {loc.y:.6f}, {loc.z:.6f})")
    print(f"[Camera] rotation_euler XYZ (deg): {rot_deg}")
    print(f"[Camera] ortho_scale: {cam_data.ortho_scale}")
    print(f"[Camera] shift_x, shift_y: {cam_data.shift_x}, {cam_data.shift_y}")

    return cam_obj

def make_surface_fully_transparent(obj):
    # Ensure the object has a single transparent material so that only Freestyle lines are visible
    mat = bpy.data.materials.new("FullyTransparent")
    mat.use_nodes = True
    nt = mat.node_tree
    for n in nt.nodes:
        nt.nodes.remove(n)
    # Alpha-only transparent material (Eevee)
    output = nt.nodes.new("ShaderNodeOutputMaterial")
    mix = nt.nodes.new("ShaderNodeMixShader")
    transp = nt.nodes.new("ShaderNodeBsdfTransparent")
    princ = nt.nodes.new("ShaderNodeBsdfPrincipled")
    princ.inputs["Alpha"].default_value = 0.0
    nt.links.new(princ.outputs["BSDF"], mix.inputs[1])
    nt.links.new(transp.outputs["BSDF"], mix.inputs[2])
    nt.links.new(mix.outputs["Shader"], output.inputs["Surface"])
    mix.inputs["Fac"].default_value = 1.0  # fully transparent

    mat.blend_method = 'BLEND'
    # mat.shadow_method = 'NONE'
    mat.use_backface_culling = False
    if hasattr(obj, "visible_shadow"):
        obj.visible_shadow = False

    # Assign
    obj.data.materials.clear()
    obj.data.materials.append(mat)
    if hasattr(obj, "visible_shadow"):
        obj.visible_shadow = False

def make_holdout(obj):
    mat = bpy.data.materials.new("HoldoutMaterial")
    mat.use_nodes = True
    nt = mat.node_tree
    for n in nt.nodes: 
        nt.nodes.remove(n)
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    hold = nt.nodes.new("ShaderNodeHoldout")
    nt.links.new(hold.outputs["Holdout"], out.inputs["Surface"])
    obj.data.materials.clear()
    obj.data.materials.append(mat)

def enable_freestyle_only(line_color, thickness_px):
    scene = bpy.context.scene
    # Transparent background
    scene.render.film_transparent = True
    bpy.context.scene.view_settings.view_transform = 'Standard'

    # Image format: RGBA PNG
    scene.render.image_settings.file_format = 'PNG'
    scene.render.image_settings.color_mode = 'RGBA'
    scene.render.image_settings.color_depth = '8'
    scene.render.use_freestyle = True
        
    # Freestyle settings
    fs_settings = bpy.context.view_layer.freestyle_settings
    if len(fs_settings.linesets) > 0:
        line_set = fs_settings.linesets[0]
        line_set.show_render = True
        # Additional options can be set here (e.g. select_silhouette)
        # fs_settings.crease_angle = 2.9
        # fs_settings.use_suggestive_contours = True
        line_set.select_by_edge_types = True
        line_set.select_silhouette = True
        line_set.select_border = False
        line_set.select_crease = False
        line_set.select_ridge_valley = False
        line_set.select_suggestive_contour = False
        line_set.select_contour = False
        line_set.select_edge_mark = True
        # Visibility: VISIBLE / HIDDEN / QDIST
        line_set.select_by_visibility = True
        line_set.visibility = 'VISIBLE'
    else:
        print("No freestyle linesets found.")

    # Linestyle settings
    my_linestyle = bpy.data.linestyles.new("MyLineStyle")
    my_linestyle.thickness = thickness_px
    my_linestyle.thickness_position = 'CENTER'
    my_linestyle.color = line_color
    line_set.linestyle = my_linestyle


def mark_freestyle_edges_by_vertex_pairs(obj, edge_pairs):
    mesh = obj.data
    # Blender's edge_keys stores each edge as a (min(u,v), max(u,v)) vertex pair
    ek2idx = {ek: i for i, ek in enumerate(mesh.edge_keys)}
    marked = 0
    for u, v in edge_pairs:
        if u == v:
            continue
        key = (u, v) if u < v else (v, u)
        i = ek2idx.get(key)
        if i is not None:
            mesh.edges[i].use_freestyle_mark = True
            marked += 1
    print(f"[Freestyle] marked {marked}/{len(edge_pairs)} edges by vertex pairs")

def center_and_fit(obj):
    # Move mesh to origin (use bounding box center)
    bpy.context.view_layer.update()
    # Compute bbox center
    bbox = [Vector(v) for v in obj.bound_box]
    center = sum(bbox, Vector()) / 8.0
    obj.location -= center

def main():
    params = parse_args()
    clear_scene()

    # Resolution
    bpy.context.scene.render.resolution_x = params["res"]
    bpy.context.scene.render.resolution_y = params["res"]
    bpy.context.scene.render.resolution_percentage = 100

    # Import mesh
    obj = import_ply(params["ply"])
    # Make surfaces invisible (transparent) so only Freestyle lines show up
    # make_surface_fully_transparent(obj)
    make_holdout(obj)

    # Mark selected edges
    mark_freestyle_edges_by_vertex_pairs(obj, params["edge_pairs"])

    # Camera
    setup_camera(params)

    # Freestyle config (edge marks only)
    enable_freestyle_only(params["line_color"], params["thickness"])

    # Output path
    bpy.context.scene.render.filepath = params["out"]

    # Render still
    bpy.ops.render.render(write_still=True)

if __name__ == "__main__":
    main()
