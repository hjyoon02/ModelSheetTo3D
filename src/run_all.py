from __future__ import annotations
import os, json, time, logging, shutil
from pathlib import Path
from typing import Dict, Any, List, Callable

from utils.io_util import write_json
from utils.geom_util import mesh_cleanup
from config import DATA_ROOT, RESULT_ROOT

from stages.mesh_deform import run_mesh_deform
from stages.resize_image import run_resize_image
from stages.segment_image import run_segment_image
from stages.warp_image import run_warp_image
from stages.lift_decal import run_lift_decal
from stages.face_color_assign import run_face_color_assign
from stages.refine_boundary import run_boundary_refine
from stages.stylized_render import run_stylized_render

import sys
sys.path.append(".")
sys.path.append("..")

def stage_done(stage_name: str, path_dict: Dict[str, Path]) -> bool:
    if stage_name == "mesh_deform":
        return (
            path_dict['deformed_mesh_path'].exists()
            and (path_dict['rendering_dir'] / "000.png").exists()
        )
    elif stage_name == "resize_image":
        return (path_dict['resized_img_dir'] / "000.png").exists()
    elif stage_name == "segment_image":
        return (path_dict['resized_color_dir'] / "000.png").exists()
    elif stage_name == "warp_image":
        return (path_dict['flow_dir'] / "000.npy").exists()
    elif stage_name == "lift_decal":
        return (path_dict['decal_pcd_path']).exists()
    elif stage_name == "face_color_assign":
        return path_dict['colored_mesh_path'].exists()
    elif stage_name == "boundary_refine":
        return path_dict['colored_mesh_refine_path'].exists()
    elif stage_name == "stylized_render":
        return (path_dict['stylized_rendering_dir'] / "000.png").exists()
    return False

def run_pipeline(
    dataset: str,
    data_root: Path,
    result_root: Path,
    start_stage: str | None,
    num: int,
    res: int,
    *,
    blender_exe: Path = Path("/usr/local/bin/blender"),
    skip_existing: bool = False,
    process_mesh: bool = False,
    seed: int | None = None,
    log_level: int = logging.INFO,
) -> bool:
    # Make paths
    name = f"{num:03d}"
    data_dir = data_root / dataset / name

    result_dir = result_root / dataset / name #(name + "_abl")
    log_dir = result_dir / "log"
    log_dir.mkdir(parents=True, exist_ok=True)
    path_dict = {
        'data_dir': data_dir, 
        'result_dir': result_dir,
        'log_dir': log_dir,

        # Input
        'img_ori_dir': data_dir / "drawing_ori",
        'line_ori_dir': data_dir / "line_ori", # from informative-drawings
        'decal_mask_dir': data_dir / "decal", # from user annotation
        'mesh_dir': data_dir / "TRELLIS",
        'mesh_path': data_dir / "TRELLIS" / f"{name}.obj",
        'mesh_mtl_path': data_dir / "TRELLIS" / "material.mtl",
        'mesh_tex_path': data_dir / "TRELLIS" / "material_0.png",
        'view_txt': data_dir / "view.txt",

        # Mesh deformation
        'deformed_mesh_dir': result_dir / "deformed_mesh",
        'deformed_mesh_path': result_dir / "deformed_mesh" / f"{name}.obj",
        'deformed_subdiv_mesh_path': result_dir / "deformed_mesh" / f"{name}_subdiv.obj",
        'deformed_mesh_mtl_path': result_dir / "deformed_mesh" / "material.mtl",
        'deformed_mesh_tex_path': result_dir / "deformed_mesh" / "material_0.png",
        'rendering_dir': result_dir / f"rendering_{res}",
        'cam_param_dir': result_dir / "cam_param",

        # Original image processing
        'img_dir': result_dir / "drawing",
        'mask_dir': result_dir / "mask",
        'line_dir': result_dir / "line",
        'color_dir': result_dir / "color",
        'palette_dir': result_dir / "palette",

        # Resized image processing
        'resized_img_dir': result_dir / f"drawing_{res}",
        'resized_line_dir': result_dir / f"line_{res}",
        'resized_color_dir': result_dir / f"color_{res}",
        'flow_dir': result_dir / "flow",
        'layer_dir': result_dir / f"layer_{res}", # only for visualization
        'seg_dir': result_dir / f"seg",

        # Mesh coloring
        'colored_mesh_dir': result_dir / "colored_mesh",
        'colored_mesh_path': result_dir / "colored_mesh" / f"{name}.ply",
        'colored_mesh_refine_path': result_dir / "colored_mesh" / f"{name}_refine.ply",
        'color_boundary_edges_path': result_dir / "colored_mesh" / "color_boundary_edges.npy",
        'decal_dir': result_dir / "decal",
        'decal_pcd_path': result_dir / "decal" / "decal.ply",
        # 'final_mesh_dir': result_dir / "final_mesh",
        # 'final_rendering_dir': result_dir / f"final_rendering_{res}",
        'stylized_rendering_dir': result_dir / f"stylized_rendering",

        # Rendering
        # 'blender_exe_path': Path("/usr/local/bin/blender"),
        'blender_exe_path': blender_exe,
        'blender_script_path': Path(__file__).parent / "utils" / "b_render_freestyle_lines.py",
    }

    # Log meta
    run_meta = {
        "dataset": dataset,
        "num": num,
        "res": res,
        "run_dir": result_dir.as_posix(),
        "start_time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "seed": seed,
        "env": {
            "PYTHONPATH": os.environ.get("PYTHONPATH"),
        },
    }
    write_json(log_dir / "run_meta.json", run_meta)

    # Copy input files
    data_dir_list = ['img_ori_dir', 'line_ori_dir', 'decal_mask_dir', 'mesh_dir']
    (path_dict['result_dir'] / "input").mkdir(parents=True, exist_ok=True)
    for dirname in data_dir_list:
        target_dir = path_dict[dirname]
        shutil.copytree(target_dir, path_dict['result_dir'] / "input" / target_dir.name, dirs_exist_ok=True)
        path_dict[dirname] = path_dict['result_dir'] / "input" / target_dir.name
    shutil.copy2(path_dict["view_txt"], path_dict['result_dir'] / "input" / "view.txt")
    path_dict["view_txt"] = path_dict['result_dir'] / "input" / "view.txt"
    path_dict['mesh_path'] = path_dict["mesh_dir"] / f"{name}.obj"
    path_dict['mesh_mtl_path'] = path_dict["mesh_dir"] / f"{name}.mtl"
    path_dict['mesh_tex_path'] = path_dict["mesh_dir"] / "material_0.png"

    if process_mesh:
        mesh_cleanup(in_obj_path = path_dict['mesh_path'].as_posix(),
                     out_obj_path = path_dict['mesh_path'].as_posix(),
                     out_mtl_path = path_dict['mesh_mtl_path'].as_posix(),
                     )


    # Stage parameters
    pad = 32
    stages = [
        {
            "name": "resize_image",
            "func": run_resize_image,
            "params": {
                "res": res,
                "padding": pad,
                "line_thickness": 3,
                "denoise_kernel_size": 5
            }
        },
        {
            "name": "mesh_deform",
            "func": run_mesh_deform,
            "params": {
                "render_res": 256,  # rendering resolution
                "save_res": res, # for render_dir images
                "n_iter": 100, # default 100 / -1 for ablation
                "lr": 1e-2,
                "lr_ramp": 0.5,
                "w_mask": 1.0,
                "w_color": 1.0,
            }
        },
        {
            "name": "segment_image",
            "func": run_segment_image,
            "params": {
                "min_cluster_size": 200,
                "merge_thresh": 10,
                "res": res,
                "pad": pad,
                "graphcut_smooth_weight": 1,
                'decal_expand_size': 3,
                'decal_blur_size': 7,
            }
        },
        {
            "name": "warp_image",
            "func": run_warp_image,
            "params": {
                "res": res,
                "n_iter": 500,
                "lr": 1e-4,
            }
        },
        {
            "name": "face_color_assign",
            "func": run_face_color_assign,
            "params": {
                "res": res,
            }
        },
        {
            "name": "lift_decal",
            "func": run_lift_decal,
            "params": {
                "res": res,
            }
        },
        {
            "name": "boundary_refine",
            "func": run_boundary_refine,
            "params": {
                "min_cluster": 20, #10
                "iter_label_smooth": 10, #10
                "iter_edge_smooth": 5, #5
                "alpha_edge_smooth": 0.5,
            }
        },
        {
            "name": "stylized_render",
            "func": run_stylized_render,
            "params": {
                "res": res,
                "line_thickness": 5, # 3 or 5
            }
        },
    ]

    # Remove skipped stages
    start_idx = 0
    if start_stage is not None:
        for stage in stages:
            stage_name = stage["name"]
            if stage_name != start_stage:
                if not stage_done(stage_name, path_dict):
                    print(f"Error! stage {stage_name} is not done.")
                    return False
                else:
                    print(f"Skip stage: {stage_name}")
                    start_idx += 1
            else: break

    # Run stages
    for stage in stages[start_idx:]:
        stage_name = stage["name"]
        run_stage = stage["func"]
        params = stage["params"]
        run_meta[stage_name] = {
            "start_time": time.strftime("%Y-%m-%d %H:%M:%S"),
            "params": params,
        }
        if skip_existing and stage_done(stage_name, path_dict):
            pass
        else:
            if not run_stage(path_dict, params, seed=seed, log_level=log_level):
                return False
        run_meta[stage_name]["end_time"] = time.strftime("%Y-%m-%d %H:%M:%S")


    # Log meta
    run_meta["end_time"] = time.strftime("%Y-%m-%d %H:%M:%S")
    write_json(log_dir / "run_meta.json", run_meta)

    return True

# ---- CLI ----
def parse_args():
    import argparse
    parser = argparse.ArgumentParser(description="Sequential pipeline runner")
    parser.add_argument("--dataset", type=str, default="ModelSheets")
    parser.add_argument("--data_root", type=Path, default=DATA_ROOT)
    parser.add_argument("--result_root", type=Path, default=RESULT_ROOT)
    parser.add_argument("--blender_exe", type=Path, default=Path("/usr/local/bin/blender"))
    parser.add_argument("--start_stage", type=str, default=None)
    parser.add_argument("--num", type=int, required=True)
    parser.add_argument("--res", type=int, default=1024)
    parser.add_argument("--skip_existing", action="store_true")
    parser.add_argument("--process_mesh", action="store_true", default=True)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--log_level", type=str, default="INFO", choices=["DEBUG","INFO","WARNING","ERROR"])
    return parser.parse_args()

def main():
    args = parse_args()
    log_level = getattr(logging, args.log_level.upper(), logging.INFO)
    success = run_pipeline(
        dataset=args.dataset,
        data_root=args.data_root,
        result_root=args.result_root,
        start_stage=args.start_stage,
        num=args.num,
        res=args.res,
        blender_exe=args.blender_exe,
        skip_existing=args.skip_existing,
        process_mesh=args.process_mesh,
        seed=args.seed,
        log_level=log_level,
    )
    print("Success:", success)

if __name__ == "__main__":
    main()
