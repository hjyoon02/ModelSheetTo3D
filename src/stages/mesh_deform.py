import logging
from pathlib import Path
from typing import Dict, Any
import numpy as np
import shutil
from tqdm import tqdm
import igl
from PIL import Image
import imageio
import cv2

import torch
from pytorch3d.structures import Meshes
import torch.nn.functional as F

import nvdiffrast.torch as dr

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[2]))
sys.path.append("..")
from APAP.src.geometry.poisson_system import PoissonSystem
from APAP.src.utils.math_utils import (
    normalize_vs,
    quat_to_mat_torch,
)

from config import dtype, device
from modules.view import View

from utils.log_util import make_logger
from utils.math_util import normalize_vertices
from utils.math_util import compute_vertex_normals, vp_mtx_torch
from utils.io_util import write_obj, load_mesh
from utils.render_util import render, render_mask, render_mask_gray, render_cartoon
from utils.img_util import blend_by_alpha

def run_mesh_deform(
        path_dict: Dict[str, Path],
        params: Dict[str, Any],
        seed: int | None = None,
        log_level: int = logging.INFO,
) -> bool:
    # Load params
    res = params.get("render_res")
    save_res = params.get("save_res")
    n_iter = params.get("n_iter")
    lr = params.get("lr")
    lr_ramp = params.get("lr_ramp")
    w_mask = params.get("w_mask", 10.0)
    w_color = params.get("w_color", 1.0)
    
    # Log setup
    log_dir = path_dict['log_dir'] / "mesh_deform"
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = make_logger(log_dir / "log.txt", level=log_level)
    logger.info(f"Stage: mesh deformation")

    path_dict['deformed_mesh_dir'].mkdir(parents=True, exist_ok=True)
    path_dict['rendering_dir'].mkdir(parents=True, exist_ok=True)

    # Load views
    view_angles = np.loadtxt(path_dict['view_txt'].as_posix())
    views = []
    for i, ang in enumerate(view_angles):
        view = View(angle=ang,
                    img_path   = path_dict["resized_img_dir"] / f"{i:03d}.png",
                    line_path = path_dict["resized_line_dir"] / f"{i:03d}.png",
                    res=res)
        views.append(view)
        views.sort(key=lambda v: v.angle)  # Sort views by angle
    n_views = len(views)

    # Copy files for logging
    assert path_dict["mesh_path"].exists(), "Mesh file does not exist"
    shutil.copy2(path_dict["mesh_path"], log_dir / ("source" + path_dict["mesh_path"].suffix))
    if path_dict["mesh_mtl_path"].exists() and path_dict["mesh_tex_path"].exists():
        shutil.copy2(path_dict["mesh_mtl_path"], log_dir / path_dict["mesh_mtl_path"].name)
        shutil.copy2(path_dict["mesh_tex_path"], log_dir / path_dict["mesh_tex_path"].name)
    for view in views:
        shutil.copy2(view.img_path, log_dir / ("target_" + view.img_path.name))

    # Initialize modules
    glctx = dr.RasterizeCudaContext()
    view_mtxs = torch.stack([v.vp_mtx for v in views], dim=0)

    # Load source mesh
    v, f, uv, fuv, has_texture, texture_image_np = load_mesh(
        path_dict["mesh_path"],
        path_dict["mesh_mtl_path"],
        path_dict["mesh_tex_path"]
    )
    try:
        if path_dict["mesh_path"].suffix == ".obj":
            v, uv, n, f, fuv, fn = igl.read_obj(str(path_dict["mesh_path"]))
        elif path_dict["mesh_path"].suffix == ".ply":
            v, f = igl.read_triangle_mesh(str(path_dict["mesh_path"]))
            uv = None
            fuv = None
    except Exception as e:
        raise RuntimeError(f"Failed to read mesh file with igl: {e}")
    if v is None: RuntimeError("V is None")
    if f is None: RuntimeError("F is None")
    if uv is None or fuv is None: has_texture = False
    else: has_texture = True

    if has_texture:
        try:
            texture_image = Image.open(path_dict["mesh_tex_path"]).convert('RGB')
            texture_image_np = np.array(texture_image) / 255.0
            texture_image_np = np.flipud(texture_image_np)
        except Exception as e:
            raise RuntimeError(f"Failed to load texture image: {e}")
        
    # Normalize (1st)
    v, _, _ = normalize_vertices(v)

    # To GPU
    v_gpu = torch.tensor(v, dtype=dtype, device=device)
    f_gpu = torch.tensor(f, dtype=torch.int32, device=device)
    n_ori_gpu = compute_vertex_normals(v_gpu, f_gpu)
    if has_texture == True:
        uv_gpu = torch.tensor(uv, dtype=dtype, device=device)
        fuv_gpu = torch.tensor(fuv, dtype=torch.int32, device=device)
        tex_gpu = torch.from_numpy(texture_image_np.astype(np.float32)).cuda()
    else:
        uv_gpu = None
        fuv_gpu = None
        tex_gpu = None
    tar_masks_gpu = [view.mask for view in views] # (3, res, res)

    # Normalize (2nd)
    # v_gpu, _, _ = opt_scale_trans(v_gpu, f_gpu, view_mtxs, tar_masks_gpu, 
    #                               n_iter=n_iter_init, res=res)

    # Log initial mesh
    write_obj(v_gpu.detach().cpu().numpy(), f, uv,
                n_ori_gpu.detach().cpu().numpy(),
                fuv, None, 
                log_dir /  "_init.obj",
                path_dict["mesh_mtl_path"],
                path_dict["mesh_tex_path"]
    )


    ######################################
    ### --- CAMERA RIGID ALIGNMENT --- ###
    ######################################
    # Optimization setting
    directions = torch.stack([view.direction for view in views], dim=0)  # (n_views, 3)
    scales = torch.ones((n_views,), dtype=dtype, device=device, requires_grad=True)
    trans = torch.zeros((n_views, 2), dtype=dtype, device=device, requires_grad=True)
    optim = torch.optim.Adam([
        { "params": [scales], "lr": lr }, # range: [0.8, 1.2]
        { "params": [trans], "lr": lr }, # range: [-0.25, 0.25]
        ]
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(optim, lr_lambda=lambda x: lr_ramp**(float(x)/float(n_iter)))
    
    # Initialize
    # vp_mtxs = torch.stack([view.vp_mtx for view in views], dim=0)
    
    log_dir_2d = log_dir / "log_2d"
    log_dir_2d.mkdir(parents=True, exist_ok=True)

    # Log initial renders
    with torch.no_grad():
        for i, view in enumerate(views):
            rast, init_mask = render_mask(glctx, view.vp_mtx, v_gpu, f_gpu, save_res)
            _, init_img = render(glctx, view.vp_mtx, v_gpu, f_gpu, uv_gpu, fuv_gpu, tex_gpu, save_res,
                                bg_color=[1.0, 1.0, 1.0])
            init_mask = (init_mask.squeeze(0).detach().cpu().numpy() * 255.0).astype(np.uint8)
            npimg = init_img.squeeze(0).detach().cpu().numpy()
            npimg = np.clip((npimg * 255.0), 0, 255).astype(np.uint8)
            rgba = np.concatenate([npimg, init_mask[..., 0:1]], axis=2)
            init_img_pil = Image.fromarray(rgba).convert('RGBA')
            imageio.imwrite(log_dir_2d / f'init_{i}.png', init_img_pil)

    # Main optimization loop
    for it in range(n_iter):
        vp_mtxs = vp_mtx_torch(directions, scales, trans)

        # Image loss
        mask_loss = torch.tensor(0.0, device=device, dtype=dtype)
        color_loss = torch.tensor(0.0, device=device, dtype=dtype)

        view_masks = [view.mask for view in views]
        view_rgbs = [torch.permute(view.rgb, (1,2,0)) for view in views]
        for i, view in enumerate(views):
            mtx = vp_mtxs[i]

            # Silhouette loss
            rast, opt_mask = render_mask(glctx, mtx, v_gpu, f_gpu, res)
            mask_loss += torch.mean((opt_mask.squeeze(0)[:, :, 0] - view_masks[i]).abs())
            
            # Color loss
            _, opt_img = render(glctx, mtx, v_gpu, f_gpu, uv_gpu, fuv_gpu, tex_gpu, res,
                                bg_color=[1.0, 1.0, 1.0])
            color_loss += torch.mean((opt_img.squeeze(0) - view_rgbs[i]).abs())

            if log_level == logging.DEBUG and it % 10 == 0:
                with torch.no_grad():
                    if it == 0:
                        gt_mask = view_masks[i].detach().cpu().numpy()
                        gt_mask = np.clip((gt_mask * 255.0), 0, 255).astype(np.uint8)
                        imageio.imwrite(log_dir_2d / f'gt_mask_{i}.png', gt_mask)
                        gt_rgb = view_rgbs[i].detach().cpu().numpy()
                        gt_rgb = np.clip((gt_rgb * 255.0), 0, 255).astype(np.uint8)
                        imageio.imwrite(log_dir_2d / f'gt_rgb_{i}.png', gt_rgb)
                    opt_mask = (opt_mask.squeeze(0).detach().cpu().numpy() * 255.0).astype(np.uint8)
                    imageio.imwrite(log_dir_2d / f'opt_mask_{i}_{it}.png', opt_mask)
                    # if it == 0:
                    npimg = opt_img.squeeze(0).detach().cpu().numpy()
                    npimg = np.clip((npimg * 255.0), 0, 255).astype(np.uint8)
                    opt_img_pil = Image.fromarray(npimg).convert('RGB')
                    imageio.imwrite(log_dir_2d / f'opt_{i}_{it}.png', opt_img_pil)

        mask_loss = mask_loss / n_views
        color_loss = color_loss / n_views

        # loss = mask_loss + color_loss
        loss = mask_loss

        optim.zero_grad()
        loss.backward()
        optim.step()
        scheduler.step()
        logger.debug(
            "iter [{}/{}], "
            "mask_loss {:04.6f}, "
            "color_loss {:04.6f}"
            .format(it, n_iter, mask_loss.item(), color_loss.item())
        )

    # Final log
    with torch.no_grad():
        for i in range(n_views):
            logger.debug(f"view {i} - scale: {scales[i].item():.4f}, "
                f"trans: {trans[i]}")
    
    # Save as file
    with torch.no_grad():
        scales_np = scales.detach().cpu().numpy()
        trans_np = trans.detach().cpu().numpy()
        cam_param_dir = path_dict['cam_param_dir']
        cam_param_dir.mkdir(parents=True, exist_ok=True)
        for i, view in enumerate(views):
            cam_param = np.array([scales_np[i], trans_np[i][0], trans_np[i][1]], dtype=np.float32)
            view.update_camera(cam_param[0], cam_param[1], cam_param[2])
            np.savetxt(cam_param_dir / f"{view.id}.txt", cam_param)
            np.save(cam_param_dir / f"{view.id}_viewmtx.npy", view.view_mtx.cpu().numpy())

    # Log initial mesh
    write_obj(v_gpu.detach().cpu().numpy(), f, uv,
                n_ori_gpu.detach().cpu().numpy(),
                fuv, None, 
                log_dir /  "_rigid.obj",
                path_dict["mesh_mtl_path"],
                path_dict["mesh_tex_path"]
    )

    #########################################
    ### --- JACOBIAN MESH DEFORMATION --- ###
    #########################################
    # Preparation for Jacobian deformation
    # Initialize Poisson System
    anchor_inds = torch.tensor([0], dtype=torch.int32, device=device)
    anchor_pos = v_gpu[anchor_inds].clone().detach()

    poisson = PoissonSystem(
        v_gpu.detach(), f_gpu,
        device,
        train_J=True,
        anchor_inds=anchor_inds,
    )
    logger.debug("Initialized Poisson system")

    # Initialize auxiliary learnable parameters
    quat_field = torch.zeros(
        (f.shape[0], 4),
        dtype=torch.float64,
        device=device,
    )
    quat_field[:, 0] = 1.0  # identity rotation

    # Sobel filter kernels (3×3)
    sobel_x = torch.tensor([[-1,0,1],[-2,0,2],[-1,0,1]], dtype=dtype, device=device)
    sobel_y = sobel_x.t()
    sobel_x = sobel_x.view(1,1,3,3)
    sobel_y = sobel_y.view(1,1,3,3)

    # Optimization setting
    optim = torch.optim.Adam([poisson.J], lr=lr * 0.5)
    # optim = AdamUniform([poisson.J], lr=lr * 50)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optim, lr_lambda=lambda x: lr_ramp**(float(x)/float(n_iter)))

    # Initialize
    v_opt_gpu, _ = poisson.get_current_mesh(
        anchor_pos,
        trans_mats=quat_to_mat_torch(normalize_vs(quat_field)),
    )
    src_mesh = Meshes(verts=v_opt_gpu.unsqueeze(0), faces=f_gpu.unsqueeze(0))
    n_opt_gpu = compute_vertex_normals(src_mesh.verts_packed(), src_mesh.faces_packed())
    vp_mtxs = vp_mtx_torch(directions, scales, trans).detach()

    log_dir_3d = log_dir / "log_3d"
    log_dir_3d.mkdir(parents=True, exist_ok=True)

    gt_imgs = []
    for view in views:
        gt_img = blend_by_alpha(
                view.rgb.permute(1,2,0)[:,:,:3],
                torch.ones_like(view.rgb.permute(1,2,0))[:,:,:3],
                view.mask.unsqueeze(-1)
            )
        gt_imgs.append(gt_img)

    # Log initial renders
    with torch.no_grad():
        for i, view in enumerate(views):
            rast, init_mask = render_mask(glctx, view.vp_mtx, v_gpu, f_gpu, save_res)
            _, init_img = render(glctx, view.vp_mtx, v_gpu, f_gpu, uv_gpu, fuv_gpu, tex_gpu, save_res,
                                bg_color=[1.0, 1.0, 1.0])
            init_mask = (init_mask.squeeze(0).detach().cpu().numpy() * 255.0).astype(np.uint8)
            npimg = init_img.squeeze(0).detach().cpu().numpy()
            npimg = np.clip((npimg * 255.0), 0, 255).astype(np.uint8)
            rgba = np.concatenate([npimg, init_mask[..., 0:1]], axis=2)
            init_img_pil = Image.fromarray(rgba).convert('RGBA')
            imageio.imwrite(log_dir_3d / f'init_{i}.png', init_img_pil)

    # Main optimization loop
    for it in range(n_iter):
        v_opt_gpu, _ = poisson.get_current_mesh(
            anchor_pos,
            trans_mats=quat_to_mat_torch(normalize_vs(quat_field)),
        )
        src_mesh = Meshes(verts=v_opt_gpu.unsqueeze(0), faces=f_gpu.unsqueeze(0))
        n_opt_gpu = compute_vertex_normals(src_mesh.verts_packed(), src_mesh.faces_packed())

        # Image loss
        mask_loss = torch.tensor(0.0, device=device, dtype=dtype)
        # line_loss = torch.tensor(0.0, device=device, dtype=dtype)
        color_loss = torch.tensor(0.0, device=device, dtype=dtype)
        for i, view in enumerate(views):
            mtx = vp_mtxs[i]
            rast, opt_img = render(glctx, mtx, v_opt_gpu, f_gpu, uv_gpu, fuv_gpu, tex_gpu, res,
                                   bg_color=[1.0, 1.0, 1.0])
            # gt_img = blend_by_alpha(
            #     view.rgb.permute(1,2,0)[:,:,:3],
            #     torch.ones_like(view.rgb.permute(1,2,0))[:,:,:3],
            #     view.mask.unsqueeze(-1)
            # ) # TODO: move outside the loop
            color_loss += torch.mean(((gt_imgs[i] - opt_img.squeeze(0)) * view.mask.unsqueeze(-1)) ** 2)

            # # 2) Convert to grayscale
            # img = opt_img.squeeze(0).permute(2,0,1)  # (3,H,W)
            # gray = 0.2989*img[0] + 0.5870*img[1] + 0.1140*img[2]  # (H,W)
            # gray = gray.unsqueeze(0).unsqueeze(0)  # (1,1,H,W)

            # # 3) Compute Sobel edge map
            # gx = F.conv2d(gray, sobel_x, padding=1)
            # gy = F.conv2d(gray, sobel_y, padding=1)
            # edges = torch.sqrt(gx**2 + gy**2)  # (1,1,H,W)
            # edges = edges / (edges.max() + 1e-8) # normalize

            # # 4) Prepare target line map (0/1)
            # tgt = view.line.to(device)     # (H,W)
            # tgt = tgt.unsqueeze(0).unsqueeze(0)  # (1,1,H,W)

            # # 5) Line loss
            # line_loss = line_loss + F.mse_loss(edges, tgt)

            # Silhouette loss
            rast, opt_mask = render_mask(glctx, mtx, v_opt_gpu, f_gpu, res)
            mask_loss += torch.mean((opt_mask.squeeze(0)[:, :, 0] - view.mask) ** 2)

            if log_level == logging.DEBUG and it % 1 == 0:
                with torch.no_grad():
                    npimg = opt_img.squeeze(0).squeeze(0).detach().cpu().numpy()
                    # util.save_image(log_dir + '/' + f'opt_{i}_{it}.png', npimg)
                    npimg = np.clip((npimg * 255.0), 0, 255).astype(np.uint8)
                    opt_img_pil = Image.fromarray(npimg).convert('RGB')
                    imageio.imwrite(log_dir_3d / f'opt_{i}_{it}.png', opt_img_pil)
                    opt_mask = (opt_mask.squeeze(0).detach().cpu().numpy() * 255.0).astype(np.uint8)
                    imageio.imwrite(log_dir_3d / f'opt_mask_{i}_{it}.png', opt_mask)

            if it == 0:
                with torch.no_grad():
                    gt_line = view.line.detach().cpu().numpy()
                    gt_line = np.clip((gt_line * 255.0), 0, 255).astype(np.uint8)
                    gt_line_pil = Image.fromarray(gt_line).convert('RGB')
                    imageio.imwrite(log_dir_3d / f'gt_line_{i}.png', gt_line_pil)
                    gt_mask = view.mask.detach().cpu().numpy()
                    gt_mask = np.clip((gt_mask * 255.0), 0, 255).astype(np.uint8)
                    imageio.imwrite(log_dir_3d / f'gt_mask_{i}.png', gt_mask)
                    gt_img = blend_by_alpha(
                        view.rgb.permute(1,2,0)[:,:,:3],
                        torch.ones_like(view.rgb.permute(1,2,0))[:,:,:3],
                        view.mask.unsqueeze(-1)
                    ).detach().cpu().numpy()
                    gt_img = np.clip((gt_img * 255.0), 0, 255).astype(np.uint8)
                    gt_img_pil = Image.fromarray(gt_img).convert('RGB')
                    imageio.imwrite(log_dir_3d / f'gt_img_{i}.png', gt_img_pil)

        mask_loss = mask_loss / n_views
        # line_loss = line_loss / n_views * 1e-6 # need to modify line loss: not properly working now
        color_loss = color_loss / n_views
        # Normal consistency loss
        # normal_loss = (1 - torch.nn.functional.cosine_similarity(n_ori_gpu.squeeze(), n_opt_gpu, dim=-1, eps=1e-12)).mean()

        # loss = mask_loss + line_loss
        loss = w_mask * mask_loss + w_color * color_loss

        optim.zero_grad()
        loss.backward()
        optim.step()
        scheduler.step()
        logger.debug(""\
                    # +"[{}/{}] ".format(str(tar_idx).zfill(4), len(tar_models))\
                    # +"{}/{}, {}".format(tar_files[tar_idx].split("/")[-2], tar_files[tar_idx].split("/")[-1], mtd_name)\
                    +", iter [{}/{}]".format(it,n_iter)\
                    + ", color_loss {:04.6f}".format(color_loss.item())\
                    + ", mask_loss {:04.6f}".format(mask_loss.item())\
                    # + ", line_loss {:04.6f}".format(line_loss.item())\
                    # + ", normal_loss {:04.6f}".format(normal_loss.item())\
                    # + ", mass_mean_loss {:04.6f}".format(mass_mean_loss.item())\
                    # + ", mass_lap_loss {:04.6f}".format(mass_lap_loss.item())\
                )

        if log_level == logging.DEBUG and it % 10 == 0:
            with torch.no_grad():
                # rescale
                v_opt = v_opt_gpu.cpu().numpy()
                # v_opt *= scale_ori
                # v_opt += trans_ori[np.newaxis, :]

                write_obj(v_opt, f, uv,
                        n_opt_gpu.detach().cpu().numpy(),
                        fuv, None, 
                        log_dir_3d / f"iter_{it:04d}.obj",
                        path_dict["mesh_mtl_path"],
                        path_dict["mesh_tex_path"]
                )


    # rescale
    with torch.no_grad():
        v_opt = v_opt_gpu.cpu().numpy()
    # v_opt *= scale_ori
    # v_opt += trans_ori[np.newaxis, :]
        
    write_obj(v_opt, f, uv,
                n_opt_gpu.detach().cpu().numpy(),
                fuv, None, 
                log_dir / "result.obj",
                path_dict["mesh_mtl_path"],
                path_dict["mesh_tex_path"]
    )


    # Final log
    logger.info("Finished mesh deformation")

    # Log final renders
    with torch.no_grad():
        for i, view in enumerate(views):
            rast, mask = render_mask(glctx, view.vp_mtx, v_opt_gpu, f_gpu, save_res)
            _, img = render(glctx, view.vp_mtx, v_opt_gpu, f_gpu, uv_gpu, fuv_gpu, tex_gpu, save_res,
                                bg_color=[1.0, 1.0, 1.0])
            mask = (mask.squeeze(0).detach().cpu().numpy() * 255.0).astype(np.uint8)
            npimg = img.squeeze(0).detach().cpu().numpy()
            npimg = np.clip((npimg * 255.0), 0, 255).astype(np.uint8)
            rgba = np.concatenate([npimg, mask[..., 0:1]], axis=2)
            img_pil = Image.fromarray(rgba).convert('RGBA')
            imageio.imwrite(log_dir_3d / f'final_{i}.png', img_pil)

    # Save final mesh
    write_obj(v_opt, f, uv,
                n_opt_gpu.detach().cpu().numpy(),
                fuv, None, 
                path_dict["deformed_mesh_path"],
                path_dict["mesh_mtl_path"],
                path_dict["mesh_tex_path"]
    )

    # Save renderings
    with torch.no_grad():
        # v_opt_gpu = torch.tensor(v_opt, dtype=dtype, device=device)
        # src_mesh = Meshes(verts=v_opt_gpu.unsqueeze(0), faces=f_gpu.unsqueeze(0))
        # n_opt_gpu = compute_vertex_normals(src_mesh.verts_packed(), src_mesh.faces_packed())
        # vp_mtxs = vp_mtx_torch(directions, scales,
        
        for i, view in enumerate(views):
            _, opt_img = render(glctx, vp_mtxs[i], v_opt_gpu, f_gpu, uv_gpu, fuv_gpu, tex_gpu, 
                                save_res,
                                bg_color=[1.0, 1.0, 1.0])
            rgb = (opt_img.squeeze(0).detach().cpu().numpy() * 255.0).astype(np.uint8)
            _, opt_mask = render_mask(glctx, vp_mtxs[i], v_opt_gpu, f_gpu, save_res)
            alpha = (opt_mask.squeeze(0)[:,:,:1].detach().cpu().numpy() * 255.0).astype(np.uint8)
            rgba = np.concatenate([rgb, alpha], axis=2)
            img_pil = Image.fromarray(rgba)
            img_pil.save(path_dict["rendering_dir"] / f"{view.id}.png") # Unsorted filename

    return True