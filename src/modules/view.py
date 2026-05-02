import numpy as np
import torch
import os
from PIL import Image
import cv2
from pathlib import Path
from typing import Union, Sequence

from utils.warp_util import warp_pts_with_flow, warp_image_with_flow


class View:
    def __init__(self, 
                 angle: float, 
                 img_path: Path = None,
                 mask_path: Path = None,
                 line_path: Path = None,
                 color_path: Path = None,
                 palette_path: Path = None,
                 flow_path: Path = None,
                 cam_param_path: Path = None,
                 res: float = None,
                 ortho_scale: float = 1.114,
                 ortho_trans: Union[torch.Tensor, np.ndarray, Sequence[float]] = [0.0, 0.0],
                 bg_color: Sequence[float] = (1.0, 1.0, 1.0),
                 device='cuda:0') -> None:
        self.device     : str = device
 
        # Orthographic camera parameters
        self.angle      : float = angle
        self.scale      : float = ortho_scale
        self.cx         : float = ortho_trans[0]
        self.cy         : float = ortho_trans[1]
        if cam_param_path is not None:
            cam_param = np.loadtxt(cam_param_path)
            if cam_param.ndim == 1 and cam_param.shape[0] == 3:
                self.scale = float(cam_param[0])
                self.cx    = float(cam_param[1])
                self.cy    = float(cam_param[2])

        self.up         : torch.tensor = torch.tensor([0, 1, 0], dtype=torch.float32, device=self.device)
        self.direction  : torch.tensor = self._calc_view_dir()
        self.view_mtx   : torch.tensor = self._calc_view_mtx()
        self.proj_mtx   : torch.tensor = self._ortho_proj_mtx()
        self.vp_mtx     : torch.tensor = self.proj_mtx @ self.view_mtx

        # Target image
        self.img_path   : Path = img_path
        self.mask_path  : Path = mask_path
        self.line_path  : Path = line_path
        self.color_path : Path = color_path
        self.palette_path: Path = palette_path
        self.id         : str = ""
        self.img_ori    : torch.tensor = None
        self.rgb        : torch.tensor = None
        self.mask       : torch.tensor = None
        self.line       : torch.tensor = None
        self.color      : torch.tensor = None
        self.palette    : torch.tensor = None
        self.label      : torch.tensor = None 
        self.H          : int = 0
        self.W          : int = 0
        if self.img_path is not None:
            self._read_image(img_path, mask_path, line_path, color_path, 
                            resize=(res, res) if res is not None else None,
                            bg_color=bg_color)
        self.res      : float = res if res is not None else max(self.H, self.W)

        self.flow       : torch.tensor = None 
        self._read_flow(flow_path)

    def _calc_view_dir(self):
        angle_rad = self.angle * np.pi / 180.0
        view_dir = torch.tensor([
            -np.sin(angle_rad),
            0.,
            -np.cos(angle_rad)
        ], device=self.device, dtype=torch.float32)
        return view_dir
    
    def _calc_view_mtx(self):
        view_dir = self.direction

        # OpenGL coordiante
        f = view_dir / torch.norm(view_dir) # forward
        up = self.up / torch.norm(self.up)  # up
        
        s = torch.cross(f, up, dim=0)              # right
        s = s / torch.norm(s)
        
        u = torch.cross(s, f, dim=0)               # real up (orthogonal to f and s)
        
        # Create view matrix (world to camera)
        view = torch.eye(4, device=self.device)
        view[0, :3] = s
        view[1, :3] = u
        view[2, :3] = -f

        # Move camera to back (t=-RC)
        R = view[:3, :3] # (3, 3)
        C = -view_dir.unsqueeze(1)# (3, 1) # camera position
        t = torch.matmul(R, C).squeeze(1) # (3, )
        view[:3, 3] = -t

        # Add for cx, cy
        # view[0, 3] -= self.cx * 2.0 / self.scale
        # view[1, 3] -= self.cy * 2.0 / self.scale
        view[0, 3] -= self.cx
        view[1, 3] -= self.cy

        return view

    def _ortho_proj_mtx(self, near=0.1, far=2.0):
        # OpenGL coordinate
        proj = torch.eye(4, device=self.device)
        proj[0, 0] = 2.0 / self.scale
        proj[1, 1] = -2.0 / self.scale # flip y axis for image coordinate

        # # Principal point offset
        # proj[0, 3] = -2.0 * self.cx / self.scale
        # proj[1, 3] = 2.0 * self.cy / self.scale

        proj[2, 2] = -2.0 / (far - near)
        proj[2, 3] = -(far + near) / (far - near)
        
        return proj
    
    # Approximate perspective camera parameters
    def approx_perspective_camera(self, 
                                  d: float = 100.0,
                                  near: float = 0.1,
                                  far: float = 2.0):
        ## View matrix
        f = self.direction / torch.norm(self.direction)   # (3,)
        up = self.up / torch.norm(self.up)                # (3,)

        s = torch.cross(f, up, dim=0)                     # right
        s = s / torch.norm(s)
        u = torch.cross(s, f, dim=0)                      # real up

        view_p = torch.eye(4, device=self.device, dtype=torch.float32)
        view_p[0, :3] = s
        view_p[1, :3] = -u  # y-flip
        view_p[2, :3] = f   # forward, toward +z (not -z)

        campos = (-f * d).to(torch.float32)     # (3,)

        # t = R * C
        R = view_p[:3, :3]                                    # (3,3)
        t = torch.matmul(R, campos.view(3, 1)).squeeze(1)     # (3,)

        view_p[:3, 3] = -t

        # Remove point shift from view but apply to intrinsic
        # view_p[0, 3] -= float(self.cx)
        # view_p[1, 3] -= float(self.cy)


        ## Intrinsic matrix (K: 3x3)
        # TODO: check cx, cy sign and scale, also the whole intrinsic matrix
        # fov = 2s / d, f = d / s (when d >> s, tangent approximation)
        # (cx, cy) in ortho -> (cx, cy) in perspective
        intrinsic_p = torch.eye(3, device=self.device, dtype=torch.float32)
        intrinsic_p[0, 0] = self.W * d / self.scale
        intrinsic_p[0, 2] = self.W / 2.0 - self.cx * (self.W / self.scale)
        intrinsic_p[1, 1] = self.H * d / self.scale
        intrinsic_p[1, 2] = self.H / 2.0 - self.cy * (self.H / self.scale)

        # ## Projection matrix
        # half_size = self.scale  # fov = 2s / d, f = d / s
        # d = float(camera_distance)

        # # tan(fov/2) = half_size / distance
        # tanfovx = half_size / d
        # tanfovy = half_size / d

        # proj_p = torch.zeros((4, 4), device=self.device, dtype=torch.float32)
        # proj_p[0, 0] = 1.0 / tanfovx
        # proj_p[1, 1] = 1.0 / tanfovy
        # proj_p[2, 2] = -(far + near) / (far - near)
        # proj_p[2, 3] = -(2.0 * far * near) / (far - near)
        # proj_p[3, 2] = -1.0

        return view_p, intrinsic_p

    
    def _read_image(self, img_path, mask_path=None, line_path=None, color_path=None,
                    bg_color=(1, 1, 1), resize=None):
        # Load image unchanged (will have shape H×W, H×W×3, or H×W×4)
        img_ori = cv2.imread(img_path, cv2.IMREAD_UNCHANGED)
        if img_ori is None:
            raise FileNotFoundError(f"Could not load image: {img_path}")
        img_ori = img_ori.astype(np.float32) / 255.0
        self.img_ori = img_ori
        
        if resize is not None:
            img = cv2.resize(img_ori, resize, interpolation=cv2.INTER_LINEAR)
        else:
            img = img_ori.copy()

        # Metadata
        h, w = img.shape[:2]
        self.H, self.W = h, w
        self.id = os.path.basename(img_path).split('.')[0]

        # Prepare background
        bg = np.ones((h, w, 3), dtype=np.float32)
        bg[..., 0] *= bg_color[0]
        bg[..., 1] *= bg_color[1]
        bg[..., 2] *= bg_color[2]

        if img.ndim == 2:
            # Grayscale → replicate to 3 channels
            img_rgb = np.stack([img, img, img], axis=-1)
            
        # Load rgb                                                                                
        c = img.shape[2]        
        if c == 3:
            # BGR → RGB
            b, g, r = cv2.split(img)
            img_rgb = np.stack([r, g, b], axis=-1)       # H×W×3
        elif c == 4:
            # BGRA → split channels
            b, g, r, mask = cv2.split(img)
            rgb = np.stack([r, g, b], axis=-1)       # H×W×3
            alpha = mask[..., np.newaxis]               # H×W×1
            # Alpha blend over background
            img_rgb = alpha * rgb + (1 - alpha) * bg
        else:
            raise ValueError(f"Unsupported number of channels: {c}")
        self.rgb = torch.from_numpy(img_rgb).permute(2,0,1).to(self.device, dtype=torch.float32)
        
        # Load mask
        if mask_path is not None:
            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            if mask is None:
                raise FileNotFoundError(f"Could not load mask image: {mask_path}")
            mask = cv2.resize(mask, (self.W, self.H), interpolation=cv2.INTER_LINEAR)
            mask = (mask > 127).astype(np.float32)
        elif c == 4:
            mask = img[:,:,3]
        else:
            mask = np.ones((self.H, self.W), dtype=np.float32)
        self.mask = torch.from_numpy(mask).to(self.device, dtype=torch.float32)

        # Load line mask
        if line_path is not None:
            line_img = cv2.imread(line_path, cv2.IMREAD_GRAYSCALE)
            if line_img is None:
                raise FileNotFoundError(f"Could not load line image: {line_path}")
            line_img = cv2.resize(line_img, (self.W, self.H), interpolation=cv2.INTER_LINEAR)
            line_mask = line_img.astype(np.float32)
        else:
            line_mask = np.zeros((self.H, self.W), dtype=np.float32)
        self.line = torch.from_numpy(line_mask).to(self.device, dtype=torch.float32)

        # Load color segmentation
        if color_path is not None:
            color_img = cv2.imread(color_path, cv2.IMREAD_UNCHANGED)
            color_img_alpha = color_img[:, :, 3] / 255.0 if color_img.shape[2] == 4 else np.ones((color_img.shape[0], color_img.shape[1]), dtype=np.float32)
            color_img = cv2.cvtColor(color_img[:,:,:3], cv2.COLOR_BGR2RGB)  
            if color_img is None:
                raise FileNotFoundError(f"Could not load color image: {color_path}")
            color_img = color_img.astype(np.float32) * color_img_alpha[...,np.newaxis] / 255.0
            color_img = cv2.resize(color_img, (self.W, self.H), interpolation=cv2.INTER_NEAREST)
            self.color = torch.from_numpy(color_img).permute(2,0,1).to(self.device, dtype=torch.float32)

            if self.palette_path is not None:
                palette = np.load(self.palette_path).astype(np.float32)
                if np.max(palette) > 1.0:  # range: [0, 255]
                    palette /= 255.0
                self.palette = torch.from_numpy(palette).to(self.device, dtype=torch.float32)
                label_img = np.zeros((self.H, self.W), dtype=np.int32)
                for i, color in enumerate(palette):
                    mask = np.all(np.abs(color_img - color) < 0.01, axis=-1)
                    label_img[mask] = i + 1  # Start from 1 for background
                self.label = torch.from_numpy(label_img).to(self.device, dtype=torch.int32)

                # Distance transform for color segmentation
                self.label_dt = torch.zeros((self.H, self.W, len(self.palette)), 
                                            dtype=torch.float32, device=self.device)
                for i in range(len(palette)):
                    mask = (label_img == i + 1).astype(np.uint8) * 255
                    # dt = np.clip(255 - cv2.distanceTransform(255 - mask, cv2.DIST_L2, 5), 0, 255) / 255.0
                    max_dist = 50
                    dist = cv2.distanceTransform(255 - mask, cv2.DIST_L2, 5).astype(np.float32)
                    dist = np.minimum(dist, max_dist)
                    dt = (max_dist - dist) / max_dist
                    self.label_dt[:,:,i] = torch.tensor(dt, dtype=torch.float32, device=self.device)
                    
        return img_rgb
    
    def _read_flow(self, flow_path):
        if flow_path is None:
            self.flow = torch.zeros((1, 2, self.H, self.W), dtype=torch.float32, device=self.device)
            self.warped = self.rgb  # No flow, so warped image is the same
            return
        
        flow = np.load(flow_path)
        h0, w0 = flow.shape[:2]
        h1, w1 = self.H, self.W

        if (h0, w0) != (h1, w1):
            flow = cv2.resize(flow, (self.W, self.H), interpolation=cv2.INTER_LINEAR)

            # 2) Rescale vector values: x-axis scales with width, y-axis with height
            scale_x = w1 / float(w0)
            scale_y = h1 / float(h0)
            flow[..., 0] *= scale_x
            flow[..., 1] *= scale_y
        
        # Convert to tensor and move to device
        flow_t = torch.tensor(flow, dtype=torch.float32, device=self.device)
        self.flow = flow_t.permute(2,0,1).unsqueeze(0)  # to match warp function input dim
        self.warped = warp_image_with_flow(self.rgb, self.flow)


    def update_camera(self, scale: float, tx: float, ty: float):
        """
        Update orthographic camera parameters and recompute matrices.

        Args:
            tx (float): translation in camera plane X direction
            ty (float): translation in camera plane Y direction
            scale (float): orthographic scale
        """
        # Update stored parameters
        if tx is not None:
            self.cx = float(tx)
        if ty is not None:
            self.cy = float(ty)
        if scale is not None:
            self.scale = float(scale)

        # Recompute matrices
        self.direction  = self._calc_view_dir()
        self.view_mtx   = self._calc_view_mtx()
        self.proj_mtx   = self._ortho_proj_mtx()
        self.vp_mtx     = self.proj_mtx @ self.view_mtx


    # @property
    # def warped(self):
    #     return warp_image_with_flow(self.rgb, self.flow)

    @property
    def rgba(self):
        return torch.cat([self.rgb, self.mask.unsqueeze(0)], dim=0)
    
    @staticmethod
    def warp(img, flow, interp_mode='bilinear'):
        return warp_image_with_flow(img, flow, interp_mode=interp_mode)
    
    def warp_pts(self, pts, flow=None, interp_mode='bilinear'):
        """
        pts: (N, 2) tensor of points to warp
        flow: (H, W, 2) tensor of flow vectors
        """
        return warp_pts_with_flow(pts, flow if flow is not None else self.flow,
                                  interp_mode=interp_mode)
    
    def visible_faces(self, verts, faces, res=1024, glctx=None):
        """
        verts: (V, 3) tensor of vertices
        faces: (F, 3) tensor of face indices
        Returns a mask of visible faces.
        """
        import nvdiffrast.torch as dr
        if glctx is None:
            glctx = dr.RasterizeCudaContext()
        # Project vertices to image plane
        verts_h = torch.cat([verts, torch.ones((verts.shape[0], 1), device=self.device)], dim=-1)
        clip = torch.matmul(verts_h, self.vp_mtx.t())[None, ...]  # (1, V, 4)
        rast, _ = dr.rasterize(glctx, clip, faces, resolution=[res, res])
        faceid_map = rast[...,3].long().view(-1)   # (H*W,)
        vis_ids = torch.unique(faceid_map)
        vis_ids = vis_ids[vis_ids>0] - 1

        # Create a mask for visible faces
        vis_mask = torch.zeros(faces.shape[0], dtype=torch.float32, device=self.device)
        vis_mask[vis_ids] = 1.0  # (F,)

        return vis_mask

