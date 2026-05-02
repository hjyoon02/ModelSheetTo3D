'''
This code is based on https://github.com/microsoft/TRELLIS/blob/main/example_multi_image.py.
'''

import os
import time
import glob

# os.environ['ATTN_BACKEND'] = 'xformers'   # Can be 'flash-attn' or 'xformers', default is 'flash-attn'
os.environ['SPCONV_ALGO'] = 'native'        # Can be 'native' or 'auto', default is 'auto'.
                                            # 'auto' is faster but will do benchmarking at the beginning.
                                            # Recommended to set to 'native' if run only once.

import numpy as np
import imageio
from PIL import Image
from trellis.pipelines import TrellisImageTo3DPipeline
from trellis.utils import render_utils, postprocessing_utils

# Load a pipeline from a model folder or a Hugging Face model hub.
pipeline = TrellisImageTo3DPipeline.from_pretrained("JeffreyXiang/TRELLIS-image-large")
pipeline.cuda()

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from dotenv import load_dotenv
load_dotenv()
from config import DATA_ROOT, RESULT_ROOT

result_root = str(RESULT_ROOT / "results_tmp")

for data_dir in glob.glob(str(DATA_ROOT / "ModelSheets/*/drawing_ori")):
    images = [
        Image.open(img) for img in glob.glob(os.path.join(data_dir, "0*.png"))
    ]
    # images = [images[0], images[1], images[4]]
    num = data_dir.split("/")[-2]
    result_dir = os.path.join(DATA_ROOT, "ModelSheets", num, "TRELLIS")
    os.makedirs(result_dir, exist_ok=True)

    t0 = time.time()


    # Run the pipeline
    outputs = pipeline.run_multi_image(
        images,
        seed=0,
        # Optional parameters
        sparse_structure_sampler_params={
            "steps": 24,
            "cfg_strength": 7.5,
        },
        slat_sampler_params={
            "steps": 24,
            "cfg_strength": 3,
        },
    )
    # outputs is a dictionary containing generated 3D assets in different formats:
    # - outputs['gaussian']: a list of 3D Gaussians
    # - outputs['radiance_field']: a list of radiance fields
    # - outputs['mesh']: a list of meshes

    # video_gs = render_utils.render_video(outputs['gaussian'][0])['color']
    # video_mesh = render_utils.render_video(outputs['mesh'][0])['normal']
    # video = [np.concatenate([frame_gs, frame_mesh], axis=1) for frame_gs, frame_mesh in zip(video_gs, video_mesh)]
    # imageio.mimsave("results/sample_multi.mp4", video, fps=30)

    t1 = time.time()

    # GLB files can be extracted from the outputs
    glb = postprocessing_utils.to_glb(
        outputs['gaussian'][0],
        outputs['mesh'][0],
        # Optional parameters
        simplify=0.95,          # Ratio of triangles to remove in the simplification process
        texture_size=1024,      # Size of the texture used for the GLB
    )
    glb.export(os.path.join(result_dir, f"{num}.obj"))
    t2 = time.time()

    # Save Gaussians as PLY files
    outputs['gaussian'][0].save_ply(os.path.join(result_dir, f"{num}.ply"))
    t3 = time.time()

    with open(os.path.join(result_dir, "time.txt"), "w") as f:
        f.write("3D generation: {}\n".format(t1-t0))
        f.write("Mesh export: {}\n".format(t2-t1))
        f.write("Gaussian export: {}\n".format(t3-t2))