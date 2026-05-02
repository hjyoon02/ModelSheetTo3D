# [ModelSheetTo3D] 3D Character Reconstruction from Hand-drawn Model Sheets

Official implementation of the following paper:

> **[3D Character Reconstruction from Hand-drawn Model Sheets (Eurographics 2026)](https://onlinelibrary.wiley.com/doi/full/10.1111/cgf.70323)**<br>
> [Hyejeong Yoon](https://hyejeong.me), [Wonjong Jang](https://wonjongg.me/), Yoonha Hwang, [Seungyong Lee](https://cg.postech.ac.kr/leesy/)

![teaser](assets/teaser.gif)
<sub>
Input image: ©LuigiL/DeviantArt, CC BY-NC-ND 3.0 License.
(https://www.deviantart.com/luigil/art/Leo-A-Frame-Model-Sheet-327488603)
</sub>

## Installation

Clone this repository with submodules:
```bash
git clone --recurse-submodules https://github.com/hjyoon02/ModelSheetTo3D.git
cd ModelSheetTo3D
```

Create a conda environment:
```bash
conda env create -f environment.yml
conda activate ModelSheetTo3D
```

### Tested Environment
- Docker image: `pytorch/pytorch:2.6.0-cuda12.6-cudnn9-devel`
- Blender: `4.3.2`
- GPU: NVIDIA GeForce RTX 4090

## Data Preparation
Due to the licenses of the source images, we provide URLs to the original images along with the preprocessing code.

### Download
- URLs to the original model sheets are in `data/urls.txt`.
- Download the images from the original sources.

### Image Segmentation
- Run the following command to get segmented images from the model sheet image.
  ```bash
  python src/preprocess_modelsheet.py --img_path {img_path} --num {data_num}
  ```
- A data root directory is created at `$DATA_DIR=data/ModelSheets/{data_num:03d}`.
- The segmented image files are saved in `$DATA_DIR/drawing_ori`.
- You may manually delete, add, or edit (crop, segment foreground) some image files. The image files must be numbered consecutively starting from `000.png` without any missing numbers.

### Initial View Angles
- Create `$DATA_DIR/view.txt` in the data root folder and write the yaw angle for each view in the same order as the images.

### Decal Mask Annotation
- Run the following command to open a GUI and draw a polygon mask on the front-view image.
  ```bash
  python src/stages/face_annotation.py --num {data_num}
  ```
- The decal mask is automatically saved as `$DATA_DIR/decal/mask.png` when you close the GUI window.

### Base Mesh Generation
We use [TRELLIS](https://github.com/microsoft/TRELLIS) to generate an initial textured base mesh from the input multi-view images.

- Follow the [official instructions](https://github.com/microsoft/TRELLIS/tree/main#-installation) for setup.

- Run [src/gen_base_mesh.py](src/gen_base_mesh.py) to generate base mesh files. (Original code: [TRELLIS/example_multi_image.py](https://github.com/microsoft/TRELLIS/blob/main/example_multi_image.py))
  - We recommend copying `src/gen_base_mesh.py` into the TRELLIS repository and running it from the TRELLIS root directory.

  - After base mesh generation, the resulting mesh files (`.obj`, `.mtl`, texture files) are saved in `$DATA_DIR/TRELLIS`.

> NOTE: You may use other tools for base mesh generation, such as [TRELLIS.2](https://github.com/microsoft/TRELLIS.2), [Meshy](https://www.meshy.ai/).

### Line Image Generation
We use [Informative Drawings](https://github.com/carolineec/informative-drawings) to generate line drawings for each input drawing.

- Follow the [official instructions](https://github.com/carolineec/informative-drawings#setup) for setup.

- Run [src/gen_line_images.py](src/gen_line_images.py) to get line drawing images. (Original code: [informative-drawings/test.py](https://github.com/carolineec/informative-drawings/blob/main/test.py))
  - We recommend copying `src/gen_line_images.py` into the Informative Drawings repository and running it from the repository root directory.

- After the line image generation, the resulting line image files are saved in `$DATA_DIR/line_ori`.

### Example data
We provide one CC0-licensed example with processed results and intermediate inputs [here](data/ModelSheets/001).
![001_modelsheet](data/ModelSheets/001/original_crop.png)
<sub>
Source: ©Piti Yindee/Wikimedia Commons, Creative Commons CC0 License. (https://commons.wikimedia.org/wiki/File:Piti_Yindee_-_Wuffle_-_Wuffle_-_Character_Model_Sheet_%28second_version%29.jpg)
</sub>
- This example includes AI-edited images generated with Gemini for preprocessing and TRELLIS input.

```text
data
└── ModelSheets
    └── 001
        ├── drawing_ori  // Cropped and segmented images (RGBA)
        │   ├── .000_bkup.png  // Original image of 000.png
        │   ├── 000.png  // Gemini super-resolution result from .000_bkup.png
        │   ├── ...
        │   └── 007.png
        ├── drawing_gemini  // Gemini-generated 3D render-style images used as TRELLIS input
        │   ├── 000.png
        │   ├── ...
        │   └── 007.png
        ├── line_ori  // Line drawings generated using Informative Drawings
        │   ├── 000.png
        │   ├── ...
        │   └── 007.png
        ├── TRELLIS   // Mesh generated using TRELLIS
        │   ├── 001.obj
        │   ├── 001.mtl
        │   └── material_0.png
        ├── decal  // User-annotated decal mask
        │   └── mask.png
        ├── original.jpg  // Original model sheet
        ├── original_crop.png  // Cropped model sheet
        └── view.txt
```

## Run
```bash
python src/run_all.py --num {data_num} --blender_exe {blender_path}
```

The results are saved in:

- `$RESULT_DIR = result/ModelSheets/{data_num:03d}`

The following outputs are generated:

- Textured mesh: `$RESULT_DIR/colored_mesh/{data_num:03d}_refine.ply`

- Decal point cloud: `$RESULT_DIR/decal/decal.ply`

- Rendering results: `$RESULT_DIR/stylized_rendering/{view_num:03d}.png`

## Citation
If you use our work, please cite:
```bibtex
@article{yoon2026modelsheetto3d,
  author = {Yoon, Hyejeong and Jang, Wonjong and Hwang, Yoonha and Lee, Seungyong},
  title = {3D Character Reconstruction from Hand-drawn Model Sheets},
  journal = {Computer Graphics Forum},
  pages = {e70323},
  doi = {https://doi.org/10.1111/cgf.70323},
  year = {2026}
}
```

## Acknowledgements
This project uses the following third-party code and libraries. We thank the authors for making their implementations publicly available.
- [nvdiffrast](https://github.com/NVlabs/nvdiffrast) for differentiable rasterization.
- [As-Plausible-As-Possible](https://github.com/KAIST-Visual-AI-Group/APAP) for Jacobian-based mesh deformation.