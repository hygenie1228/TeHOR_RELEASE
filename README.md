<div align="center">

# <b>TeHOR</b>: Text-Guided 3D Human and Object Reconstruction with Textures

<b>[Hyeongjin Nam](https://hygenie1228.github.io/)</b>, <b>[Daniel Sungho Jung](https://dqj5182.github.io/)</b>, <b>[Kyoung Mu Lee](https://cv.snu.ac.kr/index.php/~kmlee/)</b> 


<div style="text-align: center;">
    <img src="asset/logo_cvlab.png" style="width:200px; vertical-align: middle;">
    &nbsp;&nbsp;&nbsp;&nbsp;
</div>

<h3>Seoul National University</h3>


<!-- Modify below section-->
<a>![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-brightgreen.svg)</a>
<a href="https://pytorch.org/get-started/locally/"><img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-ee4c2c?logo=pytorch&logoColor=white"></a>
[![License: CC BY-NC 4.0](https://img.shields.io/badge/License-CC%20BY--NC%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by-nc/4.0/)
<a href='https://hygenie1228.github.io/TeHOR/'><img src='https://img.shields.io/badge/Project_Page-TeHOR-green' alt='Project Page'></a>
<a href="https://hygenie1228.github.io/TeHOR/static/TeHOR.pdf"><img src='https://img.shields.io/badge/Paper-TeHOR-blue' alt='Paper PDF'></a>
<a href="https://arxiv.org/abs/2602.19679"><img src='https://img.shields.io/badge/arXiv-TeHOR-red' alt='Paper PDF'></a>

<h3>CVPR 2026</h3>


<img src="asset/teaser.jpeg" alt="Teaser" width="100%" style="padding:10px;">

</div>

**TeHOR** targets joint reconstruction of a **3D human and object** from a **single image** by capturing their holistic and semantic interactions using **text descriptions**.
It further aligns reconstructions with the **appearance** of the human and object so that **non-contact** interactions (e.g., gazing or pointing) remain **semantically plausible**, beyond what contact-only reasoning allows.

<br/>


## Installation

Clone the repository with submodules:

```
git clone --recursive https://github.com/hygenie1228/TeHOR_RELEASE.git
cd TeHOR_RELEASE
```

If you already cloned the repository, initialize the submodules manually:

```
git submodule update --init --recursive
```

We recommend an [Anaconda](https://www.anaconda.com/) environment with **Python 3.10**, **PyTorch 2.3.x**, and **CUDA 12.1**. From the repository root:

```
conda create -n tehor python=3.10 -y
conda activate tehor

pip install torch==2.3.0 torchvision==0.18.0 torchaudio==2.3.0 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt

pip install thirdparties/diff-gaussian-rasterization
pip install thirdparties/simple-knn
pip install --upgrade https://github.com/unlimblue/KNN_CUDA/releases/download/0.2/KNN_CUDA-0.2-py3-none-any.whl
pip install thirdparties/multiperson/sdf
pip install -e engine/PoseAPI/third-party/ViTPose
```

For compatibility with the bundled third-party code, run:
```
bash scripts/_install/lhm_setup.sh
bash scripts/_install/install_sam.sh
```

</br>

## Data

Prepare the required files with the following layout:

```
data  
|-- clip-vit-large-patch14
|-- examples
|-- pretrained_models
|-- segmentation
|-- smart-eraser
|-- stable-diffusion-2-1
|-- openai.env
exp
|-- ...
```

You can download the required model files easily by running:

```
bash scripts/_install/download.sh
```

- Download the pretrained SmartEraser model from [SmartEraser](https://drive.google.com/file/d/1D49l9DM6X_s34ISDk0J853z1VdiBzs2N/view), then place it under `data/smart-eraser`.
- Download the example files (`data`, `exp`) from [Google Drive](https://drive.google.com/drive/u/0/folders/1DQhObjCaAIr4T_fAunSW7wzMyTJrC7br).
- Put your OpenAI API key in `data/openai.env`. If `openai.env` is missing, you can manually input the text prompts.


</br>

## Running TeHOR

### 1. Preprocess Input Image

Builds `png/`, `processed/`, `human/`, `object/`, and `prompts.json` under your experiment directory:

```
python scripts/preprocess.py --img_path {PATH/TO/IMAGE.jpg} --exp_dir {PATH/TO/EXP_DIR} --gpu 0
```

For example,
```
python scripts/preprocess.py --img_path data/examples/demo-1.png --exp_dir exp/demo-1 --gpu 0
```

### 2. Initialize Object Mesh (Optional)

For the official paper setup, align the object mesh to the estimated depth map from [ZoeDepth](https://github.com/isl-org/ZoeDepth) using ICP (Iterative Closest Point).

### 3. 3D HOI Optimization

```
python scripts/run_tehor.py --exp-dir {PATH/TO/EXP_DIR} --gpu 0 
```

For example,
```
python scripts/run_tehor.py --exp-dir exp/open3dhoi/teddy_bear-HICO_train2015_00005436 --gpu 0 
```


</br>

## Acknowledgement

We thank the authors of:

* [TeCH](https://github.com/huangyangyi/TeCH) for text‑guided human reconstruction ideas and related tooling in this line of work.
* [LHM](https://github.com/aigc3d/LHM) (and upstream LRM families) for strong single‑image human priors.
* [InstantMesh](https://github.com/tencentarc/instantmesh) for image‑to‑3D object assets.
* [TRELLIS](https://github.com/microsoft/TRELLIS) for image‑to‑3D object assets.
* [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting) ecosystem (`diff-gaussian-rasterization`, `simple-knn`).
* [Segment Anything](https://github.com/facebookresearch/segment-anything), [Grounding DINO](https://github.com/IDEA-Research/GroundingDINO), and related segmenters bundled under `engine/SegmentAPI/`.


</br>

## Reference

```
@inproceedings{nam2026tehor,
  author = {Nam, Hyeongjin and Jung, Daniel Sungho and Lee, Kyoung Mu},
  title = {{TeHOR}: Text-Guided 3D Human and Object Reconstruction with Textures},
  booktitle = {CVPR},
  year = {2026},
}
```
