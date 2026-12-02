# Semantic Segmentation with DPT
This is a final project for Cornell CS 5672: Frontiers of Computer Vision. In this project we evaluate semantic segmentation using DPT on two novel experiments.

**Models.** DPT-Large (`Intel/dpt-large-ade`), DPT-Hybrid, and UperNet ConvNeXt-S (`openmmlab/upernet-convnext-small`), all trained on ADE20K.

## Experiment 1: Daytime vs Nighttime
Evaluating semantic segmentation on images taken in daylight versus at night.

**Data:** 
- CityScapes | https://www.cityscapes-dataset.com
- NightCity | Tan et al., 2021 (Kaggle mirror: `giangtunhng/night-city-data`)

## Experiment 2: Pose
Does DPT recognize objects from different viewpoints?

**Data:**
- Amazon Berkely Objects (ABO) | https://amazon-berkeley-objects.s3.amazonaws.com/index.html

## Setup

Create a Python 3.11 environment and install dependencies:

```bash
conda create -n cv python=3.11
conda activate cv
pip install -r requirements.txt
```

### References

1. M. Cordts et al., "The Cityscapes Dataset for Semantic Urban Scene Understanding," CVPR 2016.
2. X. Tan et al., "Night-Time Scene Parsing With a Large Real Dataset," IEEE Transactions on Image Processing, 2021.
3. B. Zhou et al., "Scene Parsing through ADE20K Dataset," CVPR 2017.
4. J. Collins et al., "ABO: Dataset and Benchmarks for Real-World 3D Object Understanding," CVPR 2022.
5. R. Ranftl, A. Bochkovskiy, V. Koltun, "Vision Transformers for Dense Prediction," ICCV 2021.
6. T. Xiao et al., "Unified Perceptual Parsing for Scene Understanding," ECCV 2018.
