# SAM (Segment Anything Model) Segmentation Demo

## Overview
This project demonstrates the use of Meta's Segment Anything Model (SAM) for medical image segmentation. SAM is a powerful foundation model for image segmentation that can segment any object in any image.

Model Link : https://drive.google.com/file/d/11Ja9hEDI_r8oLxIhWbigXJN9GIRu5jwT/view?usp=sharing
## Features
- **Automatic Segmentation**: Generates multiple segmentation masks automatically
- **Point-based Segmentation**: Uses point prompts to guide segmentation
- **Medical Image Focus**: Demonstrates segmentation on brain tumor MRI images
- **Visualization**: Creates comprehensive visualizations of segmentation results

## Model Information
- **Model**: SAM ViT-B (Vision Transformer Base)
- **Checkpoint Size**: ~375 MB
- **Source**: Meta AI Research
- **Paper**: [Segment Anything](https://arxiv.org/abs/2304.02643)

## Project Structure
```
SAM_Segmentation/
├── sam_segmentation_demo.py    # Main segmentation script
├── README.md                    # This file
├── sam_vit_b_01ec64.pth        # SAM model checkpoint (downloaded automatically)
├── sample_images/               # Sample brain tumor MRI images
│   ├── 1000_jpg.rf.*.jpg
│   ├── 1001_jpg.rf.*.jpg
│   └── 1005_jpg.rf.*.jpg
└── output/                      # Output directory for results
    ├── segmented_auto_1.png    # Automatic segmentation results
    ├── segmented_auto_2.png
    ├── segmented_auto_3.png
    ├── segmented_points_1.png  # Point-based segmentation results
    ├── segmented_points_2.png
    ├── segmented_points_3.png
    └── summary.png              # Summary visualization
```

## Requirements
- Python 3.8+
- PyTorch
- segment-anything
- opencv-python
- matplotlib
- numpy

## Installation
All dependencies are already installed. If you need to reinstall:
```bash
pip install segment-anything opencv-python matplotlib pillow numpy torch torchvision
```

## Usage
Run the segmentation demo:
```bash
cd "CMRIT_Content/STTP Medical AI/SAM_Segmentation"
python sam_segmentation_demo.py
```

## How It Works

### 1. Automatic Segmentation
- Uses `SamAutomaticMaskGenerator` to generate masks
- Segments the entire image into multiple regions
- Parameters optimized for medical images:
  - 32 points per side for grid sampling
  - IoU threshold: 0.86
  - Stability score threshold: 0.92
  - Minimum mask area: 100 pixels

### 2. Point-based Segmentation
- Uses `SamPredictor` with point prompts
- Places 5 strategic points across the image
- Generates multiple mask predictions with confidence scores
- Useful for interactive segmentation

## Dataset
- **Source**: Brain tumor MRI images (included in repository)
- **Location**: `sample_images/` directory
- **Samples**: 3 sample brain tumor MRI images for demonstration
- **Format**: JPEG images

## Output
The script generates:
1. **Automatic segmentation results**: Shows all detected segments with color-coded masks
2. **Point-based segmentation results**: Shows segmentation guided by point prompts
3. **Summary visualization**: Overview of all processed images

## Key Concepts

### SAM Architecture
- **Encoder**: Vision Transformer (ViT) for image encoding
- **Decoder**: Lightweight mask decoder
- **Prompt Encoder**: Encodes various types of prompts (points, boxes, masks)

### Segmentation Modes
1. **Automatic**: No prompts needed, segments everything
2. **Point Prompts**: Click points to indicate objects
3. **Box Prompts**: Draw boxes around objects (not used in this demo)
4. **Mask Prompts**: Refine existing masks (not used in this demo)

## Medical Imaging Applications
- Tumor segmentation
- Organ segmentation
- Lesion detection
- Anatomical structure identification
- Region of interest extraction

## Performance Notes
- **CPU Mode**: Slower but works on any machine
- **GPU Mode**: Much faster if CUDA is available
- **Model Size**: ViT-B is a good balance between speed and accuracy
- **Processing Time**: ~5-10 seconds per image on CPU, ~1-2 seconds on GPU

## References
- [SAM Paper](https://arxiv.org/abs/2304.02643)
- [SAM GitHub](https://github.com/facebookresearch/segment-anything)
- [SAM Demo](https://segment-anything.com/)

## Author
Created for STTP Medical AI Workshop - CMRIT

## License
This demo uses Meta's SAM model under Apache 2.0 License
