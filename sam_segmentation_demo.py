"""
SAM (Segment Anything Model) Segmentation Demo
This script demonstrates image segmentation using Meta's SAM model on medical images
"""

import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from segment_anything import sam_model_registry, SamAutomaticMaskGenerator, SamPredictor
import torch
import urllib.request
from pathlib import Path

# Configuration
CHECKPOINT_URL = "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth"
MODEL_TYPE = "vit_b"
CHECKPOINT_PATH = "sam_vit_b_01ec64.pth"
SOURCE_IMAGE_DIR = "sample_images"
OUTPUT_DIR = "output"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def download_sam_checkpoint():
    """Download SAM model checkpoint if not exists"""
    if not os.path.exists(CHECKPOINT_PATH):
        print(f"Downloading SAM checkpoint from {CHECKPOINT_URL}...")
        print("This may take a few minutes (approximately 375 MB)...")
        urllib.request.urlretrieve(CHECKPOINT_URL, CHECKPOINT_PATH)
        print("Download complete!")
    else:
        print("SAM checkpoint already exists.")

def load_sam_model():
    """Load SAM model"""
    print(f"Loading SAM model on {DEVICE}...")
    sam = sam_model_registry[MODEL_TYPE](checkpoint=CHECKPOINT_PATH)
    sam.to(device=DEVICE)
    print("Model loaded successfully!")
    return sam

def show_anns(anns, ax):
    """Display segmentation masks"""
    if len(anns) == 0:
        return
    sorted_anns = sorted(anns, key=(lambda x: x['area']), reverse=True)
    
    img = np.ones((sorted_anns[0]['segmentation'].shape[0], 
                   sorted_anns[0]['segmentation'].shape[1], 4))
    img[:,:,3] = 0
    
    for ann in sorted_anns:
        m = ann['segmentation']
        color_mask = np.concatenate([np.random.random(3), [0.5]])
        img[m] = color_mask
    
    ax.imshow(img)

def segment_image_automatic(sam, image_path, output_path):
    """Perform automatic segmentation on an image"""
    print(f"\nProcessing: {os.path.basename(image_path)}")
    
    # Read image
    image = cv2.imread(image_path)
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    # Generate masks
    print("Generating masks...")
    mask_generator = SamAutomaticMaskGenerator(
        model=sam,
        points_per_side=32,
        pred_iou_thresh=0.86,
        stability_score_thresh=0.92,
        crop_n_layers=1,
        crop_n_points_downscale_factor=2,
        min_mask_region_area=100,
    )
    
    masks = mask_generator.generate(image_rgb)
    print(f"Generated {len(masks)} masks")
    
    # Create visualization
    fig, axes = plt.subplots(1, 2, figsize=(15, 7))
    
    # Original image
    axes[0].imshow(image_rgb)
    axes[0].set_title('Original Image')
    axes[0].axis('off')
    
    # Segmented image
    axes[1].imshow(image_rgb)
    show_anns(masks, axes[1])
    axes[1].set_title(f'SAM Segmentation ({len(masks)} segments)')
    axes[1].axis('off')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"Saved result to: {output_path}")
    return len(masks)

def segment_with_points(sam, image_path, output_path):
    """Perform segmentation with point prompts"""
    print(f"\nProcessing with point prompts: {os.path.basename(image_path)}")
    
    # Read image
    image = cv2.imread(image_path)
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    # Initialize predictor
    predictor = SamPredictor(sam)
    predictor.set_image(image_rgb)
    
    # Define point prompts (center and some strategic points)
    h, w = image_rgb.shape[:2]
    input_points = np.array([
        [w//2, h//2],      # Center
        [w//4, h//4],      # Top-left quadrant
        [3*w//4, h//4],    # Top-right quadrant
        [w//4, 3*h//4],    # Bottom-left quadrant
        [3*w//4, 3*h//4],  # Bottom-right quadrant
    ])
    input_labels = np.array([1, 1, 1, 1, 1])  # All foreground points
    
    # Predict masks
    masks, scores, logits = predictor.predict(
        point_coords=input_points,
        point_labels=input_labels,
        multimask_output=True,
    )
    
    # Create visualization
    fig, axes = plt.subplots(2, 2, figsize=(12, 12))
    
    # Original image with points
    axes[0, 0].imshow(image_rgb)
    axes[0, 0].scatter(input_points[:, 0], input_points[:, 1], 
                       c='red', s=100, marker='*', edgecolors='white', linewidths=1.5)
    axes[0, 0].set_title('Original Image with Prompt Points')
    axes[0, 0].axis('off')
    
    # Show top 3 masks
    for i, (mask, score) in enumerate(zip(masks, scores)):
        row = (i + 1) // 2
        col = (i + 1) % 2
        axes[row, col].imshow(image_rgb)
        axes[row, col].imshow(mask, alpha=0.5, cmap='jet')
        axes[row, col].set_title(f'Mask {i+1} (Score: {score:.3f})')
        axes[row, col].axis('off')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"Saved result to: {output_path}")
    return len(masks)

def main():
    """Main function"""
    print("=" * 60)
    print("SAM (Segment Anything Model) Segmentation Demo")
    print("=" * 60)
    
    # Create output directory
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # Download and load model
    download_sam_checkpoint()
    sam = load_sam_model()
    
    # Get sample images (first 3 images)
    image_files = sorted([f for f in os.listdir(SOURCE_IMAGE_DIR) if f.endswith('.jpg')])[:3]
    
    if not image_files:
        print("No images found in source directory!")
        return
    
    print(f"\nFound {len(image_files)} images to process")
    
    # Process images
    total_segments = 0
    for i, img_file in enumerate(image_files, 1):
        image_path = os.path.join(SOURCE_IMAGE_DIR, img_file)
        
        # Automatic segmentation
        output_auto = os.path.join(OUTPUT_DIR, f"segmented_auto_{i}.png")
        num_masks = segment_image_automatic(sam, image_path, output_auto)
        total_segments += num_masks
        
        # Point-based segmentation
        output_points = os.path.join(OUTPUT_DIR, f"segmented_points_{i}.png")
        segment_with_points(sam, image_path, output_points)
    
    print("\n" + "=" * 60)
    print("Segmentation Complete!")
    print(f"Total segments generated: {total_segments}")
    print(f"Results saved in: {OUTPUT_DIR}/")
    print("=" * 60)
    
    # Create summary visualization
    create_summary_visualization()

def create_summary_visualization():
    """Create a summary visualization of all results"""
    output_files = sorted([f for f in os.listdir(OUTPUT_DIR) if f.startswith('segmented_auto')])
    
    if not output_files:
        return
    
    n_images = len(output_files)
    fig, axes = plt.subplots(1, n_images, figsize=(6*n_images, 6))
    
    if n_images == 1:
        axes = [axes]
    
    for i, img_file in enumerate(output_files):
        img = plt.imread(os.path.join(OUTPUT_DIR, img_file))
        axes[i].imshow(img)
        axes[i].set_title(f'Sample {i+1}')
        axes[i].axis('off')
    
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'summary.png'), dpi=150, bbox_inches='tight')
    plt.close()
    print(f"\nSummary visualization saved: {OUTPUT_DIR}/summary.png")

if __name__ == "__main__":
    main()

# Made with Bob
